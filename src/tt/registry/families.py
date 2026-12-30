"""Validate hypothesis family files and enforce their registry locks."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import duckdb
import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from tt.access import load_holdout_settings
from tt.config import SERIES_TYPES, ConfigError, _ConfigFile, _ConfigLoader, load_settings
from tt.registry import Registry

_FAMILY_ID = re.compile(r"F[0-9]{4}")
_SIGNAL = re.compile(r"[a-z0-9_.]+@[0-9]+")
_COLUMN = re.compile(r"[a-z][a-z0-9_]*")
_OUTCOME_SERIES_TYPES = SERIES_TYPES - {"futures", "monthly_context"}
_OUTCOME_SETTINGS = {
    "event": ({"target_before_invalidation", "forward_return"}, {"direction", "max_bars"}),
    "timing_window": (
        {"turn_in_window"},
        {"direction", "detector", "span", "confirm_within_bars"},
    ),
    "state_filter": ({"forward_return", "max_drawdown"}, {"direction", "max_bars"}),
    "strategy": ({"sharpe_difference", "drawdown_difference"}, set[str]()),
    "scenario_record": ({"target_before_invalidation"}, set[str]()),
}
_DIRECTIONS = {
    "event": ("up", "down"),
    "timing_window": ("low", "high"),
    "state_filter": ("higher", "lower"),
}
_COMPARATOR_KINDS = {
    "event": "matched_random_events",
    "timing_window": "same_window_other_dates",
    "state_filter": "complement_state",
    "strategy": "buy_and_hold",
    "scenario_record": "matched_random_starts",
}
_TIMEFRAMES = {"1d", "1w", "1M"}
_REQUIRED_FIELDS = {
    "id",
    "question",
    "claim_type",
    "instrument",
    "timeframe",
    "signal",
    "variants",
    "outcome",
    "comparator",
    "minimum_worthwhile_effect",
    "evidence_required",
    "registered_at",
}
_OPTIONAL_FIELDS = frozenset({"inspiration", "supersedes", "start"})


@dataclass(frozen=True)
class Variant:
    id: str
    params: dict[object, object]


@dataclass(frozen=True)
class Family:
    id: str
    question: str
    claim_type: str
    instrument: str
    timeframe: str
    signal: str
    variants: tuple[Variant, ...]
    outcome: dict[object, object]
    comparator: dict[object, object]
    minimum_worthwhile_effect: float
    evidence_required: dict[str, float | int]
    registered_at: date
    inspiration: str | None = None
    supersedes: str | None = None
    start: date | None = None


def trial_sha256(family: Family, variant: Variant) -> str:
    tested = {
        "claim_type": family.claim_type,
        "instrument": family.instrument,
        "timeframe": family.timeframe,
        "signal": family.signal,
        "params": variant.params,
        "outcome": family.outcome,
        "comparator": family.comparator,
        "start": family.start,
    }
    encoded = json.dumps(_trial_json(tested), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _trial_json(value: object) -> object:
    if isinstance(value, date):
        return {"date": value.isoformat()}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Trial mapping keys must be strings")
        mapping = {key: _trial_json(item) for key, item in value.items()}
        # Keep literal mappings distinct from the date tag and this escape wrapper.
        if mapping.keys() in ({"date"}, {"mapping"}):
            return {"mapping": mapping}
        return mapping
    if isinstance(value, (list, tuple)):
        return [_trial_json(item) for item in value]
    return value


@dataclass(frozen=True)
class LockResult:
    family_id: str
    sha256: str
    locked_at: datetime
    already_locked: bool


class FamilyError(ValueError):
    """A hypothesis family file could not be found or validated."""


class FamilyLockError(FamilyError):
    """A locked family no longer matches its registered file."""


class _FamilyLoader(_ConfigLoader):
    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict:
        mapping = super().construct_mapping(node, deep=deep)
        if any(not isinstance(key, str) for key in mapping):
            raise ConstructorError(
                problem="mapping keys must be strings", problem_mark=node.start_mark
            )
        if len(mapping) != len(node.value):
            seen = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node)
                if key in seen:
                    raise ConstructorError(
                        problem=f"duplicate key {key!r}", problem_mark=key_node.start_mark
                    )
                seen.add(key)
        return mapping


class _FamilyFile(_ConfigFile):
    def __init__(self, path: Path, text: str) -> None:
        # Parse the same text the lock stores.
        self.path = path
        try:
            data = yaml.load(text, Loader=_FamilyLoader)
        except (ValueError, yaml.YAMLError) as error:
            raise self.error("root", str(error)) from error
        self.data = self.mapping(data, "root")


def family_path(repo_root: Path, family_id: str) -> Path:
    directory = repo_root / "config/families"
    if not _FAMILY_ID.fullmatch(family_id):
        raise FamilyError(f"{directory}: id: {family_id!r} must be F followed by four digits")
    matches = [path for path in directory.glob(f"{family_id}-*.yaml") if path.is_file()]
    if len(matches) != 1:
        raise FamilyError(
            f"{directory}: {family_id}: expected one family YAML, found {len(matches)}"
        )
    return matches[0]


def _check_keys(
    file: _ConfigFile,
    data: dict[str, object],
    prefix: str,
    required: set[str],
    optional: frozenset[str] = frozenset(),
) -> None:
    missing = required - data.keys()
    if missing:
        raise file.error(f"{prefix}{min(missing)}", "required key is missing")
    unknown = data.keys() - required - optional
    if unknown:
        raise file.error(f"{prefix}{min(unknown)}", "unknown key")


def _variants(file: _ConfigFile) -> tuple[Variant, ...]:
    items = file.expect(file.data.get("variants"), list, "variants")
    if not items:
        raise file.error("variants", "expected at least one variant")
    variants = []
    ids = set()
    for index, item in enumerate(items):
        key = f"variants[{index}]"
        data = file.mapping(item, key)
        _check_keys(file, data, f"{key}.", {"id", "params"})
        variant_id = file.string(data["id"], f"{key}.id")
        if variant_id in ids:
            raise file.error(f"{key}.id", f"duplicate variant id {variant_id!r}")
        ids.add(variant_id)
        variants.append(Variant(variant_id, file.expect(data["params"], dict, f"{key}.params")))
    return tuple(variants)


def _finite(file: _ConfigFile, value: object, key: str) -> float:
    number = file.number(value, key)
    if not math.isfinite(number):
        raise file.error(key, "expected a finite number")
    return number


def _mapping_with_kind(file: _ConfigFile, key: str) -> tuple[dict[str, object], str]:
    data = file.mapping(file.data.get(key), key)
    return data, file.string(data.get("kind"), f"{key}.kind")


def _versioned_signal(file: _ConfigFile, value: object, key: str) -> str:
    signal = file.string(value, key)
    if not _SIGNAL.fullmatch(signal):
        raise file.error(key, "expected a lowercase signal name followed by @ and a version")
    return signal


def _event_levels(file: _ConfigFile, data: dict[str, object]) -> None:
    target, invalidation = (
        file.string(data[name], f"outcome.{name}") for name in ("target", "invalidation")
    )
    for name, column in (("target", target), ("invalidation", invalidation)):
        if not _COLUMN.fullmatch(column) or column in {"available_at", "value"}:
            raise file.error(f"outcome.{name}", "expected a lowercase price column identifier")
    if target == invalidation:
        raise file.error("outcome.invalidation", "must differ from outcome.target")


def _timing_window(file: _ConfigFile, data: dict[str, object]) -> None:
    _versioned_signal(file, data["detector"], "outcome.detector")
    file.positive_int(data["confirm_within_bars"], "outcome.confirm_within_bars")
    span = file.mapping(data["span"], "outcome.span")
    _check_keys(file, span, "outcome.span.", {"from_bars", "to_bars"})
    start = file.positive_int(span["from_bars"], "outcome.span.from_bars")
    end = file.positive_int(span["to_bars"], "outcome.span.to_bars")
    if end <= start:
        raise file.error("outcome.span.to_bars", "must be greater than outcome.span.from_bars")


def _outcome(file: _ConfigFile, claim_type: str, instrument: str) -> dict[object, object]:
    data, kind = _mapping_with_kind(file, "outcome")
    kinds, fields = _OUTCOME_SETTINGS[claim_type]
    if kind not in kinds:
        raise file.error("outcome.kind", f"expected {' or '.join(sorted(kinds))} for {claim_type}")
    required = {"kind", "series"} | fields
    event_levels = claim_type == "event" and kind == "target_before_invalidation"
    if event_levels:
        required |= {"target", "invalidation"}
    _check_keys(file, data, "outcome.", required)

    series = file.string(data["series"], "outcome.series")
    parts = series.split(".")
    if len(parts) != 3 or not parts[2].strip():
        raise file.error("outcome.series", "expected <instrument>.<type>.<name>")
    if parts[0] != instrument:
        raise file.error("outcome.series", f"must belong to instrument {instrument}")
    if parts[1] not in _OUTCOME_SERIES_TYPES:
        raise file.error("outcome.series", f"unsupported series type {parts[1]!r}")

    if "direction" in required:
        direction = file.string(data["direction"], "outcome.direction")
        directions = _DIRECTIONS[claim_type]
        if direction not in directions:
            raise file.error("outcome.direction", f"expected {' or '.join(directions)}")
    if "max_bars" in required:
        file.positive_int(data["max_bars"], "outcome.max_bars")
    if event_levels:
        _event_levels(file, data)
    if claim_type == "timing_window":
        _timing_window(file, data)
    return dict[object, object](data.items())


def _comparator(file: _ConfigFile, claim_type: str) -> dict[object, object]:
    data, kind = _mapping_with_kind(file, "comparator")
    expected_kind = _COMPARATOR_KINDS[claim_type]
    if kind != expected_kind:
        raise file.error("comparator.kind", f"expected {expected_kind} for {claim_type}")
    matched = claim_type in {"event", "scenario_record"}
    required = {"kind", "draws", "match_on"} if matched else {"kind", "draws"}
    _check_keys(file, data, "comparator.", required)
    if file.expect(data["draws"], int, "comparator.draws") < 1000:
        raise file.error("comparator.draws", "must be at least 1000")
    if matched:
        match_on = file.expect(data["match_on"], list, "comparator.match_on")
        if match_on not in (["trend_state", "vol_tercile"], ["vol_tercile", "trend_state"]):
            raise file.error("comparator.match_on", "expected both trend_state and vol_tercile")
    return dict[object, object](data.items())


def _evidence_required(file: _ConfigFile) -> dict[str, float | int]:
    key = "evidence_required"
    data = file.mapping(file.data.get(key), key)
    required = {"q_value_max", "effect_ci_excludes", "min_independent_events"}
    _check_keys(file, data, f"{key}.", required)
    q_value_max = _finite(file, data["q_value_max"], f"{key}.q_value_max")
    if not 0 < q_value_max <= 1:
        raise file.error(f"{key}.q_value_max", "must be in (0, 1]")
    effect_ci_excludes = _finite(file, data["effect_ci_excludes"], f"{key}.effect_ci_excludes")
    if effect_ci_excludes < 0:
        raise file.error(f"{key}.effect_ci_excludes", "must be at least 0")
    min_events = file.positive_int(data["min_independent_events"], f"{key}.min_independent_events")
    return {
        "q_value_max": q_value_max,
        "effect_ci_excludes": effect_ci_excludes,
        "min_independent_events": min_events,
    }


def _validate_family(file: _ConfigFile) -> Family:
    data = file.data
    _check_keys(file, data, "", _REQUIRED_FIELDS, _OPTIONAL_FIELDS)
    family_id = file.string(data["id"], "id")
    if not _FAMILY_ID.fullmatch(family_id) or not file.path.name.startswith(f"{family_id}-"):
        raise file.error("id", "expected F followed by four digits, matching the file name prefix")
    claim_type = file.string(data["claim_type"], "claim_type")
    if claim_type not in _OUTCOME_SETTINGS:
        raise file.error("claim_type", f"unknown claim type {claim_type!r}")
    timeframe = file.string(data["timeframe"], "timeframe")
    if timeframe not in _TIMEFRAMES:
        raise file.error("timeframe", "expected 1d, 1w or 1M")
    signal = _versioned_signal(file, data["signal"], "signal")
    minimum_effect = _finite(file, data["minimum_worthwhile_effect"], "minimum_worthwhile_effect")
    if not minimum_effect > 0:
        raise file.error("minimum_worthwhile_effect", "must be positive")
    supersedes = None
    if "supersedes" in data:
        supersedes = file.string(data["supersedes"], "supersedes")
        if not _FAMILY_ID.fullmatch(supersedes) or supersedes == family_id:
            raise file.error("supersedes", "expected a different family id (F and four digits)")
    inspiration = file.string(data["inspiration"], "inspiration") if "inspiration" in data else None
    instrument = file.string(data["instrument"], "instrument")
    if claim_type == "strategy" and instrument == "ASX200":
        raise file.error("instrument", "ASX200 strategy dividends and currency are not handled yet")
    return Family(
        id=family_id,
        question=file.string(data["question"], "question"),
        claim_type=claim_type,
        instrument=instrument,
        timeframe=timeframe,
        signal=signal,
        variants=_variants(file),
        outcome=_outcome(file, claim_type, instrument),
        comparator=_comparator(file, claim_type),
        minimum_worthwhile_effect=minimum_effect,
        evidence_required=_evidence_required(file),
        registered_at=file.date(data["registered_at"], "registered_at"),
        inspiration=inspiration,
        supersedes=supersedes,
        start=file.date(data["start"], "start") if "start" in data else None,
    )


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise FamilyError(f"{path}: {error}") from error


def _decode(path: Path, contents: bytes) -> str:
    try:
        return contents.decode("utf-8")
    except UnicodeDecodeError as error:
        raise FamilyError(f"{path}: {error}") from error


def _parse_family(path: Path, text: str) -> Family:
    try:
        family = _validate_family(_FamilyFile(path, text))
    except ConfigError as error:
        raise FamilyError(str(error)) from error
    for variant in family.variants:
        try:
            trial_sha256(family, variant)
        except (TypeError, ValueError) as error:
            raise FamilyError(f"{path}: variant {variant.id}: {error}") from error
    return family


def _parse_locked_family(family_id: str, text: str) -> Family:
    return _parse_family(Path(f"{family_id}-locked.yaml"), text)


def _check_start(path: Path, family: Family) -> None:
    if family.start is not None:
        holdout_start = load_holdout_settings().holdout_start
        if family.start >= holdout_start:
            raise FamilyError(f"{path}: start must be before the holdout start ({holdout_start})")


def _check_settings(path: Path, repo_root: Path, family: Family) -> None:
    _check_start(path, family)
    cap = load_settings(repo_root).q_value_cap
    maximum = family.evidence_required["q_value_max"]
    if maximum > cap:
        raise FamilyError(f"{path}: evidence_required.q_value_max {maximum} exceeds the cap {cap}")


def load_family(path: Path) -> Family:
    family = _parse_family(path, _decode(path, _read_bytes(path)))
    _check_start(path, family)
    return family


def family_sha256(path: Path) -> str:
    return hashlib.sha256(_read_bytes(path)).hexdigest()


def _read_hashed_family(repo_root: Path, family_id: str) -> tuple[Path, bytes, str]:
    path = family_path(repo_root, family_id)
    contents = _read_bytes(path)
    return path, contents, hashlib.sha256(contents).hexdigest()


def _check_lock(
    connection: duckdb.DuckDBPyConnection, path: Path, family_id: str, sha256: str
) -> datetime | None:
    row = connection.execute(
        "SELECT sha256, locked_at FROM families WHERE family_id = ?", [family_id]
    ).fetchone()
    if row is None:
        return None
    locked_sha256, locked_at = row
    if sha256 != locked_sha256:
        raise FamilyLockError(f"{path}: {family_id} locked file changed. A change is a new family.")
    return locked_at


def lock_family(registry: Registry, repo_root: Path, family_id: str, now: datetime) -> LockResult:
    path, contents, sha256 = _read_hashed_family(repo_root, family_id)
    with registry._connection() as connection:
        locked_at = _check_lock(connection, path, family_id, sha256)
        text = _decode(path, contents)
        family = _parse_family(path, text)
        _check_settings(path, repo_root, family)
        if locked_at is not None:
            return LockResult(family_id, sha256, locked_at, already_locked=True)
        (locked_at,) = connection.execute(
            """
            INSERT INTO families (family_id, yaml, sha256, locked_at, supersedes)
            VALUES (?, ?, ?, ?, ?) RETURNING locked_at
            """,
            [family_id, text, sha256, now, family.supersedes],
        ).fetchall()[0]
        return LockResult(family_id, sha256, locked_at, already_locked=False)


def check_family(
    registry: Registry, repo_root: Path, family_id: str
) -> tuple[Family, str, datetime | None]:
    with registry._connection() as connection:
        return _check_family(connection, repo_root, family_id)


def _check_family(
    conn: duckdb.DuckDBPyConnection, repo_root: Path, family_id: str
) -> tuple[Family, str, datetime | None]:
    path, contents, sha256 = _read_hashed_family(repo_root, family_id)
    locked_at = _check_lock(conn, path, family_id, sha256)
    family = _parse_family(path, _decode(path, contents))
    _check_settings(path, repo_root, family)
    return family, sha256, locked_at
