"""Record the first complete live signal state at each eligible time."""

import json
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Literal

import polars as pl
import yaml
from duckdb import DuckDBPyConnection

import tt.playbooks  # noqa: F401
from tt.access import DataAccess
from tt.config import Config, load_secrets
from tt.registry import Registry
from tt.registry.families import Family, Variant, check_family
from tt.registry.runs import git_state
from tt.signals import compute_signal, load_inputs, signal_for
from tt.sources.http import redact_error
from tt.store.raw import _FETCH_TIME_FORMAT
from tt.store.snapshot import read_current

from .completeness import input_checks


class DirtyTreeError(RuntimeError):
    """A forward check requires a clean Git working tree."""


@dataclass(frozen=True)
class ForwardRow:
    family_id: str
    variant_id: str
    signal_at: datetime
    state: str
    recorded_at: datetime
    snapshot_id: str
    git_commit: str


@dataclass(frozen=True)
class RuleCheck:
    family_id: str
    variant_id: str
    checked_at: datetime
    snapshot_id: str | None
    status: Literal["ok", "waiting", "error"] = "ok"
    detail: str | None = None
    complete_through: datetime | None = None
    held_from: datetime | None = None
    held_to: datetime | None = None
    n_changed: int = 0
    recorded: tuple[ForwardRow, ...] = ()

    @property
    def n_recorded(self) -> int:
        return len(self.recorded)


def _fetch_times(data_root: Path, snapshot_id: str) -> dict[str, datetime]:
    inputs_path = data_root / "curated/snapshots" / snapshot_id / "inputs.json"
    inputs = json.loads(inputs_path.read_bytes())
    latest: dict[str, datetime] = {}
    for item in inputs["raw"]:
        series = item["series_id"]
        stem = Path(item["file"]).name.partition(".")[0]
        fetched_at = datetime.strptime(stem, _FETCH_TIME_FORMAT).replace(tzinfo=UTC)
        if series not in latest or fetched_at > latest[series]:
            latest[series] = fetched_at
    return latest


def _secret_values(repo_root: Path) -> tuple[str, ...]:
    values = set()
    try:
        lines = (repo_root / ".env").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        lines = []
    for line in lines:
        key, separator, value = line.strip().partition("=")
        if not separator or not key.strip() or key.startswith("#"):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values.add(value)
    fred = load_secrets(repo_root).fred_api_key
    if fred is not None:
        values.add(fred.reveal())
    return tuple(
        sorted(
            (value for value in values if len(value) >= 8), key=lambda value: (-len(value), value)
        )
    )


def _redact_detail(detail: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        detail = detail.replace(secret, "***")
    return redact_error(detail)


def _error_detail(error: BaseException, secrets: tuple[str, ...]) -> str:
    return _redact_detail(f"{type(error).__name__}: {error}", secrets)


def _locked_variant_ids(locked_yaml: str) -> list[str]:
    # Recover the labels without interpreting parameters or validating the family.
    try:
        document = yaml.load(locked_yaml, Loader=yaml.BaseLoader)
    except (yaml.YAMLError, RecursionError):
        return ["?"]
    variants = document.get("variants") if isinstance(document, dict) else None
    if not isinstance(variants, list) or not variants:
        return ["?"]
    ids = []
    for variant in variants:
        variant_id = variant.get("id") if isinstance(variant, dict) else None
        if not isinstance(variant_id, str) or not variant_id.strip():
            return ["?"]
        ids.append(variant_id)
    return ids


def _known_rows(frame: pl.DataFrame, now: datetime) -> pl.DataFrame:
    cutoff = pl.lit(now).cast(frame.schema["available_at"])
    return frame.filter(pl.col("available_at") <= cutoff)


def _json_default(value: object) -> str:
    if isinstance(value, (date, time)):
        return value.isoformat()
    raise TypeError(f"Cannot encode {type(value).__name__} as forward state JSON")


def _states(output: pl.DataFrame) -> dict[datetime, str]:
    stamp = output["available_at"]
    # DuckDB and Python store microseconds. Refuse times that would be changed by conversion.
    if stamp.dtype == pl.Datetime("ns", "UTC") and (stamp.dt.nanosecond() % 1000 != 0).any():
        raise ValueError("Forward signal times must be representable in whole microseconds")
    grouped: dict[datetime, list[dict]] = {}
    for row in output.iter_rows(named=True):
        signal_at = row.pop("available_at")
        grouped.setdefault(signal_at, []).append(row)
    return {
        signal_at: json.dumps(
            rows, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_default
        )
        for signal_at, rows in grouped.items()
    }


def _insert_check(conn: DuckDBPyConnection, check: RuleCheck) -> None:
    conn.execute(
        "INSERT INTO forward_checks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            check.family_id,
            check.variant_id,
            check.checked_at,
            check.snapshot_id,
            check.status,
            check.detail,
            check.complete_through,
            check.held_from,
            check.held_to,
            check.n_recorded,
            check.n_changed,
        ],
    )


def _save_error(registry: Registry, check: RuleCheck, detail: str) -> RuleCheck:
    failed = replace(check, status="error", detail=detail)
    with registry._connection() as conn:
        _insert_check(conn, failed)
    return failed


def _record_states(
    registry: Registry,
    check: RuleCheck,
    states: dict[datetime, str],
    candidates: tuple[ForwardRow, ...],
    pending: dict[datetime, list[str]],
    secrets: tuple[str, ...],
) -> RuleCheck:
    # The registry connection serializes the read and insert with other checkers.
    with registry._connection() as conn:
        conn.begin()
        existing = dict(
            conn.execute(
                "SELECT signal_at, state FROM forward_record "
                "WHERE family_id = ? AND variant_id = ? AND signal_at <= ?",
                [check.family_id, check.variant_id, check.checked_at],
            ).fetchall()
        )
        recorded = tuple(row for row in candidates if row.signal_at not in existing)
        changed = sum(states.get(stamp) != state for stamp, state in existing.items())
        check = replace(check, recorded=recorded, n_changed=changed)
        held = {stamp: gaps for stamp, gaps in pending.items() if stamp not in existing}
        if held:
            reasons = dict.fromkeys(reason for gaps in held.values() for reason in gaps)
            detail = _redact_detail("Waiting for " + ". ".join(reasons), secrets)
            check = replace(
                check, status="waiting", detail=detail, held_from=min(held), held_to=max(held)
            )
        if recorded:
            conn.execute(
                "INSERT INTO forward_record "
                "SELECT ?, ?, unnest(?::TIMESTAMPTZ[]), unnest(?::JSON[]), ?, ?, ?",
                [
                    check.family_id,
                    check.variant_id,
                    [row.signal_at for row in recorded],
                    [row.state for row in recorded],
                    check.checked_at,
                    recorded[0].snapshot_id,
                    recorded[0].git_commit,
                ],
            )
        _insert_check(conn, check)
        conn.commit()
    return check


def _check_variant(
    registry: Registry,
    check: RuleCheck,
    family: Family,
    variant: Variant,
    locked_at: datetime,
    access: DataAccess,
    fetches: dict[str, datetime],
    config: Config,
    git_commit: str,
    secrets: tuple[str, ...],
) -> RuleCheck:
    try:
        signal = signal_for(family, variant, config)
        input_fetches = {name: fetches.get(name) for name in signal.spec.inputs}
        known_fetches = [fetched for fetched in input_fetches.values() if fetched is not None]
        complete = min(known_fetches) if len(known_fetches) == len(input_fetches) else None
        check = replace(check, complete_through=complete)
        now = check.checked_at
        # A concurrent refresh may publish after the caller obtained the check time.
        future_fetches = [
            name for name, fetched in input_fetches.items() if fetched is not None and fetched > now
        ]
        if future_fetches:
            raise ValueError(
                "Snapshot inputs fetched after the check time: " + ", ".join(future_fetches)
            )
        frames = load_inputs(access, config, signal.spec, allow_empty=True)
        visible = {name: _known_rows(frame, now) for name, frame in frames.items()}
        completeness = input_checks(access, config, signal.spec, visible)
        output = _known_rows(compute_signal(signal, visible), now)
        holdout_end = access.holdout[1]
        stamp_type = output.schema["available_at"]
        eligible = output.filter(
            (pl.col("available_at") > pl.lit(locked_at).cast(stamp_type))
            & (pl.col("available_at") >= pl.lit(holdout_end).cast(stamp_type))
        )
        states = _states(eligible)
        candidates = []
        pending = {}
        for stamp, state in states.items():
            gaps = [
                f"{name}: no raw fetch in the snapshot"
                if fetched is None
                else f"{name}: last raw fetch {fetched.isoformat()} precedes signal time"
                for name, fetched in input_fetches.items()
                if fetched is None or fetched < stamp
            ]
            for inspect_input in completeness:
                gaps.extend(inspect_input(stamp))
            if gaps:
                pending[stamp] = gaps
            else:
                candidates.append(
                    ForwardRow(
                        family.id, variant.id, stamp, state, now, access.snapshot_id, git_commit
                    )
                )
        return _record_states(registry, check, states, tuple(candidates), pending, secrets)
    except (Exception, pl.exceptions.PanicException) as error:
        detail = _error_detail(error, secrets)
    return _save_error(registry, check, detail)


def check_rules(
    registry: Registry, repo_root: Path, data_root: Path, config: Config, now: datetime
) -> list[RuleCheck]:
    """Check every locked variant on the same live snapshot and append its evidence."""
    git_commit, dirty = git_state(repo_root)
    if dirty:
        raise DirtyTreeError("Cannot record forward signals from a dirty working tree")
    if now.utcoffset() is None:
        raise ValueError("Forward check time must be timezone-aware")
    now = now.astimezone(UTC)

    with registry._connection() as conn:
        families = conn.execute(
            "SELECT family_id, yaml FROM families ORDER BY family_id"
        ).fetchall()
    if not families:
        return []

    secrets = _secret_values(repo_root)
    access = None
    fetches: dict[str, datetime] = {}
    snapshot_id = None
    snapshot_error = None
    try:
        current_id = read_current(data_root)
        if not current_id:
            raise FileNotFoundError("No current live snapshot")
        pinned = DataAccess("live", data_root, current_id)
        snapshot_id = pinned.snapshot_id
        fetches = _fetch_times(data_root, snapshot_id)
        access = pinned
    except Exception as error:
        snapshot_error = _error_detail(error, secrets)

    checks = []
    for family_id, locked_yaml in families:
        try:
            family, _, locked_at = check_family(registry, repo_root, family_id)
            if locked_at is None:
                raise ValueError(f"{family_id}: family lock is missing")
        except Exception as error:
            detail = _error_detail(error, secrets)
            for variant_id in _locked_variant_ids(locked_yaml):
                check = RuleCheck(family_id, variant_id, now, snapshot_id)
                checks.append(_save_error(registry, check, detail))
            continue
        for variant in family.variants:
            check = RuleCheck(family_id, variant.id, now, snapshot_id)
            if access is None:
                assert snapshot_error is not None
                checks.append(_save_error(registry, check, snapshot_error))
            else:
                checks.append(
                    _check_variant(
                        registry,
                        check,
                        family,
                        variant,
                        locked_at,
                        access,
                        fetches,
                        config,
                        git_commit,
                        secrets,
                    )
                )
    return checks
