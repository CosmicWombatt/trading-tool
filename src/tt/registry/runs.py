"""Record evaluation attempts and replay their metrics and trades."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import subprocess
from collections.abc import Callable
from dataclasses import astuple, dataclass, fields, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from tt.access import DataAccess, load_holdout_settings
from tt.config import load_settings
from tt.engine.simulator import Trade
from tt.registry import Registry
from tt.registry.families import (
    Family,
    FamilyError,
    Variant,
    check_family,
    family_path,
    family_sha256,
    params_sha256,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

    from tt.registry.confirm import ConfirmGrant

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


@dataclass(frozen=True)
class Metric:
    series: str
    metric: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None


@dataclass(frozen=True)
class RunOutput:
    metrics: list[Metric]
    trades: tuple[Trade, ...] = ()


type Runner = Callable[[DataAccess, Family, Variant, date, date, int], RunOutput]
RUNNERS: dict[str, Runner] = {}


class NoEngineError(LookupError):
    """No runner is registered for this claim type."""


class VerdictError(ValueError):
    """The attempt or verdict is ineligible for recording."""


class ReplayError(ValueError):
    """The original attempt cannot be replayed."""


@dataclass(frozen=True)
class Attempt:
    attempt_id: str
    run_key: str
    status: str
    error: str | None
    metrics: list[Metric]
    variant_id: str
    trades: tuple[Trade, ...] = ()


@dataclass(frozen=True)
class ReplayResult:
    original_id: str
    attempt: Attempt
    identical: bool
    differences: list[str]


def runner_for(family: Family) -> Runner:
    try:
        return RUNNERS[family.claim_type]
    except KeyError as error:
        raise NoEngineError(f"No engine for claim type {family.claim_type} yet") from error


def new_attempt_id(now: datetime) -> str:
    if now.utcoffset() is None:
        raise ValueError("Attempt time must be timezone-aware")
    timestamp = (now - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(milliseconds=1)
    if not 0 <= timestamp < 1 << 48:
        raise ValueError("Attempt time is outside the ULID timestamp range")
    value = (timestamp << 80) | secrets.randbits(80)
    return "".join(_CROCKFORD[(value >> shift) & 31] for shift in range(125, -1, -5))


def git_state(repo_root: Path) -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True)
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none"],
        cwd=repo_root,
        text=True,
    )
    return commit.strip(), bool(status)


def config_hash(repo_root: Path) -> str:
    config = repo_root / "config"
    contents = (
        b"settings.yaml\0"
        + (config / "settings.yaml").read_bytes()
        + b"instruments.yaml\0"
        + (config / "instruments.yaml").read_bytes()
    )
    return hashlib.sha256(contents).hexdigest()


def run_key(**fields: str | int | date) -> str:
    canonical = {
        key: val.isoformat() if isinstance(val, date) else val for key, val in fields.items()
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def execute(
    registry: Registry,
    repo_root: Path,
    data_root: Path,
    family_id: str,
    variant_id: str,
    mode: str,
    start: date,
    end: date,
    *,
    initiator: str,
    now: Callable[[], datetime],
    runner: Runner | None = None,
    snapshot_id: str | None = None,
    seed: int | None = None,
    replay_of: str | None = None,
    grant: ConfirmGrant | None = None,
) -> Attempt:
    family, family_hash, _ = check_family(registry, repo_root, family_id)
    variant = next((item for item in family.variants if item.id == variant_id), None)
    if variant is None:
        raise FamilyError(f"{family_id}: unknown variant {variant_id!r}")
    if initiator not in ("owner", "codex", "ai"):
        raise ValueError(f"Unknown run initiator: {initiator!r}")
    if mode not in ("dev", "confirm"):
        raise ValueError(f"Execution requires dev or confirm mode, got {mode!r}")
    if mode == "confirm":
        if grant is None or grant.family_id != family_id:
            raise ValueError(f"Confirm execution requires a grant for {family_id}")
        if initiator != "owner":
            raise PermissionError("Confirm mode is only available to the owner")
    elif grant is not None:
        raise ValueError("A grant is only accepted in confirm mode")
    if (
        not isinstance(start, date)
        or not isinstance(end, date)
        or isinstance(start, datetime)
        or isinstance(end, datetime)
        or start > end
    ):
        raise ValueError("Run start and end must be calendar dates in chronological order")
    holdout = load_holdout_settings()
    if mode == "dev" and end >= holdout.holdout_start:
        raise ValueError("Dev run end must be before the holdout start")
    if mode == "confirm" and (start, end) != (holdout.holdout_start, holdout.holdout_end):
        raise ValueError(
            f"Confirm run must use the full holdout window ({holdout.holdout_start} to "
            f"{holdout.holdout_end})"
        )

    started_at = now()
    attempt_id = new_attempt_id(started_at)
    fields: dict[str, str | int | date] = {
        "family_id": family_id,
        "family_sha256": family_hash,
        "variant_id": variant_id,
        "mode": mode,
        "start": start,
        "end": end,
        "git_commit": "",
        "snapshot_id": "",
        "config_hash": "",
        "seed": 0,
    }
    key = ""
    # Commit the attempt before setup so a process exit during setup is visible too.
    with registry._connection() as conn:
        if (
            mode == "confirm"
            and conn.execute(
                "SELECT 1 FROM runs WHERE family_id = ? AND variant_id = ? "
                "AND mode = 'confirm' LIMIT 1",
                [family_id, variant_id],
            ).fetchone()
            is not None
        ):
            raise ValueError(f"A confirm attempt already exists for {family_id}/{variant_id}")
        conn.execute(
            """
            INSERT INTO runs (
                attempt_id, run_key, family_id, family_sha256, variant_id, mode, start, "end",
                git_commit, git_dirty, snapshot_id, config_hash, seed, initiator, status,
                replay_of, started_at
            ) VALUES (
                $attempt_id, $run_key, $family_id, $family_sha256, $variant_id, $mode, $start, $end,
                $git_commit, TRUE, $snapshot_id, $config_hash, $seed, $initiator, 'running',
                $replay_of, $started_at
            )
            """,
            {
                **fields,
                "attempt_id": attempt_id,
                "run_key": key,
                "initiator": initiator,
                "replay_of": replay_of,
                "started_at": started_at,
            },
        )

    dirty = True
    try:
        try:
            fields["git_commit"], dirty = git_state(repo_root)
            fields["config_hash"] = config_hash(repo_root)
            effective_seed = load_settings(repo_root).seed if seed is None else seed
            if not -(1 << 63) <= effective_seed < 1 << 63:
                raise ValueError("Run seed must fit in a signed 64-bit integer")
            fields["seed"] = effective_seed
            access = DataAccess(mode, data_root, snapshot_id, grant=grant)
            fields["snapshot_id"] = access.snapshot_id
        finally:
            # Snapshot setup comes last, after the commit, config hash and seed are known.
            if fields["snapshot_id"]:
                key = run_key(**fields)
            with registry._connection() as conn:
                conn.execute(
                    """
                    UPDATE runs SET run_key = ?, git_commit = ?, git_dirty = ?, snapshot_id = ?,
                        config_hash = ?, seed = ? WHERE attempt_id = ?
                    """,
                    [
                        key,
                        fields["git_commit"],
                        dirty,
                        fields["snapshot_id"],
                        fields["config_hash"],
                        fields["seed"],
                        attempt_id,
                    ],
                )

        params_hash = params_sha256(variant)
        output = (runner or runner_for(family))(access, family, variant, start, end, effective_seed)
        metrics, trades = output.metrics, output.trades
        if len({(item.series, item.metric) for item in metrics}) != len(metrics):
            raise ValueError("Duplicate (series, metric) in runner output")
        finished_at = now()
        with registry._connection() as conn:
            # The successful status, metrics, trades and trial become visible together.
            conn.begin()
            if metrics:
                conn.executemany(
                    "INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?)",
                    [(attempt_id, *astuple(item)) for item in metrics],
                )
            if trades:
                conn.executemany(
                    "INSERT INTO trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(attempt_id, *astuple(item)) for item in trades],
                )
            conn.execute(
                "INSERT INTO trials (family_id, variant_id, params_sha256, first_attempt_id) "
                "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                [family_id, variant_id, params_hash, attempt_id],
            )
            conn.execute(
                "UPDATE runs SET status = 'ok', finished_at = ? WHERE attempt_id = ?",
                [finished_at, attempt_id],
            )
            conn.commit()
    except BaseException as error:
        message = f"{type(error).__name__}: {error}"
        finished_at = now()
        with registry._connection() as conn:
            conn.execute(
                "UPDATE runs SET status = 'error', error = ?, finished_at = ? WHERE attempt_id = ?",
                [message, finished_at, attempt_id],
            )
        if not isinstance(error, Exception):
            raise
        return Attempt(attempt_id, key, "error", message, [], variant_id)
    return Attempt(attempt_id, key, "ok", None, metrics, variant_id, trades)


def write_verdict(
    registry: Registry,
    *,
    family_id: str,
    variant_id: str,
    stage: str,
    verdict: str,
    attempt_id: str,
    q_value: float | None = None,
    effect: float | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
    n_independent: int | None = None,
) -> None:
    if verdict not in ("supported", "not_supported", "insufficient_evidence"):
        raise VerdictError(f"Unknown verdict: {verdict!r}")
    mode = {"dev": "dev", "confirm": "confirm", "forward": "live"}.get(stage)
    if mode is None:
        raise VerdictError(f"Unknown verdict stage: {stage!r}")
    with registry._connection() as conn:
        eligible = conn.execute(
            """
            SELECT r.family_sha256, f.sha256 FROM runs r LEFT JOIN families f USING (family_id)
            WHERE r.attempt_id = ? AND r.family_id = ? AND r.variant_id = ? AND r.mode = ?
                AND r.status = 'ok' AND NOT r.git_dirty
            """,
            [attempt_id, family_id, variant_id, mode],
        ).fetchone()
        if eligible is None:
            raise VerdictError(
                f"Attempt {attempt_id} must be a clean, successful {mode} run "
                f"of {family_id}/{variant_id} to write a {stage} verdict"
            )
        if stage == "confirm" and eligible[0] != eligible[1]:
            raise VerdictError(
                f"Attempt {attempt_id} does not match the locked hash of {family_id}"
            )
        conn.execute(
            "INSERT INTO verdicts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                family_id,
                variant_id,
                stage,
                verdict,
                q_value,
                effect,
                ci_low,
                ci_high,
                n_independent,
                attempt_id,
            ],
        )


def _equal_number(left: float | None, right: float | None) -> bool:
    return left == right or (
        left is not None and right is not None and math.isnan(left) and math.isnan(right)
    )


def _compare_metrics(original: list[Metric], replayed: list[Metric]) -> list[str]:
    before = {(item.series, item.metric): item for item in original}
    after = {(item.series, item.metric): item for item in replayed}
    differences = []
    for series, metric in sorted(before.keys() | after.keys()):
        left = before.get((series, metric))
        right = after.get((series, metric))
        label = f"{series}/{metric}"
        if left is None:
            differences.append(f"{label}: added")
        elif right is None:
            differences.append(f"{label}: missing")
        else:
            for field in ("value", "ci_low", "ci_high"):
                prior = getattr(left, field)
                current = getattr(right, field)
                if not _equal_number(prior, current):
                    differences.append(f"{label} {field}: {prior!r} -> {current!r}")
    return differences


def _compare_trades(original: tuple[Trade, ...], replayed: tuple[Trade, ...]) -> list[str]:
    before = {(trade.fill_series, trade.fill_bar_end): trade for trade in original}
    after = {(trade.fill_series, trade.fill_bar_end): trade for trade in replayed}
    differences = []
    for key in sorted(before.keys() | after.keys()):
        series, bar_end = key
        label = f"{series}/{bar_end.isoformat()}"
        if key not in before:
            differences.append(f"{label}: added")
        elif key not in after:
            differences.append(f"{label}: missing")
        else:
            for field in fields(Trade):
                prior = getattr(before[key], field.name)
                current = getattr(after[key], field.name)
                if prior == current or (
                    isinstance(prior, float)
                    and isinstance(current, float)
                    and _equal_number(prior, current)
                ):
                    continue
                differences.append(f"{label} {field.name}: {prior!r} -> {current!r}")
    return differences


def _stored_metrics(conn: DuckDBPyConnection, attempt_id: str) -> list[Metric]:
    return [
        Metric(*row)
        for row in conn.execute(
            "SELECT series, metric, value, ci_low, ci_high FROM metrics WHERE attempt_id = ?",
            [attempt_id],
        ).fetchall()
    ]


def _stored_trades(conn: DuckDBPyConnection, attempt_id: str) -> tuple[Trade, ...]:
    return tuple(
        Trade(*row)
        for row in conn.execute(
            """
            SELECT decision_at, fill_series, fill_bar_end, fill_price, price_type, weight_before,
                weight_after, traded, cost_bps, synthetic_fill, first_return
            FROM trades WHERE attempt_id = ?
            ORDER BY fill_bar_end, fill_series
            """,
            [attempt_id],
        ).fetchall()
    )


def _stored_confirm_attempts(
    conn: DuckDBPyConnection, family_id: str, *, variant_id: str | None = None
) -> list[Attempt]:
    rows = conn.execute(
        """
        SELECT attempt_id, run_key, status, error, variant_id
        FROM runs WHERE family_id = ? AND mode = 'confirm' AND (? IS NULL OR variant_id = ?)
        ORDER BY started_at, attempt_id
        """,
        [family_id, variant_id, variant_id],
    ).fetchall()
    return [
        Attempt(
            attempt_id,
            key,
            status,
            error,
            _stored_metrics(conn, attempt_id),
            variant,
            _stored_trades(conn, attempt_id),
        )
        for attempt_id, key, status, error, variant in rows
    ]


def _record_confirm_error(
    registry: Registry,
    grant: ConfirmGrant,
    variant_id: str,
    start: date,
    end: date,
    *,
    seed: int,
    error: BaseException,
    now: Callable[[], datetime],
) -> Attempt:
    """Keep an attempt already recorded by execute, or record a failure during setup."""
    message = f"{type(error).__name__}: {error}"
    with registry._connection() as conn:
        existing = _stored_confirm_attempts(conn, grant.family_id, variant_id=variant_id)
        if existing:
            attempt = existing[0]
            if attempt.status == "running":
                conn.execute(
                    "UPDATE runs SET status = 'error', error = ?, finished_at = ? "
                    "WHERE attempt_id = ?",
                    [message, now(), attempt.attempt_id],
                )
                return replace(attempt, status="error", error=message)
            return attempt

        recorded_at = now()
        attempt_id = new_attempt_id(recorded_at)
        conn.execute(
            """
            INSERT INTO runs (
                attempt_id, run_key, family_id, family_sha256, variant_id, mode, start, "end",
                git_commit, git_dirty, snapshot_id, config_hash, seed, initiator, status,
                error, started_at, finished_at
            ) VALUES (
                ?, '', ?, ?, ?, 'confirm', ?, ?, '', TRUE, '', '', ?, 'owner', 'error', ?, ?, ?
            )
            """,
            [
                attempt_id,
                grant.family_id,
                grant.family_sha256,
                variant_id,
                start,
                end,
                seed,
                message,
                recorded_at,
                recorded_at,
            ],
        )
    return Attempt(attempt_id, "", "error", message, [], variant_id)


def replay(
    registry: Registry,
    repo_root: Path,
    data_root: Path,
    attempt_id: str,
    *,
    initiator: str,
    now: Callable[[], datetime],
    runner: Runner | None = None,
) -> ReplayResult:
    with registry._connection() as conn:
        row = conn.execute(
            """
            SELECT family_id, family_sha256, variant_id, mode, start, "end",
                snapshot_id, seed, status
            FROM runs WHERE attempt_id = ?
            """,
            [attempt_id],
        ).fetchone()
        if row is None:
            raise LookupError(f"Unknown attempt {attempt_id}")
        family_id, original_hash, variant_id, mode, start, end, snapshot_id, seed, status = row
        if mode == "confirm":
            raise ReplayError("confirm runs are not replayed; their metrics are final")
        if mode != "dev":
            raise ReplayError("Only dev runs can be replayed")
        if status != "ok":
            raise ReplayError(f"Attempt {attempt_id} must have status ok to be replayed")
        original = _stored_metrics(conn, attempt_id)
        original_trades = _stored_trades(conn, attempt_id)

    try:
        current_hash = family_sha256(family_path(repo_root, family_id))
    except FamilyError as error:
        raise ReplayError(str(error)) from error
    if current_hash != original_hash:
        raise ReplayError(f"The family file for {family_id} differs from attempt {attempt_id}")

    attempt = execute(
        registry,
        repo_root,
        data_root,
        family_id,
        variant_id,
        mode,
        start,
        end,
        initiator=initiator,
        now=now,
        runner=runner,
        snapshot_id=snapshot_id,
        seed=seed,
        replay_of=attempt_id,
    )
    if attempt.status == "ok":
        with registry._connection() as conn:
            replayed = _stored_metrics(conn, attempt.attempt_id)
            replayed_trades = _stored_trades(conn, attempt.attempt_id)
        differences = _compare_metrics(original, replayed)
        differences.extend(_compare_trades(original_trades, replayed_trades))
    else:
        differences = [attempt.error or f"Replay attempt ended with status {attempt.status}"]
    return ReplayResult(attempt_id, attempt, not differences, differences)
