"""Confirm a locked hypothesis family once on the holdout."""

import os
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from fcntl import LOCK_EX, flock
from pathlib import Path
from secrets import token_hex

from duckdb import DuckDBPyConnection
from polars.exceptions import PolarsError

from tt.access import _grant_secret_hash, holdout_gaps, load_holdout_settings
from tt.config import Config, ConfigError, Settings, load_config
from tt.detect import DetectorError
from tt.registry import Registry
from tt.registry.families import (
    Family,
    FamilyError,
    _parse_locked_family,
    check_family,
    family_path,
    family_sha256,
    load_family,
)
from tt.registry.runs import (
    Attempt,
    NoEngineError,
    Runner,
    Verdict,
    _record_confirm_error,
    _stored_confirm_attempts,
    check_runner,
    config_hash,
    execute,
    git_state,
    new_attempt_id,
)
from tt.registry.verdicts import write_confirm_verdicts
from tt.signals import SignalError, SignalSpec
from tt.store.snapshot import _snapshot_lock, read_current
from tt.validate.families import ComparatorError, outcome_series

_MISSING_SNAPSHOT = "The live snapshot is missing or unreadable. The holdout was not used."


@dataclass(frozen=True)
class _ConfirmInputs:
    family: Family
    family_sha256: str
    snapshot_id: str
    git_commit: str
    config_hash: str
    config: Config
    holdout: Settings


@dataclass(frozen=True)
class ConfirmGrant:
    family_id: str
    grant_id: str
    family_sha256: str
    secret: str = field(repr=False)
    _inputs: _ConfirmInputs | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ConfirmResult:
    family_id: str
    attempts: list[Attempt]
    finished_only: bool
    not_run: list[str]
    family: Family
    verdicts: list[Verdict]


class ConfirmError(ValueError):
    """The family is ineligible to open the holdout."""


class ConfirmFinalizationError(ConfirmError):
    """The holdout runs ended and their verdict transaction failed."""

    def __init__(self, family: Family, attempts: list[Attempt], message: str) -> None:
        super().__init__(message)
        self.family = family
        self.attempts = attempts


def _related_families(family_id: str, supersedes: list[tuple[str, str | None]]) -> set[str]:
    links: dict[str, set[str]] = defaultdict(set)
    for child, parent in supersedes:
        if parent is not None:
            links[child].add(parent)
            links[parent].add(child)

    related = {family_id}
    pending = [family_id]
    while pending:
        unseen = links[pending.pop()] - related
        related.update(unseen)
        pending.extend(unseen)
    return related


def _confirmation_state(conn: DuckDBPyConnection, family_id: str) -> tuple[bool, bool]:
    row = conn.execute(
        """
        SELECT f.confirmed_at IS NOT NULL, h.family_id IS NOT NULL
        FROM families f LEFT JOIN holdout_events h USING (family_id)
        WHERE f.family_id = ?
        """,
        [family_id],
    ).fetchone()
    return (False, False) if row is None else (row[0], row[1])


def confirmation_pending(registry: Registry, family_id: str) -> bool:
    """Return whether a recorded opening still needs to be finalized."""
    with registry._connection() as conn:
        confirmed, opened = _confirmation_state(conn, family_id)
    return opened and not confirmed


def recovery_message(family_id: str) -> str:
    return f"The holdout is used. Please run tt confirm {family_id} again to finalise."


def _require_unused(conn: DuckDBPyConnection, repo_root: Path, family_id: str) -> None:
    confirmed, _ = _confirmation_state(conn, family_id)
    if confirmed:
        raise ConfirmError(f"Family {family_id} is already confirmed")

    supersedes: list[tuple[str, str | None]] = conn.execute(
        "SELECT family_id, supersedes FROM families WHERE supersedes IS NOT NULL"
    ).fetchall()
    try:
        for path in sorted((repo_root / "config/families").glob("*.yaml")):
            family = load_family(path)
            supersedes.append((family.id, family.supersedes))
    except FamilyError as error:
        raise ConfirmError(str(error)) from error
    related = _related_families(family_id, supersedes)
    used = conn.execute(
        "SELECT family_id FROM holdout_events WHERE family_id IN (SELECT unnest(?)) "
        "ORDER BY family_id LIMIT 1",
        [sorted(related)],
    ).fetchone()
    if used is not None:
        raise ConfirmError(
            f"{used[0]} has already opened the holdout. "
            "New variants of a question can earn only forward evidence."
        )


def preflight(registry: Registry, repo_root: Path, family_id: str) -> Family:
    """Check eligibility and snapshot coverage without opening the holdout."""
    return _checked_inputs(registry, repo_root, repo_root / "data", family_id).family


def _covered_snapshot(
    data_root: Path, family: Family, config: Config, specs: list[SignalSpec]
) -> str:
    try:
        outcome = outcome_series(config, family, family.claim_type).id
    except ComparatorError as error:
        raise ConfirmError(f"{error}. The holdout was not used.") from error
    bar_inputs = {(outcome, "1d"), (outcome, family.timeframe)}
    observation_inputs = set()
    price_ids = {
        series for instrument in config.instruments.values() for series in instrument.series
    }
    for spec in specs:
        for series in spec.inputs:
            if series in price_ids:
                bar_inputs.add((series, spec.timeframe))
            elif series in config.observations:
                observation_inputs.add(series)
            else:
                raise ConfirmError(f"Unknown signal input {series!r}. The holdout was not used.")

    try:
        snapshot_id = read_current(data_root)
        if not snapshot_id:
            raise FileNotFoundError("Missing CURRENT")
        gaps = holdout_gaps(data_root, snapshot_id, bar_inputs, observation_inputs)
    except (OSError, ValueError, PolarsError) as error:
        raise ConfirmError(_MISSING_SNAPSHOT) from error
    if gaps:
        raise ConfirmError("The holdout was not used. " + ". ".join(gaps) + ".")
    return snapshot_id


def _checked_inputs(
    registry: Registry, repo_root: Path, data_root: Path, family_id: str
) -> _ConfirmInputs:
    try:
        family, digest, locked_at = check_family(registry, repo_root, family_id)
    except FamilyError as error:
        raise ConfirmError(str(error)) from error
    if locked_at is None:
        raise ConfirmError(f"Family {family_id} is not locked")

    with registry._connection() as conn:
        _require_unused(conn, repo_root, family_id)
    try:
        commit, dirty = git_state(repo_root)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ConfirmError("Could not check the working tree") from error
    if dirty:
        raise ConfirmError("The working tree is dirty")
    try:
        config = load_config(repo_root)
        current_config = config_hash(repo_root)
    except (OSError, ConfigError) as error:
        raise ConfirmError("Could not read the current repository configuration") from error
    try:
        specs = check_runner(family, config)
    except (NoEngineError, SignalError, DetectorError) as error:
        raise ConfirmError(str(error)) from error

    with registry._connection() as conn:
        matches: dict[str, tuple[bool, bool]] = {
            variant_id: (config_matches, commit_matches)
            for variant_id, config_matches, commit_matches in conn.execute(
                """
                SELECT variant_id, bool_or(config_hash = ?),
                    bool_or(config_hash = ? AND git_commit = ?)
                FROM runs
                WHERE family_id = ? AND family_sha256 = ? AND mode = 'dev'
                    AND status = 'ok' AND NOT git_dirty AND replay_of IS NULL
                GROUP BY variant_id
                """,
                [current_config, current_config, commit, family_id, digest],
            ).fetchall()
        }
    missing, stale_config, stale_code = [], [], []
    for variant in family.variants:
        if variant.id not in matches:
            missing.append(variant.id)
        elif not matches[variant.id][0]:
            stale_config.append(variant.id)
        elif not matches[variant.id][1]:
            stale_code.append(variant.id)
    problems = []
    if missing:
        problems.append(
            "Variants need a clean, successful dev run on the current family file: "
            + ", ".join(missing)
        )
    if stale_config:
        problems.append(
            "The settings changed. Rerun variants " + ", ".join(stale_config) + " in dev"
        )
    if stale_code:
        problems.append(
            f"The code changed since the dev runs. Run tt dev run {family_id} again "
            f"for variants {', '.join(stale_code)}"
        )
    if problems:
        raise ConfirmError(". ".join(problems) + ". The holdout was not used.")
    snapshot_id = _covered_snapshot(data_root, family, config, specs)
    return _ConfirmInputs(
        family, digest, snapshot_id, commit, current_config, config, load_holdout_settings()
    )


def _open_holdout(
    registry: Registry,
    repo_root: Path,
    family_id: str,
    typed: str,
    *,
    initiator: str,
    now: Callable[[], datetime],
    data_root: Path | None = None,
    expected_commit: str | None = None,
) -> ConfirmGrant:
    if initiator != "owner":
        raise PermissionError("Only the owner can open the holdout")
    if typed != family_id:
        raise ConfirmError(f"The typed confirmation must exactly match {family_id}")
    inputs = _checked_inputs(registry, repo_root, data_root or repo_root / "data", family_id)
    if expected_commit is not None and inputs.git_commit != expected_commit:
        # This process still holds the code of the commit it started from.
        raise ConfirmError(
            f"The code changed while waiting. Run tt confirm {family_id} again. "
            "The holdout was not used."
        )

    # Recheck the one-time opening within the write transaction.
    with registry._connection() as conn:
        conn.begin()
        _require_unused(conn, repo_root, family_id)
        locked = conn.execute(
            "SELECT sha256 FROM families WHERE family_id = ?", [family_id]
        ).fetchone()
        if locked is None:
            raise ConfirmError(f"Family {family_id} is not locked")
        try:
            digest = family_sha256(family_path(repo_root, family_id))
        except FamilyError as error:
            raise ConfirmError(str(error)) from error
        if digest != locked[0] or digest != inputs.family_sha256:
            raise ConfirmError(f"Family {family_id} locked file changed. A change is a new family.")

        opened_at = now()
        grant = ConfirmGrant(family_id, new_attempt_id(opened_at), digest, token_hex(32), inputs)
        conn.execute(
            """
            INSERT INTO holdout_events (family_id, grant_id, opened_at, attempt_ids, secret_sha256)
            VALUES (?, ?, ?, [], ?)
            """,
            [family_id, grant.grant_id, opened_at, _grant_secret_hash(grant)],
        )
        conn.commit()
    return grant


@contextmanager
def _confirmation_lock(repo_root: Path) -> Iterator[None]:
    # Serialize confirmations so a second process cannot finalize an active run.
    fd = os.open(repo_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(fd, LOCK_EX)
        yield
    finally:
        os.close(fd)


def _locked_family(conn: DuckDBPyConnection, family_id: str) -> Family:
    row = conn.execute("SELECT yaml FROM families WHERE family_id = ?", [family_id]).fetchone()
    if row is None:
        raise ConfirmError(f"Family {family_id} is not locked")
    # Recovery uses the locked YAML even if the working copy has moved or changed.
    return _parse_locked_family(family_id, row[0])


def _append_attempt(registry: Registry, grant: ConfirmGrant, attempt: Attempt) -> None:
    with registry._connection() as conn:
        conn.execute(
            "UPDATE holdout_events SET attempt_ids = list_append(attempt_ids, ?) "
            "WHERE grant_id = ? AND NOT list_contains(attempt_ids, ?)",
            [attempt.attempt_id, grant.grant_id, attempt.attempt_id],
        )


def confirm(
    registry: Registry,
    repo_root: Path,
    data_root: Path,
    family_id: str,
    typed: str,
    *,
    now: Callable[[], datetime],
    runner: Runner | None = None,
    expected_commit: str | None = None,
) -> ConfirmResult:
    with _confirmation_lock(repo_root):
        with registry._connection() as conn:
            confirmed, opened = _confirmation_state(conn, family_id)
        if confirmed:
            raise ConfirmError(f"Family {family_id} is already confirmed")
        if typed != family_id:
            raise ConfirmError(f"The typed confirmation must exactly match {family_id}")

        grant = None
        try:
            attempts = []
            # Confirmation always acquires its repository lock before the publication lock.
            with ExitStack() as locks:
                if not opened:
                    try:
                        locks.enter_context(_snapshot_lock(data_root))
                    except OSError as error:
                        raise ConfirmError(_MISSING_SNAPSHOT) from error
                if opened:
                    with registry._connection() as conn:
                        # A run still marked running belongs to a process that was killed.
                        conn.execute(
                            """
                            UPDATE runs SET status = 'error', finished_at = ?,
                                error = 'Interrupted: the process stopped before the run finished'
                            WHERE family_id = ? AND mode = 'confirm' AND status = 'running'
                            """,
                            [now(), family_id],
                        )
                        attempts = _stored_confirm_attempts(conn, family_id)
                        family = _locked_family(conn, family_id)
                else:
                    grant = _open_holdout(
                        registry,
                        repo_root,
                        family_id,
                        typed,
                        initiator="owner",
                        now=now,
                        data_root=data_root,
                        expected_commit=expected_commit,
                    )
                    assert grant._inputs is not None
                    family = grant._inputs.family
                    holdout = grant._inputs.holdout
                    start, end = holdout.holdout_start, holdout.holdout_end
                    for variant in family.variants:
                        try:
                            attempt = execute(
                                registry,
                                repo_root,
                                data_root,
                                family_id,
                                variant.id,
                                "confirm",
                                start,
                                end,
                                initiator="owner",
                                now=now,
                                runner=runner,
                                grant=grant,
                                snapshot_id=grant._inputs.snapshot_id,
                            )
                        except BaseException as error:
                            attempt = _record_confirm_error(
                                registry,
                                grant,
                                variant.id,
                                start,
                                end,
                                error=error,
                                now=now,
                            )
                            if not isinstance(error, Exception):
                                _append_attempt(registry, grant, attempt)
                                raise
                        _append_attempt(registry, grant, attempt)
                        attempts.append(attempt)

            variants = [variant.id for variant in family.variants]
            variant_order = {variant_id: index for index, variant_id in enumerate(variants)}
            attempts.sort(key=lambda attempt: variant_order.get(attempt.variant_id, len(variants)))

            try:
                with registry._connection() as conn:
                    conn.begin()
                    verdicts = write_confirm_verdicts(conn, family_id, now)
                    conn.execute(
                        "UPDATE families SET confirmed_at = ? WHERE family_id = ?",
                        [now(), family_id],
                    )
                    conn.commit()
            except Exception as error:
                raise ConfirmFinalizationError(family, attempts, str(error)) from error
        except BaseException as error:
            if opened or grant is not None:
                error.add_note(recovery_message(family_id))
            raise

        attempted = {attempt.variant_id for attempt in attempts}
        not_run = [variant_id for variant_id in variants if variant_id not in attempted]
        return ConfirmResult(
            family_id,
            attempts,
            finished_only=opened,
            not_run=not_run,
            family=family,
            verdicts=verdicts,
        )
