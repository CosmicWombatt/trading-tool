"""Confirm a locked hypothesis family once on the holdout."""

import os
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from fcntl import LOCK_EX, flock
from hashlib import sha256
from pathlib import Path
from secrets import token_hex

from duckdb import DuckDBPyConnection

from tt.access import load_holdout_settings
from tt.config import load_settings
from tt.registry import Registry
from tt.registry.families import (
    Family,
    FamilyError,
    _parse_family,
    check_family,
    family_path,
    family_sha256,
    load_family,
)
from tt.registry.runs import (
    Attempt,
    NoEngineError,
    Runner,
    _record_confirm_error,
    _stored_confirm_attempts,
    config_hash,
    execute,
    git_state,
    new_attempt_id,
    runner_for,
)


@dataclass(frozen=True)
class ConfirmGrant:
    family_id: str
    grant_id: str
    family_sha256: str
    secret: str = field(repr=False)


@dataclass(frozen=True)
class ConfirmResult:
    family_id: str
    attempts: list[Attempt]
    finished_only: bool
    not_run: list[str]


class ConfirmError(ValueError):
    """The family is ineligible to open the holdout."""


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
    """Check eligibility without opening the holdout."""
    try:
        family, digest, locked_at = check_family(registry, repo_root, family_id)
    except FamilyError as error:
        raise ConfirmError(str(error)) from error
    if locked_at is None:
        raise ConfirmError(f"Family {family_id} is not locked")

    with registry._connection() as conn:
        _require_unused(conn, repo_root, family_id)
    try:
        _, dirty = git_state(repo_root)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ConfirmError("Could not check the working tree") from error
    if dirty:
        raise ConfirmError("The working tree is dirty")
    try:
        runner_for(family)
    except NoEngineError as error:
        raise ConfirmError(str(error)) from error

    try:
        current_config = config_hash(repo_root)
    except OSError as error:
        raise ConfirmError("Could not read the current settings and instruments") from error
    with registry._connection() as conn:
        matching_config: dict[str, bool] = dict(
            conn.execute(
                """
                SELECT variant_id, bool_or(config_hash = ?) FROM runs
                WHERE family_id = ? AND family_sha256 = ? AND mode = 'dev'
                    AND status = 'ok' AND NOT git_dirty AND replay_of IS NULL
                GROUP BY variant_id
                """,
                [current_config, family_id, digest],
            ).fetchall()
        )
    missing = [variant.id for variant in family.variants if variant.id not in matching_config]
    stale = [variant.id for variant in family.variants if matching_config.get(variant.id) is False]
    problems = []
    if missing:
        problems.append(
            "Variants need a clean, successful dev run on the current family file: "
            + ", ".join(missing)
        )
    if stale:
        problems.append("The settings changed. Rerun variants " + ", ".join(stale) + " in dev")
    if problems:
        raise ConfirmError(". ".join(problems))
    return family


def _open_holdout(
    registry: Registry,
    repo_root: Path,
    family_id: str,
    typed: str,
    *,
    initiator: str,
    now: Callable[[], datetime],
) -> ConfirmGrant:
    if initiator != "owner":
        raise PermissionError("Only the owner can open the holdout")
    if typed != family_id:
        raise ConfirmError(f"The typed confirmation must exactly match {family_id}")
    preflight(registry, repo_root, family_id)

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
        if digest != locked[0]:
            raise ConfirmError(f"Family {family_id} locked file changed. A change is a new family.")

        opened_at = now()
        grant = ConfirmGrant(family_id, new_attempt_id(opened_at), digest, token_hex(32))
        conn.execute(
            """
            INSERT INTO holdout_events (family_id, grant_id, opened_at, attempt_ids, secret_sha256)
            VALUES (?, ?, ?, [], ?)
            """,
            [family_id, grant.grant_id, opened_at, sha256(grant.secret.encode()).hexdigest()],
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


def _locked_variant_ids(conn: DuckDBPyConnection, family_id: str) -> list[str]:
    row = conn.execute("SELECT yaml FROM families WHERE family_id = ?", [family_id]).fetchone()
    if row is None:
        raise ConfirmError(f"Family {family_id} is not locked")
    # Recovery uses the locked YAML even if the working copy has moved or changed.
    family = _parse_family(Path(f"{family_id}-locked.yaml"), row[0])
    return [variant.id for variant in family.variants]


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
) -> ConfirmResult:
    with _confirmation_lock(repo_root):
        with registry._connection() as conn:
            confirmed, opened = _confirmation_state(conn, family_id)
        if confirmed:
            raise ConfirmError(f"Family {family_id} is already confirmed")
        if typed != family_id:
            raise ConfirmError(f"The typed confirmation must exactly match {family_id}")

        # Read everything the runs need before the holdout opens, so a failure here uses nothing.
        holdout = load_holdout_settings() if not opened else None
        seed = load_settings(repo_root).seed if not opened else 0
        with registry._connection() as conn:
            variants = _locked_variant_ids(conn, family_id)

        grant = None
        try:
            if holdout is not None:
                grant = _open_holdout(
                    registry, repo_root, family_id, typed, initiator="owner", now=now
                )

            attempts = []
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

            if holdout is not None:
                assert grant is not None
                start, end = holdout.holdout_start, holdout.holdout_end
                for variant_id in variants:
                    try:
                        attempt = execute(
                            registry,
                            repo_root,
                            data_root,
                            family_id,
                            variant_id,
                            "confirm",
                            start,
                            end,
                            initiator="owner",
                            now=now,
                            runner=runner,
                            grant=grant,
                        )
                    except BaseException as error:
                        attempt = _record_confirm_error(
                            registry, grant, variant_id, start, end, seed=seed, error=error, now=now
                        )
                        if not isinstance(error, Exception):
                            _append_attempt(registry, grant, attempt)
                            raise
                    _append_attempt(registry, grant, attempt)
                    attempts.append(attempt)

            finished_at = now()
            with registry._connection() as conn:
                conn.execute(
                    "UPDATE families SET confirmed_at = ? WHERE family_id = ?",
                    [finished_at, family_id],
                )
        except BaseException as error:
            if opened or grant is not None:
                error.add_note(recovery_message(family_id))
            raise

        variant_order = {variant_id: index for index, variant_id in enumerate(variants)}
        attempts.sort(key=lambda attempt: variant_order.get(attempt.variant_id, len(variants)))
        attempted = {attempt.variant_id for attempt in attempts}
        not_run = [variant_id for variant_id in variants if variant_id not in attempted]
        return ConfirmResult(family_id, attempts, finished_only=opened, not_run=not_run)
