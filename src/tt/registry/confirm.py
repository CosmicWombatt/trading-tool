"""Issue a one-time holdout grant for a locked hypothesis family."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tt.registry import Registry
from tt.registry.families import check_family, load_family
from tt.registry.runs import new_attempt_id


@dataclass(frozen=True)
class ConfirmGrant:
    family_id: str
    grant_id: str
    family_sha256: str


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


def open_holdout(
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
    _, family_sha256, locked_at = check_family(registry, repo_root, family_id)
    if locked_at is None:
        raise ConfirmError(f"Family {family_id} is not locked")

    # Keep the eligibility check and insert under the same registry write connection.
    with registry._connection() as conn:
        conn.begin()
        supersedes: list[tuple[str, str | None]] = conn.execute(
            "SELECT family_id, supersedes FROM families WHERE supersedes IS NOT NULL"
        ).fetchall()
        for path in sorted((repo_root / "config/families").glob("*.yaml")):
            family = load_family(path)
            supersedes.append((family.id, family.supersedes))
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

        opened_at = now()
        grant = ConfirmGrant(family_id, new_attempt_id(opened_at), family_sha256)
        conn.execute(
            "INSERT INTO holdout_events (family_id, grant_id, opened_at, attempt_ids) "
            "VALUES (?, ?, ?, [])",
            [family_id, grant.grant_id, opened_at],
        )
        conn.commit()
    return grant
