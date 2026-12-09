from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from tt.registry import Registry
from tt.registry.confirm import ConfirmError, ConfirmGrant, open_holdout
from tt.registry.families import FamilyLockError, family_sha256, lock_family
from tt.registry.runs import Attempt, Runner, execute

NOW = datetime(2026, 12, 10, tzinfo=UTC)


def now() -> datetime:
    return NOW


def add_family(family_file: Path, family_id: str, supersedes: str | None = None) -> Path:
    sibling = family_file.with_name(f"{family_id}-fixture.yaml")
    contents = family_file.read_text(encoding="utf-8").replace("id: F0003", f"id: {family_id}")
    if supersedes is not None:
        contents += f"\nsupersedes: {supersedes}\n"
    sibling.write_text(contents, encoding="utf-8")
    return sibling


def test_open_holdout_once(registry: Registry, run_repo: Path, family_file: Path) -> None:
    lock_family(registry, run_repo, "F0003", NOW)
    grant = open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    assert isinstance(grant, ConfirmGrant)
    assert grant.family_id == "F0003"
    assert grant.family_sha256 == family_sha256(family_file)
    assert len(grant.grant_id) == 26
    with pytest.raises(ConfirmError, match="forward"):
        open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    with registry._connection() as conn:
        assert conn.execute(
            "SELECT family_id, grant_id, opened_at, attempt_ids FROM holdout_events"
        ).fetchall() == [("F0003", grant.grant_id, NOW, [])]


def test_refused_grants_write_no_event(
    registry: Registry, run_repo: Path, family_file: Path
) -> None:
    for initiator in ("ai", "codex"):
        with pytest.raises(PermissionError):
            open_holdout(registry, run_repo, "F0003", "F0003", initiator=initiator, now=now)
    with pytest.raises(ConfirmError, match="typed"):
        open_holdout(registry, run_repo, "F0003", "f0003", initiator="owner", now=now)
    with pytest.raises(ConfirmError, match="not locked"):
        open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)

    lock_family(registry, run_repo, "F0003", NOW)
    family_file.write_bytes(family_file.read_bytes() + b"\n# edited\n")
    with pytest.raises((FamilyLockError, ConfirmError)):
        open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []


@pytest.mark.parametrize("first, second", [("F0003", "F0004"), ("F0004", "F0003")])
def test_linked_families_share_one_opening(
    registry: Registry, run_repo: Path, family_file: Path, first: str, second: str
) -> None:
    add_family(family_file, "F0004", supersedes="F0003")
    for family_id in (first, second):
        lock_family(registry, run_repo, family_id, NOW)

    open_holdout(registry, run_repo, first, first, initiator="owner", now=now)
    with pytest.raises(ConfirmError, match="forward"):
        open_holdout(registry, run_repo, second, second, initiator="owner", now=now)
    with registry._connection() as conn:
        assert conn.execute("SELECT family_id FROM holdout_events").fetchall() == [(first,)]


@pytest.mark.parametrize("source", ["yaml", "registry"])
def test_family_links_are_transitive(
    registry: Registry, run_repo: Path, family_file: Path, source: str
) -> None:
    middle = add_family(family_file, "F0004", supersedes="F0003")
    add_family(family_file, "F0005", supersedes="F0004")
    if source == "registry":
        lock_family(registry, run_repo, "F0004", NOW)
        middle.unlink()
    for family_id in ("F0003", "F0005"):
        lock_family(registry, run_repo, family_id, NOW)

    open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    with pytest.raises(ConfirmError, match="forward"):
        open_holdout(registry, run_repo, "F0005", "F0005", initiator="owner", now=now)


def test_execute_confirm(
    registry: Registry, run_repo: Path, family_file: Path, count_runner: Runner
) -> None:
    add_family(family_file, "F0004")
    for family_id in ("F0003", "F0004"):
        lock_family(registry, run_repo, family_id, NOW)
    grant = open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    other = open_holdout(registry, run_repo, "F0004", "F0004", initiator="owner", now=now)

    def evaluate(mode: str, grant: ConfirmGrant | None, initiator: str = "owner") -> Attempt:
        return execute(
            registry,
            run_repo,
            run_repo / "data",
            "F0003",
            "v1",
            mode,
            date(2022, 1, 1),
            date(2025, 12, 31),
            initiator=initiator,
            now=now,
            runner=count_runner,
            grant=grant,
        )

    for mode, supplied in (("confirm", None), ("confirm", other), ("dev", grant)):
        with pytest.raises(ValueError):
            evaluate(mode, supplied)
    for initiator in ("ai", "codex"):
        with pytest.raises(PermissionError):
            evaluate("confirm", grant, initiator=initiator)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs").fetchall() == []

    result = evaluate("confirm", grant)
    assert result.status == "ok"
    with registry._connection() as conn:
        assert conn.execute("SELECT attempt_id, mode, status FROM runs").fetchall() == [
            (result.attempt_id, "confirm", "ok")
        ]
        assert conn.execute(
            "SELECT value FROM metrics WHERE attempt_id = ? AND metric = 'n_bars'",
            [result.attempt_id],
        ).fetchone() == (5.0,)

    forged = ConfirmGrant(grant.family_id, "made-up", grant.family_sha256)
    failure = evaluate("confirm", forged)
    assert failure.status == "error"
    assert failure.error is not None and failure.error.startswith("HoldoutError:")
    with registry._connection() as conn:
        assert conn.execute(
            "SELECT mode, status FROM runs WHERE attempt_id = ?", [failure.attempt_id]
        ).fetchone() == ("confirm", "error")
