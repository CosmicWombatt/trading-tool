from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from registry.conftest import CONFIRM_VISIBLE_DAILY_BARS, commit_config

from tt.registry import Registry
from tt.registry.confirm import ConfirmError, ConfirmGrant, _open_holdout
from tt.registry.families import FamilyLockError, family_sha256, lock_family
from tt.registry.runs import Attempt, Runner, RunOutput, execute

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


def test_open_holdout_once(
    registry: Registry, run_repo: Path, family_file: Path, ready: list[Attempt]
) -> None:
    grant = _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    assert isinstance(grant, ConfirmGrant)
    assert grant.family_id == "F0003"
    assert grant.family_sha256 == family_sha256(family_file)
    assert len(grant.grant_id) == 26
    with pytest.raises(ConfirmError, match="forward"):
        _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    with registry._connection() as conn:
        assert conn.execute(
            "SELECT family_id, grant_id, opened_at, attempt_ids FROM holdout_events"
        ).fetchall() == [("F0003", grant.grant_id, NOW, [])]


def test_refused_grants_write_no_event(
    registry: Registry, run_repo: Path, family_file: Path
) -> None:
    for initiator in ("ai", "codex"):
        with pytest.raises(PermissionError):
            _open_holdout(registry, run_repo, "F0003", "F0003", initiator=initiator, now=now)
    with pytest.raises(ConfirmError, match="typed"):
        _open_holdout(registry, run_repo, "F0003", "f0003", initiator="owner", now=now)
    with pytest.raises(ConfirmError, match="not locked"):
        _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)

    lock_family(registry, run_repo, "F0003", NOW)
    family_file.write_bytes(family_file.read_bytes() + b"\n# edited\n")
    with pytest.raises((FamilyLockError, ConfirmError)):
        _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []


@pytest.mark.parametrize("first, second", [("F0003", "F0004"), ("F0004", "F0003")])
def test_linked_families_share_one_opening(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    first: str,
    second: str,
    ready_family: Callable[[str], list[Attempt]],
) -> None:
    add_family(family_file, "F0004", supersedes="F0003")
    commit_config(run_repo)
    for family_id in (first, second):
        ready_family(family_id)

    _open_holdout(registry, run_repo, first, first, initiator="owner", now=now)
    with pytest.raises(ConfirmError, match="forward"):
        _open_holdout(registry, run_repo, second, second, initiator="owner", now=now)
    with registry._connection() as conn:
        assert conn.execute("SELECT family_id FROM holdout_events").fetchall() == [(first,)]


@pytest.mark.parametrize("source", ["yaml", "registry"])
def test_family_links_are_transitive(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    source: str,
    ready_family: Callable[[str], list[Attempt]],
) -> None:
    middle = add_family(family_file, "F0004", supersedes="F0003")
    add_family(family_file, "F0005", supersedes="F0004")
    if source == "registry":
        lock_family(registry, run_repo, "F0004", NOW)
        middle.unlink()
    commit_config(run_repo)
    for family_id in ("F0003", "F0005"):
        ready_family(family_id)

    _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    with pytest.raises(ConfirmError, match="forward"):
        _open_holdout(registry, run_repo, "F0005", "F0005", initiator="owner", now=now)


def test_execute_confirm(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    count_runner: Runner,
    ready_family: Callable[[str], list[Attempt]],
) -> None:
    add_family(family_file, "F0004")
    commit_config(run_repo)
    for family_id in ("F0003", "F0004"):
        ready_family(family_id)
    grant = _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    other = _open_holdout(registry, run_repo, "F0004", "F0004", initiator="owner", now=now)
    with registry._connection() as conn:
        before = conn.execute("SELECT * FROM runs ORDER BY attempt_id").fetchall()

    def evaluate(
        mode: str, grant: ConfirmGrant | None, initiator: str = "owner", variant_id: str = "v1"
    ) -> Attempt:
        return execute(
            registry,
            run_repo,
            run_repo / "data",
            "F0003",
            variant_id,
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
        assert conn.execute("SELECT * FROM runs ORDER BY attempt_id").fetchall() == before

    result = evaluate("confirm", grant)
    assert result.status == "ok"
    with registry._connection() as conn:
        assert conn.execute(
            "SELECT attempt_id, mode, status FROM runs WHERE mode = 'confirm'"
        ).fetchall() == [(result.attempt_id, "confirm", "ok")]
        assert conn.execute(
            "SELECT value FROM metrics WHERE attempt_id = ? AND metric = 'n_bars'",
            [result.attempt_id],
        ).fetchone() == (CONFIRM_VISIBLE_DAILY_BARS,)

    forged = replace(grant, grant_id="made-up")
    failure = evaluate("confirm", forged, variant_id="v2")
    assert failure.status == "error"
    assert failure.error is not None and failure.error.startswith("HoldoutError:")
    with registry._connection() as conn:
        assert conn.execute(
            "SELECT mode, status FROM runs WHERE attempt_id = ?", [failure.attempt_id]
        ).fetchone() == ("confirm", "error")


@pytest.fixture
def confirm_attempt(
    registry: Registry, run_repo: Path, ready: list[Attempt]
) -> Callable[..., Attempt]:
    grant = _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)

    def run(
        *,
        start: date = date(2022, 1, 1),
        end: date = date(2025, 12, 31),
        runner: Runner | None = None,
    ) -> Attempt:
        return execute(
            registry,
            run_repo,
            run_repo / "data",
            "F0003",
            "v1",
            "confirm",
            start,
            end,
            initiator="owner",
            now=now,
            grant=grant,
            runner=runner,
        )

    return run


@pytest.mark.parametrize(
    ("start", "end"),
    [(date(2022, 1, 1), date(2023, 12, 31)), (date(2022, 1, 2), date(2025, 12, 31))],
)
def test_confirm_execute_requires_the_full_holdout_window(
    registry: Registry, confirm_attempt: Callable[..., Attempt], start: date, end: date
) -> None:
    with pytest.raises(ValueError, match="holdout"):
        confirm_attempt(start=start, end=end)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs WHERE mode = 'confirm'").fetchall() == []


@pytest.mark.parametrize("first_status", ["ok", "error"])
def test_confirm_execute_refuses_a_second_attempt_for_the_same_variant(
    registry: Registry, confirm_attempt: Callable[..., Attempt], first_status: str
) -> None:
    def fail(*args: object) -> RunOutput:
        raise RuntimeError("variant failed")

    first = confirm_attempt(runner=fail if first_status == "error" else None)
    assert first.status == first_status
    with pytest.raises(ValueError, match="F0003/v1"):
        confirm_attempt()
    with registry._connection() as conn:
        assert conn.execute(
            "SELECT attempt_id, status FROM runs WHERE mode = 'confirm'"
        ).fetchall() == [(first.attempt_id, first_status)]
