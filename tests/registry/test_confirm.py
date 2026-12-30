from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from registry.conftest import CONFIRM_VISIBLE_DAILY_BARS, HOLDOUT_DAILY_BARS, commit_config

from tt.access import DataAccess, HoldoutError
from tt.registry import Registry
from tt.registry import confirm as confirmation
from tt.registry.confirm import ConfirmError, ConfirmGrant, _open_holdout
from tt.registry.families import (
    FamilyLockError,
    family_sha256,
    load_family,
    lock_family,
    trial_sha256,
)
from tt.registry.runs import (
    RUNNERS,
    Attempt,
    Metric,
    Runner,
    RunOutput,
    VerdictError,
    config_hash,
    git_state,
    write_verdict,
)
from tt.signals import SIGNALS

NOW = datetime(2026, 12, 10, tzinfo=UTC)


def now() -> datetime:
    return NOW


def holdout_events(registry: Registry) -> list[tuple[str, list[str]]]:
    with registry._connection() as conn:
        return conn.execute("SELECT family_id, attempt_ids FROM holdout_events").fetchall()


def confirmed_at(registry: Registry) -> datetime | None:
    with registry._connection() as conn:
        row = conn.execute("SELECT confirmed_at FROM families WHERE family_id = 'F0003'").fetchone()
    assert row is not None
    return row[0]


def test_only_confirm_module_can_open_the_holdout() -> None:
    src = Path(__file__).parents[2] / "src/tt"
    confirm_module = src / "registry/confirm.py"
    for path in src.rglob("*"):
        if path.is_file() and path != confirm_module and "__pycache__" not in path.parts:
            contents = path.read_bytes()
            assert b"_open_holdout" not in contents, path
            assert b"open_holdout(" not in contents, path
    assert hasattr(confirmation, "_open_holdout")
    assert not hasattr(confirmation, "open_holdout")


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("unlocked", "not locked"),
        ("missing attempt", "v2"),
        ("failed attempt", "v2"),
        ("dirty attempt", "v2"),
        ("old file attempt", "v2"),
        ("dirty tree", "dirty"),
        ("unregistered signal", "unknown signal"),
        ("edited after lock", "locked file changed"),
    ],
)
def test_preflight_refuses_unready_families(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    dev_attempt: Callable[..., Attempt],
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
    message: str,
) -> None:
    if problem == "old file attempt":
        assert dev_attempt("v2").status == "ok"
        family_file.write_bytes(family_file.read_bytes() + b"\n# edit before lock\n")
        commit_config(run_repo)
    if problem != "unlocked":
        lock_family(registry, run_repo, "F0003", NOW)
    assert dev_attempt("v1").status == "ok"

    untracked = run_repo / "untracked"
    if problem == "dirty attempt":
        untracked.touch()
        assert dev_attempt("v2").status == "ok"
        untracked.unlink()
    elif problem == "failed attempt":

        def fail(*args: object) -> RunOutput:
            raise RuntimeError("dev error")

        assert dev_attempt("v2", runner=fail).status == "error"
    elif problem not in ("missing attempt", "old file attempt"):
        assert dev_attempt("v2").status == "ok"

    if problem == "dirty tree":
        untracked.touch()
    if problem == "unregistered signal":
        monkeypatch.delitem(SIGNALS, "donalt.range_reclaim@1")
    if problem == "edited after lock":
        family_file.write_bytes(family_file.read_bytes() + b"\n# edit after lock\n")

    with pytest.raises(ConfirmError, match=message):
        confirmation.preflight(registry, run_repo, "F0003")
    with pytest.raises(ConfirmError, match=message):
        _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    assert holdout_events(registry) == []


def test_confirm_records_each_variant_and_accepts_only_matching_verdicts(
    registry: Registry, run_repo: Path, ready: list[Attempt]
) -> None:
    result = confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "F0003", now=now)
    assert result.family_id == "F0003"
    assert not result.finished_only
    ids = [item.attempt_id for item in result.attempts]
    assert len(ids) == 2
    assert holdout_events(registry) == [("F0003", ids)]
    assert confirmed_at(registry) == NOW
    with registry._connection() as conn:
        assert conn.execute(
            'SELECT variant_id, attempt_id, mode, start, "end", initiator, status FROM runs '
            "WHERE mode = 'confirm' ORDER BY variant_id"
        ).fetchall() == [
            (variant, attempt_id, "confirm", date(2022, 1, 1), date(2025, 12, 31), "owner", "ok")
            for variant, attempt_id in zip(("v1", "v2"), ids, strict=True)
        ]
        assert conn.execute(
            "SELECT attempt_id, series, value FROM metrics "
            "WHERE metric = 'n_bars' AND attempt_id IN (SELECT unnest(?)) ORDER BY attempt_id",
            [ids],
        ).fetchall() == [
            (attempt_id, "BTC.spot.test", CONFIRM_VISIBLE_DAILY_BARS) for attempt_id in sorted(ids)
        ]

    def verdict(attempt_id: str) -> None:
        with registry._connection() as conn:
            write_verdict(
                conn,
                family_id="F0003",
                variant_id="v1",
                stage="confirm",
                verdict="supported",
                attempt_id=attempt_id,
                decided_at=NOW,
            )

    assert [row.attempt_id for row in result.verdicts] == ids
    with pytest.raises(VerdictError, match="already written"):
        verdict(ids[0])
    with registry._connection() as conn:
        conn.execute(
            "INSERT INTO runs SELECT * REPLACE ('wrong-hash' AS attempt_id, ? AS family_sha256) "
            "FROM runs WHERE attempt_id = ?",
            ["0" * 64, ids[0]],
        )
    with pytest.raises(VerdictError, match="locked"):
        verdict("wrong-hash")


def test_second_confirmation_cannot_run_again(
    registry: Registry, run_repo: Path, ready: list[Attempt]
) -> None:
    result = confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "F0003", now=now)
    with pytest.raises(ConfirmError, match="already confirmed"):
        confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "F0003", now=now)
    assert holdout_events(registry) == [("F0003", [item.attempt_id for item in result.attempts])]
    with registry._connection() as conn:
        assert conn.execute("SELECT count(*) FROM runs WHERE mode = 'confirm'").fetchone() == (2,)


def test_variant_error_is_recorded_and_confirmation_is_final(
    registry: Registry, run_repo: Path, ready: list[Attempt], count_runner: Runner
) -> None:
    observed_events = []

    def fail_second(*args) -> RunOutput:
        observed_events.append(holdout_events(registry))
        if args[2].id == "v2":
            raise RuntimeError("v2 failed")
        return count_runner(*args)

    result = confirmation.confirm(
        registry, run_repo, run_repo / "data", "F0003", "F0003", now=now, runner=fail_second
    )
    first, second = result.attempts
    assert first.status == "ok"
    assert second.status == "error"
    assert second.error == "RuntimeError: v2 failed"
    assert observed_events == [[("F0003", [])], [("F0003", [first.attempt_id])]]
    assert holdout_events(registry) == [("F0003", [first.attempt_id, second.attempt_id])]
    assert confirmed_at(registry) == NOW


def test_error_before_execute_creates_a_confirm_attempt(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    ready: list[Attempt],
    count_runner: Runner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    digest = family_sha256(family_file)
    family = load_family(family_file)
    trial_hash = trial_sha256(family, family.variants[1])
    seen = []

    original = confirmation.execute
    commit, _ = git_state(run_repo)

    def runner(*args) -> RunOutput:
        seen.append(args[2].id)
        return count_runner(*args)

    def fail_before_recording(*args, **kwargs) -> Attempt:
        if args[4] == "v2":
            raise FamilyLockError("setup failed before execute recorded a row")
        return original(*args, **kwargs)

    monkeypatch.setattr(confirmation, "execute", fail_before_recording)
    result = confirmation.confirm(
        registry, run_repo, run_repo / "data", "F0003", "F0003", now=now, runner=runner
    )
    first, second = result.attempts
    assert seen == ["v1"]
    assert first.status == "ok"
    assert second.status == "error"
    assert second.error is not None and second.error.startswith("FamilyLockError:")
    assert holdout_events(registry) == [("F0003", [first.attempt_id, second.attempt_id])]
    assert confirmed_at(registry) == NOW
    with registry._connection() as conn:
        assert conn.execute(
            """
            SELECT family_id, variant_id, mode, start, "end", initiator, family_sha256,
                git_commit, snapshot_id, config_hash, run_key, git_dirty, seed, status, error,
                started_at, finished_at, trial_sha256
            FROM runs WHERE attempt_id = ?
            """,
            [second.attempt_id],
        ).fetchone() == (
            "F0003",
            "v2",
            "confirm",
            date(2022, 1, 1),
            date(2025, 12, 31),
            "owner",
            digest,
            commit,
            "S-covering",
            config_hash(run_repo),
            "",
            False,
            20261209,
            "error",
            second.error,
            NOW,
            NOW,
            trial_hash,
        )


def test_interruption_is_recorded_once_and_reraised(
    registry: Registry, run_repo: Path, ready: list[Attempt], count_runner: Runner
) -> None:
    def interrupt_second(*args) -> RunOutput:
        if args[2].id == "v2":
            raise KeyboardInterrupt("interrupted")
        return count_runner(*args)

    data_root = run_repo / "data"
    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        confirmation.confirm(
            registry, run_repo, data_root, "F0003", "F0003", now=now, runner=interrupt_second
        )
    assert confirmed_at(registry) is None
    with registry._connection() as conn:
        attempts = conn.execute(
            "SELECT attempt_id, status FROM runs WHERE mode = 'confirm' ORDER BY variant_id"
        ).fetchall()
    assert [status for _, status in attempts] == ["ok", "error"]
    assert holdout_events(registry) == [("F0003", [attempt_id for attempt_id, _ in attempts])]

    result = confirmation.confirm(registry, run_repo, data_root, "F0003", "F0003", now=now)
    assert result.finished_only
    assert result.not_run == []
    assert [(attempt.attempt_id, attempt.status) for attempt in result.attempts] == attempts
    assert result.attempts[1].error == "KeyboardInterrupt: interrupted"
    assert (
        Metric("BTC.spot.test", "n_bars", CONFIRM_VISIBLE_DAILY_BARS) in result.attempts[0].metrics
    )


def test_interrupted_confirmation_finishes_without_preflight_or_runs(
    registry: Registry, run_repo: Path, ready: list[Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    (run_repo / "untracked").touch()
    monkeypatch.delitem(RUNNERS, "event")

    with pytest.raises(ConfirmError, match="typed"):
        confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "yes", now=now)
    assert confirmed_at(registry) is None

    result = confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "F0003", now=now)
    assert result.finished_only
    assert result.attempts == []
    assert result.not_run == ["v1", "v2"]
    assert confirmed_at(registry) == NOW
    assert holdout_events(registry) == [("F0003", [])]
    with registry._connection() as conn:
        assert conn.execute("SELECT count(*) FROM runs WHERE mode = 'confirm'").fetchone() == (0,)


def test_finishing_marks_runs_left_running_as_errors(
    registry: Registry, run_repo: Path, ready: list[Attempt]
) -> None:
    _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    with registry._connection() as conn:
        conn.execute(
            """
            INSERT INTO runs SELECT * REPLACE (
                'killed' AS attempt_id, 'confirm' AS mode, DATE '2022-01-01' AS start,
                DATE '2025-12-31' AS "end", 'running' AS status, 'owner' AS initiator,
                NULL AS finished_at, NULL AS error, NULL AS replay_of
            ) FROM runs WHERE attempt_id = ?
            """,
            [ready[0].attempt_id],
        )

    result = confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "F0003", now=now)
    assert [(a.attempt_id, a.status) for a in result.attempts] == [("killed", "error")]
    with registry._connection() as conn:
        assert conn.execute(
            "SELECT status, error, finished_at FROM runs WHERE attempt_id = 'killed'"
        ).fetchone() == ("error", "Interrupted: the process stopped before the run finished", NOW)


def test_settings_failure_does_not_open_the_holdout(
    registry: Registry, run_repo: Path, ready: list[Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_root: Path) -> None:
        raise RuntimeError("settings unreadable")

    monkeypatch.setattr(confirmation, "load_config", broken)
    with pytest.raises(RuntimeError, match="settings unreadable"):
        confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "F0003", now=now)
    assert holdout_events(registry) == []


def test_confirm_grant_cannot_open_access_after_completion(
    registry: Registry, run_repo: Path, ready: list[Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = run_repo / "data"
    grants = []

    def capture_grant(*args, **kwargs) -> ConfirmGrant:
        grant = _open_holdout(*args, **kwargs)
        grants.append(grant)
        return grant

    monkeypatch.setattr(confirmation, "_open_holdout", capture_grant)
    confirmation.confirm(registry, run_repo, data_root, "F0003", "F0003", now=now)
    (grant,) = grants
    with pytest.raises(HoldoutError):
        DataAccess("confirm", data_root, grant=grant)


def test_runner_can_read_holdout_during_confirmation(
    registry: Registry, run_repo: Path, ready: list[Attempt]
) -> None:
    def read(access: DataAccess, *args: object) -> RunOutput:
        start, end = access.holdout
        bars = access.outcome_bars("BTC.spot.test", "1d", start, end)
        return RunOutput([Metric("BTC.spot.test", "outcome_bars", float(bars.height))])

    result = confirmation.confirm(
        registry, run_repo, run_repo / "data", "F0003", "F0003", now=now, runner=read
    )
    assert [attempt.status for attempt in result.attempts] == ["ok", "ok"]
    assert [attempt.metrics for attempt in result.attempts] == [
        [Metric("BTC.spot.test", "outcome_bars", HOLDOUT_DAILY_BARS)],
        [Metric("BTC.spot.test", "outcome_bars", HOLDOUT_DAILY_BARS)],
    ]
