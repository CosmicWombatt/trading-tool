from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from registry.conftest import commit_config

from tt.access import DataAccess, HoldoutError
from tt.registry import Registry
from tt.registry import confirm as confirmation
from tt.registry.confirm import ConfirmError, ConfirmGrant, open_holdout
from tt.registry.families import lock_family
from tt.registry.runs import RUNNERS, Attempt, Metric, Runner, VerdictError, write_verdict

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


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("unlocked", "not locked"),
        ("missing attempt", "v2"),
        ("failed attempt", "v2"),
        ("dirty attempt", "v2"),
        ("old file attempt", "v2"),
        ("dirty tree", "dirty"),
        ("no engine", "No engine"),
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

        def fail(*args: object) -> list[Metric]:
            raise RuntimeError("dev error")

        assert dev_attempt("v2", runner=fail).status == "error"
    elif problem not in ("missing attempt", "old file attempt"):
        assert dev_attempt("v2").status == "ok"

    if problem == "dirty tree":
        untracked.touch()
    if problem == "no engine":
        for claim_type in list(RUNNERS):
            monkeypatch.delitem(RUNNERS, claim_type)
    if problem == "edited after lock":
        family_file.write_bytes(family_file.read_bytes() + b"\n# edit after lock\n")

    with pytest.raises(ConfirmError, match=message):
        confirmation.preflight(registry, run_repo, "F0003")
    with pytest.raises(ConfirmError, match=message):
        open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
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
        ).fetchall() == [(attempt_id, "BTC.spot.test", 5.0) for attempt_id in sorted(ids)]

    def verdict(attempt_id: str) -> None:
        write_verdict(
            registry,
            family_id="F0003",
            variant_id="v1",
            stage="confirm",
            verdict="supported",
            attempt_id=attempt_id,
        )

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

    def fail_second(*args) -> list[Metric]:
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


def test_interrupted_confirmation_finishes_without_preflight_or_runs(
    registry: Registry, run_repo: Path, ready: list[Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)
    (run_repo / "untracked").touch()
    monkeypatch.delitem(RUNNERS, "event")

    with pytest.raises(ConfirmError, match="typed"):
        confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "yes", now=now)
    assert confirmed_at(registry) is None

    result = confirmation.confirm(registry, run_repo, run_repo / "data", "F0003", "F0003", now=now)
    assert result.finished_only
    assert result.attempts == []
    assert confirmed_at(registry) == NOW
    assert holdout_events(registry) == [("F0003", [])]
    with registry._connection() as conn:
        assert conn.execute("SELECT count(*) FROM runs WHERE mode = 'confirm'").fetchone() == (0,)


def test_confirm_grant_cannot_open_access_after_completion(
    registry: Registry, run_repo: Path, ready: list[Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = run_repo / "data"
    grants = []

    def capture_grant(*args, **kwargs) -> ConfirmGrant:
        grant = open_holdout(*args, **kwargs)
        grants.append(grant)
        return grant

    monkeypatch.setattr(confirmation, "open_holdout", capture_grant)
    confirmation.confirm(registry, run_repo, data_root, "F0003", "F0003", now=now)
    (grant,) = grants
    with pytest.raises(HoldoutError):
        DataAccess("confirm", data_root, grant=grant)


def test_runner_can_read_holdout_during_confirmation(
    registry: Registry, run_repo: Path, ready: list[Attempt]
) -> None:
    def read(access: DataAccess, *args: object) -> list[Metric]:
        start, end = access.holdout
        bars = access.outcome_bars("BTC.spot.test", "1d", start, end)
        return [Metric("BTC.spot.test", "outcome_bars", float(bars.height))]

    result = confirmation.confirm(
        registry, run_repo, run_repo / "data", "F0003", "F0003", now=now, runner=read
    )
    assert [attempt.status for attempt in result.attempts] == ["ok", "ok"]
    assert [attempt.metrics for attempt in result.attempts] == [
        [Metric("BTC.spot.test", "outcome_bars", 4.0)],
        [Metric("BTC.spot.test", "outcome_bars", 4.0)],
    ]
