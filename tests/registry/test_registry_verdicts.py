from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from registry.conftest import NOW, commit_config, register_stub_signal

from tt.registry import Registry
from tt.registry.confirm import ConfirmError, _open_holdout, confirm, preflight
from tt.registry.families import FamilyError, check_family, family_sha256, lock_family
from tt.registry.reads import RegistryReader
from tt.registry.runs import (
    RUNNERS,
    Attempt,
    Metric,
    Runner,
    RunOutput,
    VerdictError,
    execute,
    replay,
)
from tt.registry.verdicts import (
    confirm_pool,
    dev_pool,
    write_confirm_verdicts,
    write_dev_verdicts,
)

F1 = "F0003"
F2 = "F0004"


def runner(p: float) -> Runner:
    return lambda *_: RunOutput(
        [
            Metric("BTC.spot.test", "effect", 0.15, 0.02, 0.28),
            Metric("BTC.spot.test", "p_value", p),
            Metric("BTC.spot.test", "n_independent", 20),
        ]
    )


def fail(*_: object) -> RunOutput:
    raise RuntimeError("failed trial")


def inverted(*_: object) -> RunOutput:
    return RunOutput([Metric("BTC.spot.test", "effect", 0.15, 0.28, 0.02)])


def now() -> datetime:
    return NOW


def add_single_variant_family(family_file: Path) -> Path:
    data = yaml.safe_load(family_file.read_text())
    data["id"] = F2
    data["variants"] = data["variants"][:1]
    path = family_file.with_name(f"{F2}-single.yaml")
    path.write_text(yaml.safe_dump(data))
    return path


def test_strategy_deflated_sharpe_uses_eligible_trials_in_each_mode(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    dev_attempt: Callable[..., Attempt],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_single_variant_family(family_file)
    data = yaml.safe_load(family_file.read_text())
    data.update(
        claim_type="strategy",
        signal="test.strategy@1",
        timeframe="1d",
        outcome={"kind": "sharpe_difference", "series": "BTC.spot.test"},
        comparator={"kind": "buy_and_hold", "draws": 1000},
    )
    data["variants"].append({"id": "v3", "params": {}})
    family_file.write_text(yaml.safe_dump(data))
    commit_config(run_repo)
    lock_family(registry, run_repo, F1, NOW)
    register_stub_signal(monkeypatch, "test.strategy@1", "score")

    def with_sharpe(sharpe: float) -> Runner:
        def output(*args) -> RunOutput:
            metrics = runner(0.01)(*args).metrics
            for name, value in (
                ("sharpe_daily", sharpe),
                ("return_skewness", 0),
                ("return_kurtosis", 3),
                ("return_days", 100),
            ):
                metrics.append(Metric("BTC.spot.test", name, value))
            return RunOutput(metrics)

        return output

    monkeypatch.setitem(RUNNERS, "strategy", runner(0.01))
    baseline = dev_attempt("v1", runner=runner(0.01))
    before = write_dev_verdicts(registry, run_repo, F1, [baseline.attempt_id], now)[0]
    assert before.deflated_sharpe is None

    v1 = dev_attempt("v1", runner=with_sharpe(0.1))
    v2 = dev_attempt("v2", runner=with_sharpe(0.3))
    with registry._connection() as conn:
        conn.execute(
            "UPDATE runs SET started_at = ? WHERE attempt_id = ?",
            [NOW + timedelta(seconds=1), v1.attempt_id],
        )
    event = dev_attempt("v1", family_id=F2, runner=with_sharpe(0.9))
    assert (
        write_dev_verdicts(registry, run_repo, F2, [event.attempt_id], now)[0].deflated_sharpe
        is None
    )
    ids = [v1.attempt_id, v2.attempt_id]
    latest = write_dev_verdicts(registry, run_repo, F1, ids[:1], now)[0]
    # Sample variance 0.02, two trials, benchmark 0.0735045056997513.
    assert latest.deflated_sharpe == pytest.approx(0.6037132390860354)
    assert (
        replace(latest, deflated_sharpe=None, attempt_id=baseline.attempt_id, n_tests=1) == before
    )

    missing = dev_attempt("v3", runner=runner(0.01))
    dev = write_dev_verdicts(registry, run_repo, F1, [*ids, missing.attempt_id], now)
    # The third trial counts towards N despite having no Sharpe.
    assert [row.deflated_sharpe for row in dev[:2]] == pytest.approx(
        [0.4189797416616674, 0.9596036428297556]
    )
    assert dev[2].deflated_sharpe is None

    def set_dirty(dirty: bool) -> None:
        with registry._connection() as conn:
            conn.execute(
                "UPDATE runs SET git_dirty = ? WHERE attempt_id = ?", [dirty, missing.attempt_id]
            )

    # So does a trial that only ever ran from a dirty tree.
    set_dirty(True)
    dirty = write_dev_verdicts(registry, run_repo, F1, ids, now)
    assert [row.deflated_sharpe for row in dirty] == [row.deflated_sharpe for row in dev[:2]]
    set_dirty(False)

    # Another family's confirmed Sharpe must not enter this family's count or spread.
    lock_family(registry, run_repo, F2, NOW)
    confirm(registry, run_repo, run_repo / "data", F2, F2, now=now, runner=with_sharpe(0.9))

    def confirm_runner(*args) -> RunOutput:
        if args[2].id == "v3":
            return fail(*args)
        return with_sharpe({"v1": 0.04, "v2": 0.44}[args[2].id])(*args)

    confirmed = confirm(
        registry, run_repo, run_repo / "data", F1, F1, now=now, runner=confirm_runner
    )
    assert [attempt.status for attempt in confirmed.attempts] == ["ok", "ok", "error"]
    rows = confirmed.verdicts
    # Sample variance 0.08 and all three locked variants give benchmark 0.24120953690181332.
    assert [row.deflated_sharpe for row in rows] == pytest.approx(
        [0.02268492007959878, 0.9705300278174241]
    )
    stored = RegistryReader(registry, "live").verdicts(F1)
    assert sorted(stored.filter(stage="confirm")["deflated_sharpe"].to_list()) == pytest.approx(
        [0.02268492007959878, 0.9705300278174241]
    )
    assert write_dev_verdicts(registry, run_repo, F1, [*ids, missing.attempt_id], now) == dev

    newest = dev_attempt("v2", runner=runner(0.01))
    with registry._connection() as conn:
        conn.execute(
            "UPDATE runs SET started_at = ? WHERE attempt_id = ?",
            [NOW + timedelta(seconds=2), newest.attempt_id],
        )
    rows = write_dev_verdicts(registry, run_repo, F1, [v1.attempt_id], now)
    assert rows[0].deflated_sharpe is None


def test_extreme_sharpes_do_not_block_verdicts(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    dev_attempt: Callable[..., Attempt],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = yaml.safe_load(family_file.read_text())
    data.update(
        claim_type="strategy",
        outcome={"kind": "sharpe_difference", "series": "BTC.spot.test"},
        comparator={"kind": "buy_and_hold", "draws": 1000},
    )
    family_file.write_text(yaml.safe_dump(data))
    commit_config(run_repo)

    def extreme(sharpe: float) -> Runner:
        return lambda *args: RunOutput(
            [*runner(0.01)(*args).metrics, Metric("BTC.spot.test", "sharpe_daily", sharpe)]
        )

    ids = [
        dev_attempt(variant, runner=extreme(sharpe)).attempt_id
        for variant, sharpe in (("v1", 1e200), ("v2", -1e200))
    ]
    rows = write_dev_verdicts(registry, run_repo, F1, ids, now)
    assert [row.deflated_sharpe for row in rows] == [None, None]


def test_dev_correction_pool(
    registry: Registry, run_repo: Path, family_file: Path, dev_attempt: Callable[..., Attempt]
) -> None:
    second_family = add_single_variant_family(family_file)
    commit_config(run_repo)
    first = dev_attempt("v1", runner=runner(0.01))
    second = dev_attempt("v2", runner=runner(0.04))
    third = dev_attempt("v1", family_id=F2, runner=runner(0.03))
    assert [a.status for a in (first, second, third)] == ["ok"] * 3

    with registry._connection() as conn:
        before = dev_pool(conn)
    assert sorted(before.values()) == [0.01, 0.03, 0.04]
    rows = write_dev_verdicts(registry, run_repo, F1, [first.attempt_id, second.attempt_id], now)
    assert [row.variant_id for row in rows] == ["v1", "v2"]
    assert [row.q_value for row in rows] == pytest.approx([0.03, 0.04])
    assert [(row.p_value, row.n_tests, row.verdict) for row in rows] == [
        (0.01, 3, "supported"),
        (0.04, 3, "supported"),
    ]

    rerun = dev_attempt("v1", runner=runner(0.20))
    assert rerun.status == "ok"
    with registry._connection() as conn:
        # All of these attempts start at NOW. Exercise the attempt-id tie-break explicitly.
        ranked = conn.execute(
            "SELECT attempt_id FROM runs WHERE attempt_id IN (?, ?) ORDER BY attempt_id DESC",
            [first.attempt_id, rerun.attempt_id],
        ).fetchone()
        assert ranked is not None
        assert sorted(dev_pool(conn).values()) == sorted(
            [
                0.20 if ranked[0] == rerun.attempt_id else 0.01,
                0.03,
                0.04,
            ]
        )
        conn.execute(
            "UPDATE runs SET started_at = ? WHERE attempt_id = ?",
            [
                NOW + timedelta(seconds=1),
                rerun.attempt_id,
            ],
        )
        current = dev_pool(conn)
    assert sorted(current.values()) == [0.03, 0.04, 0.20]

    replayed = replay(
        registry,
        run_repo,
        run_repo / "data",
        rerun.attempt_id,
        initiator="owner",
        now=lambda: NOW + timedelta(seconds=2),
        runner=runner(0.001),
    )
    assert replayed.attempt.status == "ok"
    dirty_file = run_repo / "dirty"
    dirty_file.touch()
    dirty = dev_attempt("v1", runner=runner(0.002))
    dirty_file.unlink()
    failed = dev_attempt("v1", runner=fail)
    assert (dirty.status, failed.status) == ("ok", "error")
    with registry._connection() as conn:
        conn.execute(
            "UPDATE runs SET started_at = ? WHERE attempt_id IN (?, ?)",
            [NOW + timedelta(seconds=3), dirty.attempt_id, failed.attempt_id],
        )
        assert dev_pool(conn) == current

    # Change F1's second variant and keep the old trial in the pool.
    family_file.write_text(
        family_file.read_text().replace("min_range_weeks: 12", "min_range_weeks: 13")
    )
    commit_config(run_repo)
    tuned = dev_attempt("v2", runner=runner(0.02))
    assert tuned.status == "ok"
    rows = write_dev_verdicts(registry, run_repo, F1, [tuned.attempt_id], now)
    assert [(row.variant_id, row.n_tests) for row in rows] == [("v2", 4)]
    with registry._connection() as conn:
        assert sorted(dev_pool(conn).values()) == [0.02, 0.03, 0.04, 0.20]

    second_family.write_text(second_family.read_text() + "\nstart: 2021-01-01\n")
    assert dev_attempt("v1", family_id=F2, runner=runner(0.001)).status == "ok"
    commit_config(run_repo)
    missing_p = dev_attempt("v1", family_id=F1, runner=lambda *_: RunOutput([]))
    assert missing_p.status == "ok"
    with registry._connection() as conn:
        conn.execute(
            "UPDATE runs SET started_at = ? WHERE attempt_id = ?",
            [
                NOW + timedelta(seconds=3),
                missing_p.attempt_id,
            ],
        )
        assert sorted(dev_pool(conn).values()) == [0.02, 0.03, 0.04, 1.0, 1.0]
    rows = write_dev_verdicts(registry, run_repo, F1, [missing_p.attempt_id], now)
    assert [(row.p_value, row.q_value, row.verdict) for row in rows] == [
        (1.0, 1.0, "insufficient_evidence")
    ]


@pytest.mark.parametrize(
    "problem", ["edited", "other family", "stale", "dirty", "failed", "replay"]
)
def test_dev_verdict_attempt_eligibility(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    dev_attempt: Callable[..., Attempt],
    problem: str,
) -> None:
    if problem == "other family":
        add_single_variant_family(family_file)
        commit_config(run_repo)
    if problem == "dirty":
        (run_repo / "dirty").touch()
    family_id = F2 if problem == "other family" else F1
    attempt = dev_attempt(
        "v1", family_id=family_id, runner=fail if problem == "failed" else runner(0.01)
    )
    if problem == "edited":
        family_file.write_text(family_file.read_text() + "\n# edited after running\n")
    elif problem in ("stale", "replay"):
        later = replay(
            registry,
            run_repo,
            run_repo / "data",
            attempt.attempt_id,
            initiator="owner",
            now=lambda: NOW + timedelta(seconds=1),
            runner=runner(0.01),
        ).attempt
        assert later.status == "ok"
        if problem == "stale":
            with registry._connection() as conn:
                conn.execute(
                    "UPDATE runs SET replay_of = NULL WHERE attempt_id = ?", [later.attempt_id]
                )
        else:
            attempt = later

    message = {"edited": "current family file", "other family": F2, "stale": "latest"}.get(problem)
    if message is not None:
        with pytest.raises(VerdictError, match=message):
            write_dev_verdicts(registry, run_repo, F1, [attempt.attempt_id], now)
    else:
        assert write_dev_verdicts(registry, run_repo, F1, [attempt.attempt_id], now) == []
    assert RegistryReader(registry, "dev").verdicts().is_empty()


@pytest.mark.parametrize("broken", [fail, inverted])
def test_confirm_correction_pool_and_verdicts(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    dev_attempt: Callable[..., Attempt],
    broken: Runner,
) -> None:
    add_single_variant_family(family_file)
    commit_config(run_repo)
    for family_id, variants in ((F1, ("v1", "v2")), (F2, ("v1",))):
        lock_family(registry, run_repo, family_id, NOW)
        for variant in variants:
            assert dev_attempt(variant, family_id=family_id, runner=runner(0.50)).status == "ok"

    with registry._connection() as conn:
        dev_before = dev_pool(conn)
        assert not confirm_pool(conn)

    def first_family(*args) -> RunOutput:
        return broken(*args) if args[2].id == "v2" else runner(0.01)(*args)

    # Open F2 and keep it pending so its trial participates when F1 is confirmed.
    grant = _open_holdout(registry, run_repo, F2, F2, initiator="owner", now=now)
    b = execute(
        registry,
        run_repo,
        run_repo / "data",
        F2,
        "v1",
        "confirm",
        date(2022, 1, 1),
        date(2025, 12, 31),
        initiator="owner",
        now=now,
        runner=runner(0.04),
        grant=grant,
    )
    a = confirm(registry, run_repo, run_repo / "data", F1, F1, now=now, runner=first_family)
    assert [attempt.status for attempt in a.attempts] == ["ok", "error"]
    assert b.status == "ok"
    expected = {(F1, "v1"): 0.01, (F1, "v2"): 1.0, (F2, "v1"): 0.04}
    with registry._connection() as conn:
        assert dev_pool(conn) == dev_before
        assert confirm_pool(conn) == expected
    assert dev_attempt("v1", family_id=F2, runner=runner(0.0001)).status == "ok"
    # A moved or edited working copy has no bearing on the locked confirm population.
    family_file.unlink()

    with registry._connection() as conn:
        assert confirm_pool(conn) == expected
    rows = a.verdicts
    assert len(rows) == 1
    row = rows[0]
    assert (row.variant_id, row.stage, row.p_value, row.n_tests) == ("v1", "confirm", 0.01, 3)
    assert row.q_value == pytest.approx(0.03)
    assert row.attempt_id == a.attempts[0].attempt_id
    assert row.decided_at == NOW
    assert row.deflated_sharpe is None

    with registry._connection() as conn:
        conn.begin()
        with pytest.raises(VerdictError, match="already written"):
            write_confirm_verdicts(conn, F1, now)
        conn.rollback()
    assert RegistryReader(registry, "live").verdicts().to_dicts() == [vars(row)]
    assert RegistryReader(registry, "dev").verdicts().is_empty()


def test_confirm_verdicts_freeze_an_empty_batch(
    registry: Registry, run_repo: Path, ready: list[Attempt]
) -> None:
    _open_holdout(registry, run_repo, F1, F1, initiator="owner", now=now)
    with registry._connection() as conn:
        assert confirm_pool(conn) == {(F1, "v1"): 1.0, (F1, "v2"): 1.0}
        conn.begin()
        assert write_confirm_verdicts(conn, F1, now) == []
        conn.rollback()
        conn.begin()
        assert write_confirm_verdicts(conn, F1, now) == []
        conn.execute("UPDATE families SET confirmed_at = ? WHERE family_id = ?", [NOW, F1])
        conn.commit()
        conn.begin()
        with pytest.raises(VerdictError, match="already written"):
            write_confirm_verdicts(conn, F1, now)
        conn.rollback()


def test_family_q_value_cap(
    registry: Registry,
    run_repo: Path,
    family_file: Path,
    dev_attempt: Callable[..., Attempt],
    count_runner: Runner,
) -> None:
    original = family_file.read_text()
    family_file.write_text(original.replace("q_value_max: 0.10", "q_value_max: 0.11"))
    for call in (
        lambda: lock_family(registry, run_repo, F1, NOW),
        lambda: check_family(registry, run_repo, F1),
        lambda: dev_attempt("v1"),
    ):
        with pytest.raises(FamilyError, match=r"0\.11.*0\.1(?:0)?"):
            call()
    with pytest.raises(ConfirmError, match=r"0\.11.*0\.1(?:0)?"):
        preflight(registry, run_repo, F1)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs").fetchall() == []
        assert conn.execute("SELECT * FROM families").fetchall() == []

    family_file.write_text(original)
    lock_family(registry, run_repo, F1, NOW)
    first = dev_attempt("v1")
    assert first.status == "ok"
    assert dev_attempt("v2").status == "ok"

    def rerun():
        return replay(
            registry,
            run_repo,
            run_repo / "data",
            first.attempt_id,
            initiator="owner",
            now=now,
            runner=count_runner,
        )

    assert rerun().identical
    assert preflight(registry, run_repo, F1).id == F1
    settings = run_repo / "config/settings.yaml"
    settings.write_text(settings.read_text().replace("q_value_max: 0.10", "q_value_max: 0.09"))
    with pytest.raises(FamilyError, match=r"0\.1(?:0)?.*0\.09"):
        rerun()
    with pytest.raises(ConfirmError, match=r"0\.1(?:0)?.*0\.09"):
        preflight(registry, run_repo, F1)
    with pytest.raises(FamilyError, match=r"0\.1(?:0)?.*0\.09"):
        lock_family(registry, run_repo, F1, NOW)

    # Simulate a matching saved attempt and lock from before the cap was enforced.
    settings.write_text(settings.read_text().replace("q_value_max: 0.09", "q_value_max: 0.10"))
    over_cap = original.replace("q_value_max: 0.10", "q_value_max: 0.11")
    family_file.write_text(over_cap)
    digest = family_sha256(family_file)
    with registry._connection() as conn:
        conn.execute("UPDATE runs SET family_sha256 = ? WHERE family_id = ?", [digest, F1])
        conn.execute(
            "UPDATE families SET sha256 = ?, yaml = ? WHERE family_id = ?",
            [
                digest,
                over_cap,
                F1,
            ],
        )
    with pytest.raises(FamilyError, match=r"0\.11.*0\.1(?:0)?"):
        rerun()
    with pytest.raises(ConfirmError, match=r"0\.11.*0\.1(?:0)?"):
        confirm(registry, run_repo, run_repo / "data", F1, F1, now=now)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []
