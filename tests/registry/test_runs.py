import hashlib
import random
import re
import subprocess
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import pytest
from registry.conftest import DEV_START

from tt.registry import Registry, runs
from tt.registry.families import (
    FamilyError,
    FamilyLockError,
    load_family,
    lock_family,
    trial_sha256,
)
from tt.registry.runs import (
    Attempt,
    Metric,
    ReplayError,
    Runner,
    RunOutput,
    VerdictError,
    config_hash,
    execute,
    new_attempt_id,
    replay,
    run_key,
    write_verdict,
)
from tt.registry.verdicts import dev_pool, write_dev_verdicts
from tt.signals import SIGNALS

START = DEV_START
END = date(2021, 12, 31)
NOW = datetime(2026, 12, 9, 10, tzinfo=UTC)


def now() -> datetime:
    return NOW


@pytest.fixture
def evaluate(registry: Registry, run_repo: Path, count_runner: Runner) -> Callable[..., Attempt]:
    def run(variant: str = "v1", **overrides) -> Attempt:
        kwargs = {"initiator": "codex", "now": now, "runner": count_runner, **overrides}
        mode = kwargs.pop("mode", "dev")
        start = kwargs.pop("start", START)
        end = kwargs.pop("end", END)
        return execute(
            registry, run_repo, run_repo / "data", "F0003", variant, mode, start, end, **kwargs
        )

    return run


def boom(*args) -> RunOutput:
    raise RuntimeError("boom")


def test_execute_and_repeat(
    registry: Registry, family_file: Path, evaluate: Callable[..., Attempt]
) -> None:
    first = evaluate()
    assert first.status == "ok"
    assert first.error is None
    assert re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", first.attempt_id)
    second = evaluate()
    assert second.status == "ok"
    assert second.attempt_id != first.attempt_id
    assert second.run_key == first.run_key

    draw = random.Random(20261209).random()
    assert {metric.metric: metric.value for metric in first.metrics} == {
        "n_bars": 1.0,
        "draw": draw,
    }
    digest = hashlib.sha256(family_file.read_bytes()).hexdigest()
    with registry._connection() as conn:
        assert (
            conn.execute(
                "SELECT status, mode, git_dirty, snapshot_id, seed, family_sha256, run_key, "
                "initiator, started_at, finished_at FROM runs"
            ).fetchall()
            == [("ok", "dev", False, "S1", 20261209, digest, first.run_key, "codex", NOW, NOW)] * 2
        )
        assert conn.execute(
            "SELECT series, metric, value FROM metrics WHERE attempt_id = ? ORDER BY metric",
            [first.attempt_id],
        ).fetchall() == [("BTC.spot.test", "draw", draw), ("BTC.spot.test", "n_bars", 1.0)]
        assert conn.execute(
            "SELECT family_id, variant_id, first_attempt_id FROM trials"
        ).fetchall() == [("F0003", "v1", first.attempt_id)]


def test_trials_count_distinct_parameters(
    registry: Registry, run_repo: Path, family_file: Path, evaluate: Callable[..., Attempt]
) -> None:
    def trials() -> set[tuple[str, str]]:
        with registry._connection() as conn:
            return set(
                conn.execute(
                    "SELECT trial_sha256, first_attempt_id FROM trials "
                    "WHERE family_id = 'F0003' AND variant_id = 'v1'"
                ).fetchall()
            )

    first = evaluate()
    assert first.status == "ok"
    initial = hashlib.sha256(
        b'{"claim_type":"event","comparator":{"draws":2000,"kind":"matched_random_events",'
        b'"match_on":["trend_state","vol_tercile"]},"instrument":"BTC",'
        b'"outcome":{"direction":"up","invalidation":"reclaim_bar_low",'
        b'"kind":"target_before_invalidation","max_bars":26,"series":"BTC.spot.test",'
        b'"target":"range_high"},"params":{"min_range_weeks":8,"reclaim_closes":1},'
        b'"signal":"donalt.range_reclaim@1","start":null,"timeframe":"1w"}'
    ).hexdigest()
    assert trials() == {(initial, first.attempt_id)}
    with registry._connection() as conn:
        assert conn.execute("SELECT trial_sha256 FROM runs").fetchone() == (initial,)

    contents = family_file.read_text(encoding="utf-8").replace(
        "min_range_weeks: 8", "min_range_weeks: 10", 1
    )
    family_file.write_text(contents, encoding="utf-8")
    second = evaluate()
    assert second.status == "ok"
    family = load_family(family_file)
    changed = trial_sha256(family, family.variants[0])
    assert changed != initial
    assert trials() == {(initial, first.attempt_id), (changed, second.attempt_id)}

    family_file.write_text(
        re.sub(r"(?m)^question: .*$", 'question: "Edited question"', contents), encoding="utf-8"
    )
    assert evaluate().status == "ok"
    assert trials() == {(initial, first.attempt_id), (changed, second.attempt_id)}

    settings = run_repo / "config/settings.yaml"
    for old, new in (
        ("bitstamp: 25", "bitstamp: 30"),
        ("20261209", "1"),
        ("delay_minutes: 0", "delay_minutes: 5"),
    ):
        settings_text = settings.read_text()
        assert old in settings_text
        settings.write_text(settings_text.replace(old, new))
        attempt = evaluate()
        assert attempt.status == "ok"
        with registry._connection() as conn:
            assert conn.execute(
                "SELECT trial_sha256 FROM runs WHERE attempt_id = ?", [attempt.attempt_id]
            ).fetchone() == (changed,)
        assert trials() == {(initial, first.attempt_id), (changed, second.attempt_id)}


def test_execute_failures(
    registry: Registry,
    run_repo: Path,
    evaluate: Callable[..., Attempt],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(SIGNALS, "donalt.range_reclaim@1")

    def holdout(access, *args) -> RunOutput:
        access.outcome_bars(
            "BTC.spot.test",
            "1d",
            datetime.fromisoformat("2021-12-30T00:00Z"),
            datetime.fromisoformat("2022-01-02T00:00Z"),
        )
        return RunOutput([])

    def duplicate(*args) -> RunOutput:
        return RunOutput([Metric("BTC.spot.test", "n_bars", value) for value in (1.0, 2.0)])

    for runner, missing_live, message in (
        (boom, False, "RuntimeError: boom"),
        (holdout, False, "HoldoutError:"),
        (None, False, "SignalError: F0003: unknown signal"),
        (duplicate, False, "ValueError:"),
        (None, True, "FileNotFoundError:"),
    ):
        if missing_live:
            (run_repo / "data/curated/CURRENT").write_text("missing\n")
        result = evaluate("v2", runner=runner, snapshot_id="missing" if missing_live else None)
        assert result.status == "error"
        assert result.metrics == []
        assert result.error is not None and result.error.startswith(message)
        with registry._connection() as conn:
            assert conn.execute(
                "SELECT status, error, finished_at, snapshot_id, run_key "
                "FROM runs WHERE attempt_id = ?",
                [result.attempt_id],
            ).fetchone() == (
                "error",
                result.error,
                NOW,
                "" if missing_live else "S1",
                result.run_key,
            )
            assert bool(result.run_key) == (not missing_live)
            assert conn.execute("SELECT * FROM metrics").fetchall() == []
            assert conn.execute("SELECT * FROM trials WHERE variant_id = 'v2'").fetchall() == []


def test_interrupt_is_recorded(registry: Registry, evaluate: Callable[..., Attempt]) -> None:
    def interrupted(*args) -> RunOutput:
        with registry._connection() as conn:
            assert conn.execute("SELECT status, finished_at FROM runs").fetchall() == [
                ("running", None)
            ]
        raise KeyboardInterrupt("stop")

    with pytest.raises(KeyboardInterrupt, match="stop"):
        evaluate(runner=interrupted)

    with registry._connection() as conn:
        assert conn.execute("SELECT status, error, finished_at FROM runs").fetchall() == [
            ("error", "KeyboardInterrupt: stop", NOW)
        ]


def test_run_key_stays_empty_during_setup(
    registry: Registry, evaluate: Callable[..., Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    def check_pending(*args, **kwargs):
        with registry._connection() as conn:
            assert conn.execute("SELECT status, run_key FROM runs").fetchall() == [("running", "")]
        return config_hash(*args, **kwargs)

    monkeypatch.setattr(runs, "config_hash", check_pending)
    assert evaluate().status == "ok"


def test_verdicts_require_clean_matching_success(
    registry: Registry, run_repo: Path, evaluate: Callable[..., Attempt]
) -> None:
    clean = evaluate()
    subprocess.run(["git", "config", "status.showUntrackedFiles", "no"], cwd=run_repo, check=True)
    (run_repo / "untracked").touch()
    dirty = evaluate()
    error = evaluate(runner=boom)
    assert dirty.status == "ok"
    with registry._connection() as conn:
        assert conn.execute(
            "SELECT git_dirty FROM runs WHERE attempt_id = ?", [dirty.attempt_id]
        ).fetchone() == (True,)

    def record(
        family_id: str = "F0003",
        variant_id: str = "v1",
        stage: str = "dev",
        verdict: str = "supported",
        attempt_id: str = clean.attempt_id,
    ) -> None:
        with registry._connection() as conn:
            write_verdict(
                conn,
                family_id=family_id,
                variant_id=variant_id,
                stage=stage,
                verdict=verdict,
                attempt_id=attempt_id,
                decided_at=NOW,
            )

    record()
    for overrides in (
        {"attempt_id": dirty.attempt_id},
        {"attempt_id": error.attempt_id},
        {"attempt_id": "unknown"},
        {"stage": "confirm"},
        {"verdict": "maybe"},
        {"variant_id": "v2"},
        {"family_id": "F0004"},
    ):
        with pytest.raises(VerdictError):
            record(**overrides)

    with registry._connection() as conn:
        assert conn.execute("SELECT attempt_id FROM verdicts").fetchall() == [(clean.attempt_id,)]


def test_preconditions_write_no_attempt(
    registry: Registry, run_repo: Path, family_file: Path, evaluate: Callable[..., Attempt]
) -> None:
    with pytest.raises(FamilyError, match="v9"):
        evaluate("v9")
    for overrides in (
        {"mode": "confirm"},
        {"mode": "live"},
        {"initiator": "bob"},
        {"start": END, "end": START},
        {"start": datetime(2013, 1, 1)},
    ):
        with pytest.raises(ValueError):
            evaluate(**overrides)

    lock_family(registry, run_repo, "F0003", NOW)
    family_file.write_bytes(family_file.read_bytes() + b"\n# edited\n")
    with pytest.raises(FamilyLockError):
        evaluate()
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs").fetchall() == []


@pytest.mark.parametrize(
    "overrides", [{"end": date(2022, 1, 1)}, {"start": "2013-01-01"}, {"end": "2021-12-31"}]
)
def test_dev_date_preconditions(
    registry: Registry,
    run_repo: Path,
    evaluate: Callable[..., Attempt],
    overrides: dict[str, object],
) -> None:
    settings = run_repo / "config/settings.yaml"
    settings.write_bytes(settings.read_bytes().replace(b"start: 2022-01-01", b"start: 2023-01-01"))
    with pytest.raises(ValueError):
        evaluate(**overrides)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs").fetchall() == []
    assert evaluate(end=date(2021, 12, 31)).status == "ok"


@pytest.mark.parametrize("end", [date(2021, 12, 30), date(2022, 1, 1)])
def test_dev_rejects_incomplete_or_late_window(
    registry: Registry, evaluate: Callable[..., Attempt], end: date
) -> None:
    with pytest.raises(ValueError, match="Dev run end"):
        evaluate(start=date(2021, 12, 29), end=end)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs").fetchall() == []
        assert dev_pool(conn) == {}


def test_dev_rejects_start_that_differs_from_registration(
    registry: Registry, family_file: Path, evaluate: Callable[..., Attempt]
) -> None:
    family_file.write_text(family_file.read_text() + "\nstart: 2021-12-29\n")
    with pytest.raises(ValueError, match="start.*2021-12-29"):
        evaluate(start=date(2021, 12, 30))
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs").fetchall() == []
        assert dev_pool(conn) == {}
    assert evaluate(start=date(2021, 12, 29)).status == "ok"


def test_dev_records_default_start_mismatch_as_error(
    registry: Registry, run_repo: Path, evaluate: Callable[..., Attempt]
) -> None:
    result = evaluate(start=date(2021, 12, 31))
    assert result.status == "error"
    assert result.error is not None and "start" in result.error and "2021-12-30" in result.error
    with registry._connection() as conn:
        assert conn.execute("SELECT status, snapshot_id FROM runs").fetchall() == [("error", "S1")]
        assert conn.execute("SELECT * FROM trials").fetchall() == []
        assert dev_pool(conn) == {}
    assert write_dev_verdicts(registry, run_repo, "F0003", [result.attempt_id], now) == []


@pytest.mark.parametrize("override", [{"seed": 3}, {"snapshot_id": "S1"}])
def test_dev_disallows_seed_and_old_snapshot_overrides_without_replay(
    registry: Registry,
    evaluate: Callable[..., Attempt],
    publish_s2: Callable[[], None],
    override: dict[str, int | str],
) -> None:
    publish_s2()
    with pytest.raises(ValueError, match="seed|snapshot"):
        evaluate(start=date(2021, 12, 29), **override)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs").fetchall() == []
        assert dev_pool(conn) == {}
    assert evaluate(start=date(2021, 12, 29), snapshot_id="S2").status == "ok"


@pytest.mark.parametrize(
    "overrides",
    [
        {"replay_of": "missing"},
        {"variant": "v2"},
        {"seed": 3},
        {"snapshot_id": "S2"},
        {"start": date(2021, 12, 29)},
    ],
)
def test_execute_replay_refuses_mismatched_inputs(
    registry: Registry,
    evaluate: Callable[..., Attempt],
    overrides: dict[str, object],
) -> None:
    first = evaluate()
    assert first.status == "ok"
    with pytest.raises(ValueError, match="replay|Replay"):
        evaluate(**{"replay_of": first.attempt_id, **overrides})
    with registry._connection() as conn:
        assert conn.execute("SELECT attempt_id FROM runs").fetchall() == [(first.attempt_id,)]


def test_execute_cannot_replay_failed_run(
    registry: Registry, evaluate: Callable[..., Attempt]
) -> None:
    failed = evaluate(runner=boom)
    assert failed.status == "error"
    with pytest.raises(ReplayError, match="status ok"):
        evaluate(replay_of=failed.attempt_id)
    with registry._connection() as conn:
        assert conn.execute("SELECT attempt_id FROM runs").fetchall() == [(failed.attempt_id,)]


@pytest.mark.parametrize(
    "metrics",
    [
        [Metric("A", "secondary", float("nan"))],
        [Metric("A", "secondary", 0.1, float("inf"), 0.2)],
        [Metric("A", "effect", 0.1, 0.0, float("-inf"))],
        [Metric("A", "effect", 0.1), Metric("B", "effect", 0.1)],
        [Metric("A", "p_value", 0.1), Metric("B", "p_value", 0.1)],
        [Metric("A", "n_independent", 20), Metric("B", "n_independent", 20)],
        [Metric("A", "p_value", -0.01)],
        [Metric("A", "p_value", 1.01)],
        [Metric("A", "n_independent", -1)],
        [Metric("A", "n_independent", 20.5)],
        [Metric("A", "n_independent", 2**31)],
        [Metric("A", "effect", 0.15, 0.28, 0.02)],
        [Metric("A", "effect", 0.15, 0.02, None)],
        [Metric("A", "effect", 0.15, None, 0.28)],
    ],
)
def test_execute_rejects_unusable_metrics_before_recording_trial(
    registry: Registry, run_repo: Path, evaluate: Callable[..., Attempt], metrics: list[Metric]
) -> None:
    result = evaluate(runner=lambda *_: RunOutput(metrics))
    assert result.status == "error"
    assert result.error is not None and metrics[0].metric in result.error
    with registry._connection() as conn:
        assert conn.execute("SELECT status FROM runs").fetchall() == [("error",)]
        assert conn.execute("SELECT * FROM metrics").fetchall() == []
        assert conn.execute("SELECT * FROM trials").fetchall() == []
        assert dev_pool(conn) == {}
    assert write_dev_verdicts(registry, run_repo, "F0003", [result.attempt_id], now) == []


def test_run_key() -> None:
    assert (
        run_key(
            family_id="F0003",
            family_sha256="a" * 64,
            variant_id="v1",
            mode="dev",
            start=date(2013, 1, 1),
            end=END,
            git_commit="b" * 40,
            snapshot_id="S1",
            config_hash="c" * 64,
            seed=1,
        )
        == "23c0c0633ea823ee28164c46d58bd1ad7156c9faf345625b655c15de5e7d2fd2"
    )


def test_config_hash(run_repo: Path) -> None:
    settings = run_repo / "config/settings.yaml"
    instruments = run_repo / "config/instruments.yaml"
    original = config_hash(run_repo)
    assert (
        original
        == hashlib.sha256(
            b"settings.yaml\0"
            + settings.read_bytes()
            + b"instruments.yaml\0"
            + instruments.read_bytes()
        ).hexdigest()
    )
    settings.write_bytes(settings.read_bytes() + b"\n# edit\n")
    assert config_hash(run_repo) != original


def test_attempt_ids_sort_by_time() -> None:
    assert new_attempt_id(NOW) < new_attempt_id(NOW.replace(second=1))


def test_replay_pins_snapshot_and_seed(
    registry: Registry,
    run_repo: Path,
    evaluate: Callable[..., Attempt],
    count_runner: Runner,
    publish_s2: Callable[[], None],
) -> None:
    first = evaluate()

    def checked_runner(*args) -> RunOutput:
        assert args[0].mode == "dev"
        assert args[0].snapshot_id == "S1"
        assert args[-1] == 20261209
        return count_runner(*args)

    def publish_and_change_default_seed() -> None:
        publish_s2()
        path = run_repo / "config/settings.yaml"
        contents = path.read_text(encoding="utf-8")
        path.write_text(contents.replace("seed: 20261209", "seed: 123"), encoding="utf-8")

    for publish in (lambda: None, publish_and_change_default_seed):
        publish()
        result = replay(
            registry,
            run_repo,
            run_repo / "data",
            first.attempt_id,
            initiator="owner",
            now=now,
            runner=checked_runner,
        )
        assert result.original_id == first.attempt_id
        assert result.identical is True
        assert result.differences == []
        assert result.attempt.attempt_id != first.attempt_id
        with registry._connection() as conn:
            assert conn.execute(
                "SELECT replay_of, mode, snapshot_id, seed FROM runs WHERE attempt_id = ?",
                [result.attempt.attempt_id],
            ).fetchone() == (first.attempt_id, "dev", "S1", 20261209)
    assert {
        metric.metric: metric.value for metric in evaluate(start=date(2021, 12, 29)).metrics
    } == {
        "n_bars": 2.0,
        "draw": random.Random(123).random(),
    }


def test_replay_compares_metric_keys_values_and_intervals() -> None:
    original = [Metric("BTC.spot.test", "draw", 1.0, float("nan"))]
    compare = runs._compare_metrics
    assert compare(original, [Metric("BTC.spot.test", "draw", 2.0, float("nan"))]) == [
        "BTC.spot.test/draw value: 1.0 -> 2.0"
    ]
    assert compare(original, [Metric("BTC.spot.test", "draw", 1.0, float("nan"))]) == []
    assert compare(original, [Metric("BTC.spot.test", "draw", 1.0)]) == [
        "BTC.spot.test/draw ci_low: nan -> None"
    ]
    assert compare(original, []) == ["BTC.spot.test/draw: missing"]
    assert compare(original, [*original, Metric("X", "extra", 0.0)]) == ["X/extra: added"]


def test_replay_compares_stored_metrics(
    registry: Registry,
    run_repo: Path,
    evaluate: Callable[..., Attempt],
    count_runner: Runner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = evaluate()

    def replay_attempt(*args, **kwargs) -> Attempt:
        result = execute(*args, **kwargs)
        with registry._connection() as conn:
            conn.execute(
                "UPDATE metrics SET value = 10 WHERE attempt_id = ? AND metric = 'n_bars'",
                [result.attempt_id],
            )
        return result

    monkeypatch.setattr(runs, "execute", replay_attempt)
    result = replay(
        registry,
        run_repo,
        run_repo / "data",
        first.attempt_id,
        initiator="owner",
        now=now,
        runner=count_runner,
    )
    assert result.identical is False
    assert result.differences == ["BTC.spot.test/n_bars value: 1.0 -> 10.0"]


@pytest.mark.parametrize(
    "column, invalid", [("mode", "Confirm"), ("status", "OK"), ("initiator", "bob")]
)
def test_run_schema_rejects_invalid_values(
    registry: Registry, evaluate: Callable[..., Attempt], column: str, invalid: str
) -> None:
    first = evaluate()
    with registry._connection() as conn, pytest.raises(duckdb.ConstraintException):
        conn.execute(
            f"INSERT INTO runs SELECT * REPLACE ('invalid-attempt' AS attempt_id, ? AS {column}) "
            "FROM runs WHERE attempt_id = ?",
            [invalid, first.attempt_id],
        )


@pytest.mark.parametrize("stage, verdict", [("Confirm", "supported"), ("dev", "maybe")])
def test_verdict_schema_rejects_invalid_values(
    registry: Registry, stage: str, verdict: str
) -> None:
    with registry._connection() as conn, pytest.raises(duckdb.ConstraintException):
        conn.execute(
            "INSERT INTO verdicts (family_id, variant_id, stage, verdict, attempt_id, decided_at) "
            "VALUES ('F0003', 'v1', ?, ?, 'attempt', ?)",
            [stage, verdict, NOW],
        )


def test_replay_refusals(
    registry: Registry, run_repo: Path, family_file: Path, evaluate: Callable[..., Attempt]
) -> None:
    successful = evaluate()
    failed = evaluate(runner=boom)

    def rerun(attempt_id: str):
        return replay(registry, run_repo, run_repo / "data", attempt_id, initiator="owner", now=now)

    with pytest.raises(ReplayError, match="ok"):
        rerun(failed.attempt_id)
    with pytest.raises(LookupError):
        rerun("unknown")
    family_file.write_bytes(family_file.read_bytes() + b"\n# edited\n")
    with pytest.raises(ReplayError, match="family"):
        rerun(successful.attempt_id)

    with registry._connection() as conn:
        conn.execute(
            "UPDATE runs SET mode = 'confirm' WHERE attempt_id = ?", [successful.attempt_id]
        )
    with pytest.raises(ReplayError, match="confirm runs are not replayed; their metrics are final"):
        rerun(successful.attempt_id)
    with registry._connection() as conn:
        assert conn.execute("SELECT count(*) FROM runs").fetchone() == (2,)
