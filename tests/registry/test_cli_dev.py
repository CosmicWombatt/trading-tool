from collections.abc import Callable, Mapping
from pathlib import Path

import polars as pl
import pytest
from test_end_to_end import FixtureSignal, commit, invoke
from test_end_to_end import evaluation_repo as evaluation_repo

from tt import cli
from tt.detect import DETECTORS
from tt.registry import Registry
from tt.registry.runs import RUNNERS, Attempt, RunOutput
from tt.signals import SIGNALS, Signal, SignalError


@pytest.mark.parametrize("missing", ["signal", "detector", "variant", "scenario_record"])
def test_unrunnable_family_stops_before_runs_and_holdout(evaluation_repo, monkeypatch, missing):
    claim = "scenario_record" if missing == "scenario_record" else "timing_window"
    _, registry = evaluation_repo((claim,))
    if missing == "signal":
        monkeypatch.delitem(SIGNALS, "test.timing_window@1")
    elif missing == "detector":
        monkeypatch.delitem(DETECTORS, "test.turns@1")
    elif missing == "variant":
        original = SIGNALS["test.timing_window@1"]

        def reject_second(params: Mapping[object, object], series: str, timeframe: str) -> Signal:
            if params["step"] == 29:
                raise SignalError("unknown signal for second variant")
            return original(params, series, timeframe)

        monkeypatch.setitem(SIGNALS, "test.timing_window@1", reject_second)
    expected = {
        "signal": "unknown signal",
        "detector": "unknown detector",
        "variant": "second variant",
        "scenario_record": "forward evidence",
    }[missing]
    dev = invoke("dev", "run", "F0001")
    assert dev.exit_code == 1
    assert expected in dev.output
    locked = invoke("families", "lock", "F0001")
    assert locked.exit_code == 0, locked.output
    confirm = invoke("confirm", "F0001", typed="F0001\n")
    assert confirm.exit_code == 1
    assert expected in confirm.output
    assert "Type F0001 to confirm" not in confirm.output
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM runs").fetchall() == []
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []


def test_dev_failure_does_not_stop_other_variants(evaluation_repo, monkeypatch) -> None:
    _, registry = evaluation_repo(("timing_window",))
    original = FixtureSignal.compute

    def fail_first(self: FixtureSignal, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        if self.spec.params["step"] == 20:
            raise RuntimeError("first variant failed")
        return original(self, data)

    monkeypatch.setattr(FixtureSignal, "compute", fail_first)
    result = invoke("dev", "run", "F0001", "--initiator", "ai")
    assert result.exit_code == 1
    assert "v1 error" in result.output and "RuntimeError: first variant failed" in result.output
    assert "v2 ok" in result.output and "corrected for 1 test" in result.output
    with registry._connection() as conn:
        rows = conn.execute(
            "SELECT variant_id, status, error, initiator FROM runs ORDER BY variant_id"
        )
        assert rows.fetchall() == [
            ("v1", "error", "RuntimeError: first variant failed", "ai"),
            ("v2", "ok", None, "ai"),
        ]
        assert conn.execute("SELECT variant_id FROM trials").fetchall() == [("v2",)]
        assert conn.execute("SELECT variant_id, stage FROM verdicts").fetchall() == [("v2", "dev")]


def test_dirty_dev_runs_can_earn_verdicts_after_a_commit(evaluation_repo) -> None:
    root, registry = evaluation_repo(("timing_window",))
    settings = root / "config/settings.yaml"
    settings.write_text(settings.read_text() + "\n# working change\n")
    result = invoke("dev", "run", "F0001")
    assert result.exit_code == 1
    assert "dirty" in result.output and "No verdicts were written" in result.output
    with registry._connection() as conn:
        assert conn.execute("SELECT status, git_dirty FROM runs").fetchall() == [("ok", True)] * 2
        assert conn.execute("SELECT * FROM verdicts").fetchall() == []
    commit(root)
    result = invoke("dev", "run", "F0001", "--initiator", "codex")
    assert result.exit_code == 0, (result.output, result.exception)
    with registry._connection() as conn:
        assert conn.execute("SELECT count(*) FROM runs").fetchone() == (4,)
        assert conn.execute("SELECT count(*) FROM trials").fetchone() == (2,)
        assert conn.execute("SELECT count(*) FROM verdicts").fetchone() == (2,)


def test_dev_verdict_failure_keeps_completed_runs(evaluation_repo, monkeypatch) -> None:
    _, registry = evaluation_repo(("timing_window",))

    def fail(*args, **kwargs):
        raise RuntimeError("verdict writer failed")

    monkeypatch.setattr(cli, "write_dev_verdicts", fail)
    result = invoke("dev", "run", "F0001")
    assert result.exit_code == 1
    assert "verdict writer failed" in result.output and "No verdicts were written" in result.output
    with registry._connection() as conn:
        assert conn.execute("SELECT status FROM runs").fetchall() == [("ok",)] * 2
        assert conn.execute("SELECT count(*) FROM trials").fetchone() == (2,)
        assert conn.execute("SELECT * FROM verdicts").fetchall() == []


def test_dev_explains_missing_deflated_sharpe(evaluation_repo, monkeypatch) -> None:
    evaluation_repo(("strategy",))
    original = FixtureSignal.compute

    def stay_flat(self: FixtureSignal, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        decisions = original(self, data)
        if self.spec.params["step"] == 20:
            return decisions.with_columns(value=pl.lit(0.0))
        return decisions

    monkeypatch.setattr(FixtureSignal, "compute", stay_flat)
    result = invoke("dev", "run", "F0001")
    assert result.exit_code == 0, (result.output, result.exception)
    first, second = result.output.split("v2 ok", 1)
    assert "the daily Sharpe is undefined" in first
    assert "at least two trials with defined daily Sharpe ratios" in second


@pytest.mark.parametrize("dirty_at_start", [True, False])
def test_dev_reports_why_a_successful_variant_has_no_verdict(
    run_repo: Path,
    registry: Registry,
    dev_attempt: Callable[..., Attempt],
    monkeypatch: pytest.MonkeyPatch,
    dirty_at_start: bool,
) -> None:
    monkeypatch.chdir(run_repo)
    dirty_file = run_repo / "dirty"
    if dirty_at_start:
        dirty_file.touch()

    original = cli.execute

    def execute_with_edit(*args, **kwargs) -> Attempt:
        if args[4] == "v2" and not dirty_at_start:
            dirty_file.touch()
        try:
            return original(*args, **kwargs)
        finally:
            dirty_file.unlink(missing_ok=True)

    monkeypatch.setattr(cli, "execute", execute_with_edit)
    # The dev_attempt fixture registers the stub signal and runner.
    result = invoke("dev", "run", "F0003")
    assert result.exit_code == 1, result.output
    assert not dirty_file.exists()
    first, second = result.output.split("v2 ok", 1)
    with registry._connection() as conn:
        stored = conn.execute("SELECT variant_id FROM verdicts ORDER BY variant_id").fetchall()
    if dirty_at_start:
        assert stored == []
        assert "working tree was dirty at the start" in second
        assert "recorded from a dirty working tree" in first
    else:
        assert stored == [("v1",)]
        assert "recorded from a dirty working tree" in second


def test_dev_stores_redacted_runner_error(
    run_repo: Path,
    registry: Registry,
    dev_attempt: Callable[..., Attempt],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(run_repo)
    token = "example-credential-123"

    def fail(*args) -> RunOutput:
        raise RuntimeError(f"Could not fetch https://example.invalid/test?api_key={token}&page=1")

    monkeypatch.setitem(RUNNERS, "event", fail)
    result = invoke("dev", "run", "F0003")
    assert result.exit_code == 1, result.output
    message = "RuntimeError: Could not fetch https://example.invalid/test?api_key=***&page=1"
    assert message in result.output
    assert token not in result.output
    with registry._connection() as conn:
        assert conn.execute("SELECT error FROM runs").fetchall() == [(message,)] * 2
