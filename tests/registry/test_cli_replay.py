from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from registry.conftest import DEV_START
from typer.testing import CliRunner

from tt import cli
from tt.registry import Registry
from tt.registry.runs import RUNNERS, Metric, Runner, RunOutput, execute


def test_cli_replay(
    registry: Registry, run_repo: Path, count_runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    timestamp = datetime(2026, 12, 9, 10, tzinfo=UTC)
    monkeypatch.chdir(run_repo)
    monkeypatch.setattr(cli, "now", lambda: timestamp)
    monkeypatch.setitem(RUNNERS, "event", count_runner)
    original = execute(
        registry,
        run_repo,
        run_repo / "data",
        "F0003",
        "v1",
        "dev",
        DEV_START,
        date(2021, 12, 31),
        initiator="codex",
        now=cli.now,
    )

    cli_runner = CliRunner()
    args = ["run", "replay", original.attempt_id]
    result = cli_runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    with registry._connection() as conn:
        (rows,) = conn.execute(
            "SELECT attempt_id, initiator, started_at FROM runs WHERE replay_of = ?",
            [original.attempt_id],
        ).fetchall()
    replay_id, initiator, started_at = rows
    assert (
        result.output.strip()
        == f"Replayed {original.attempt_id} as {replay_id}: identical (2 metrics, 0 trades)"
    )
    assert (initiator, started_at) == ("owner", timestamp)

    def changed(*args) -> RunOutput:
        return RunOutput(
            [Metric("BTC.spot.test", "n_bars", 1.0), Metric("BTC.spot.test", "draw", -1.0)]
        )

    monkeypatch.setitem(RUNNERS, "event", changed)
    result = cli_runner.invoke(cli.app, args)
    assert result.exit_code == 1
    headline, difference = result.output.splitlines()
    assert headline.endswith(": differs")
    assert "draw" in difference

    result = cli_runner.invoke(cli.app, ["run", "replay", "unknown"])
    assert result.exit_code == 1
    assert "unknown" in result.output
