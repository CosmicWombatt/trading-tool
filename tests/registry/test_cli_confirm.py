from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tt import cli
from tt.registry import Registry
from tt.registry.confirm import open_holdout
from tt.registry.runs import RUNNERS, Attempt, Metric, Runner

ARGS = ["confirm", "F0003"]
NOW = datetime(2026, 12, 10, tzinfo=UTC)


@pytest.fixture(autouse=True)
def cli_repo(run_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(run_repo)
    monkeypatch.setattr(cli, "now", lambda: NOW)


def test_cli_confirms_only_after_typed_family_id(ready: list[Attempt]) -> None:
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 0, result.output
    before, prompt, after = result.output.partition("Type F0003 to confirm")
    assert prompt
    assert "Does a weekly close back inside" in before
    assert "v1" in before and "v2" in before
    assert (
        "This uses the holdout (2022-01-01 to 2025-12-31) for this family once. "
        "It cannot be undone."
    ) in before
    assert "v1" in after and "v2" in after and "ok" in after
    assert "BTC.spot.test n_bars 5.0" in after


def test_cli_refuses_wrong_input(registry: Registry, ready: list[Attempt]) -> None:
    result = CliRunner().invoke(cli.app, ARGS, input="yes\n")
    assert result.exit_code == 1
    assert "Not confirmed." in result.output
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []
        assert conn.execute("SELECT count(*) FROM runs").fetchone() == (len(ready),)


def test_cli_refuses_unlocked_family_without_prompt() -> None:
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 1
    assert "not locked" in result.output
    assert "Type F0003 to confirm" not in result.output


def test_cli_variant_error_is_final(
    ready: list[Attempt], count_runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_second(*args) -> list[Metric]:
        if args[2].id == "v2":
            raise ValueError("v2 failed")
        return count_runner(*args)

    monkeypatch.setitem(RUNNERS, "event", fail_second)
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 1
    assert "ok" in result.output
    assert "ValueError: v2 failed" in result.output
    assert "final" in result.output.lower()


def test_cli_finishes_an_interrupted_confirmation(
    registry: Registry, run_repo: Path, ready: list[Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=cli.now)
    monkeypatch.delitem(RUNNERS, "event")
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 0, result.output
    assert "Type F0003 to confirm" in result.output
    assert "final" in result.output.lower()
    with registry._connection() as conn:
        assert conn.execute("SELECT confirmed_at FROM families").fetchone() == (NOW,)
        assert conn.execute("SELECT count(*) FROM runs WHERE mode = 'confirm'").fetchone() == (0,)
