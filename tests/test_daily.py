from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote_plus

import pytest
import typer
from polars.exceptions import PanicException
from typer.testing import CliRunner, Result

from tt import cli

NOW = datetime(2027, 1, 18, 0, 30, tzinfo=UTC)
STEPS = (
    ("update", "Data update"),
    ("resolve", "Scenarios resolve"),
    ("alerts_check", "Alerts check"),
    ("_weekly", "Weekly report"),
)
type DailyRun = tuple[Callable[[], Result], list[str], Path, Path]


@pytest.fixture
def daily_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DailyRun:
    monkeypatch.setattr(cli, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "now", lambda: NOW)
    calls: list[str] = []
    for name, _ in STEPS:

        def step(*args: object, step_name: str = name) -> None:
            calls.append(step_name)
            typer.echo(f"output from {step_name}")

        monkeypatch.setattr(cli, name, step, raising=False)
    return (
        lambda: CliRunner().invoke(cli.app, ["daily"]),
        calls,
        tmp_path / "data/logs/daily-2027-01-18.log",
        tmp_path / "reports/weekly-2027-01-11.md",
    )


def test_success(daily_run: DailyRun) -> None:
    run, calls, log, _ = daily_run
    result = run()
    assert result.exit_code == 0, result.output
    assert calls == [name for name, _ in STEPS]
    logged = log.read_text()
    for name, heading in STEPS:
        assert heading in result.output
        assert heading in logged
        assert f"output from {name}" in logged
    assert "Started" in logged
    assert "Finished" in logged
    assert "2027-01-18T00:30:00+00:00" in logged


@pytest.mark.parametrize(("step", "heading"), STEPS)
@pytest.mark.parametrize("failure", ["exception", "exit", "return", "panic"])
def test_step_failure(
    daily_run: DailyRun, monkeypatch: pytest.MonkeyPatch, step: str, heading: str, failure: str
) -> None:
    run, calls, log, _ = daily_run

    def fail(*args: object) -> int:
        calls.append(step)
        if failure == "exception":
            raise RuntimeError("broken")
        if failure == "exit":
            raise typer.Exit(2)
        if failure == "panic":
            raise PanicException("Polars step panicked")
        return 2

    monkeypatch.setattr(cli, step, fail, raising=False)
    result = run()
    assert result.exit_code == 1
    assert calls == [name for name, _ in STEPS]
    assert f"{heading} failed" in result.output
    assert f"{heading} failed" in log.read_text()
    if failure == "panic":
        assert "PanicException: Polars step panicked" in log.read_text()


def test_existing_weekly_report(daily_run: DailyRun) -> None:
    run, calls, log, report = daily_run
    report.parent.mkdir()
    report.write_text("existing report")
    assert run().exit_code == 0
    assert calls == [name for name, _ in STEPS]
    assert "output from _weekly" in log.read_text()


def test_append_and_flush(daily_run: DailyRun, monkeypatch: pytest.MonkeyPatch) -> None:
    run, _, log, _ = daily_run
    assert run().exit_code == 0
    first = log.read_text()

    def update() -> None:
        typer.echo("second update")
        assert log.read_text().endswith("second update\n")

    monkeypatch.setattr(cli, "update", update)
    assert run().exit_code == 0
    logged = log.read_text()
    assert logged.startswith(first)
    assert logged.count("Started") == logged.count("Finished") == 2
    assert list(log.parent.iterdir()) == [log]


def test_credentials_redacted(daily_run: DailyRun, monkeypatch: pytest.MonkeyPatch) -> None:
    run, _, log, _ = daily_run
    key = "fake fred key+123"
    topic = "private_test_topic"
    monkeypatch.setenv("FRED_API_KEY", key)
    monkeypatch.setenv("NTFY_TOPIC", topic)

    def fail() -> None:
        typer.echo(f"failure for {topic}", err=True)
        raise RuntimeError(
            f"fetch https://example.test/?api_key=unconfigured-token&other={quote_plus(key)}"
        )

    monkeypatch.setattr(cli, "update", fail)
    result = run()
    assert result.exit_code == 1
    for output in (result.output, log.read_text()):
        for secret in (key, quote_plus(key), topic, "unconfigured-token"):
            assert secret not in output
        assert "Data update failed" in output
        assert "https://example.test/" in output


def test_interrupt_stops_later_steps(daily_run: DailyRun, monkeypatch: pytest.MonkeyPatch) -> None:
    run, calls, log, _ = daily_run

    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "resolve", interrupted)
    assert run().exit_code != 0
    assert calls == ["update"]
    assert "Finished" in log.read_text()
