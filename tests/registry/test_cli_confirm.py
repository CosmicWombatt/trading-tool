import subprocess
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from registry.conftest import commit_config
from typer.testing import CliRunner

from tt import cli
from tt.registry import Registry
from tt.registry import confirm as confirmation
from tt.registry.confirm import _open_holdout
from tt.registry.runs import RUNNERS, Attempt, Runner, RunOutput, execute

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
    assert after.count("Verdict: insufficient evidence") == 2


def test_cli_refuses_wrong_input(registry: Registry, ready: list[Attempt]) -> None:
    result = CliRunner().invoke(cli.app, ARGS, input="yes\n")
    assert result.exit_code == 1
    assert "Not confirmed." in result.output
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []
        assert conn.execute("SELECT count(*) FROM runs").fetchone() == (len(ready),)


def test_cli_requires_new_dev_runs_after_costs_change(
    registry: Registry, run_repo: Path, ready: list[Attempt], dev_attempt: Callable[..., Attempt]
) -> None:
    settings = run_repo / "config/settings.yaml"
    contents = settings.read_text(encoding="utf-8")
    changed = contents.replace("BTC.spot.bitstamp: 25", "BTC.spot.bitstamp: 26", 1)
    assert changed != contents
    settings.write_text(changed, encoding="utf-8")
    commit_config(run_repo)

    runner = CliRunner()
    for stale in (("v1", "v2"), ("v2",)):
        result = runner.invoke(cli.app, ARGS, input="F0003\n")
        assert result.exit_code == 1, result.output
        assert "settings changed" in result.output.lower()
        assert "Type F0003 to confirm" not in result.output
        for variant in ("v1", "v2"):
            assert (variant in result.output) is (variant in stale)
        with registry._connection() as conn:
            assert conn.execute("SELECT * FROM holdout_events").fetchall() == []
        assert dev_attempt(stale[0]).status == "ok"

    result = runner.invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 0, result.output
    with registry._connection() as conn:
        ((attempt_ids,),) = conn.execute("SELECT attempt_ids FROM holdout_events").fetchall()
    assert len(attempt_ids) == 2


def test_replays_do_not_count_as_new_dev_runs(
    registry: Registry, run_repo: Path, ready: list[Attempt]
) -> None:
    # A replay keeps the original seed, so it must not stand in for a run on the new settings.
    settings = run_repo / "config/settings.yaml"
    contents = settings.read_text(encoding="utf-8")
    changed = contents.replace("seed: 20261209", "seed: 1", 1)
    assert changed != contents
    settings.write_text(changed, encoding="utf-8")
    commit_config(run_repo)

    runner = CliRunner()
    for attempt in ready:
        replayed = runner.invoke(cli.app, ["run", "replay", attempt.attempt_id])
        assert replayed.exit_code == 0, replayed.output
    result = runner.invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 1, result.output
    assert "settings changed" in result.output.lower()
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []


def test_cli_refuses_unlocked_family_without_prompt() -> None:
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 1
    assert "not locked" in result.output
    assert "Type F0003 to confirm" not in result.output


def test_cli_variant_error_is_final(
    ready: list[Attempt], count_runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_second(*args) -> RunOutput:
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
    _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=cli.now)
    monkeypatch.delitem(RUNNERS, "event")
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 1, result.output
    assert "Type F0003 to confirm" in result.output
    for variant_id in ("v1", "v2"):
        assert f"{variant_id} not run (confirmation was interrupted)" in result.output
    assert "final" in result.output.lower()
    with registry._connection() as conn:
        assert conn.execute("SELECT confirmed_at FROM families").fetchone() == (NOW,)
        assert conn.execute("SELECT count(*) FROM runs WHERE mode = 'confirm'").fetchone() == (0,)


def test_cli_recovers_saved_metrics_and_missing_variants(
    registry: Registry, run_repo: Path, ready: list[Attempt], family_file: Path
) -> None:
    grant = _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=cli.now)
    first = execute(
        registry,
        run_repo,
        run_repo / "data",
        "F0003",
        "v1",
        "confirm",
        date(2022, 1, 1),
        date(2025, 12, 31),
        initiator="owner",
        now=cli.now,
        grant=grant,
    )
    assert first.status == "ok"
    family_file.unlink()
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 1, result.output
    assert "v1 ok" in result.output
    assert "Verdict: insufficient evidence" in result.output
    assert "v2 not run (confirmation was interrupted)" in result.output
    assert "final" in result.output.lower()
    with registry._connection() as conn:
        assert conn.execute("SELECT attempt_id FROM runs WHERE mode = 'confirm'").fetchall() == [
            (first.attempt_id,)
        ]


@pytest.mark.parametrize("opened", [True, False])
def test_cli_warns_when_an_exception_escapes_after_opening(
    registry: Registry,
    run_repo: Path,
    ready: list[Attempt],
    monkeypatch: pytest.MonkeyPatch,
    opened: bool,
) -> None:
    def fail(*args, **kwargs):
        if opened:
            _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=cli.now)
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(confirmation, "confirm", fail)
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 1
    assert "database unavailable" in result.output
    assert ("holdout is used" in result.output.lower()) is opened
    assert ("run tt confirm F0003 again to finalise" in result.output) is opened


def test_cli_requires_dev_runs_on_current_commit(
    registry: Registry,
    run_repo: Path,
    ready: list[Attempt],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-m", "New revision"],
        cwd=run_repo,
        check=True,
        capture_output=True,
    )
    runner = CliRunner()
    result = runner.invoke(cli.app, ARGS, input="F0003\n")
    assert result.exit_code == 1, result.output
    assert "The code changed since the dev runs. Run tt dev run F0003 again" in result.output
    assert "v1" in result.output and "v2" in result.output
    assert "Type F0003 to confirm" not in result.output
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []
    monkeypatch.setattr(cli, "now", lambda: NOW + timedelta(seconds=1))
    dev = runner.invoke(cli.app, ["dev", "run", "F0003"])
    assert dev.exit_code == 0, dev.output
    assert runner.invoke(cli.app, ARGS, input="F0003\n").exit_code == 0


def test_recovery_reports_a_successful_run_recorded_from_a_dirty_tree(
    registry: Registry,
    run_repo: Path,
    ready: list[Attempt],
) -> None:
    grant = _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=cli.now)
    for variant in ("v1", "v2"):
        attempt = execute(
            registry,
            run_repo,
            run_repo / "data",
            "F0003",
            variant,
            "confirm",
            date(2022, 1, 1),
            date(2025, 12, 31),
            initiator="owner",
            now=cli.now,
            grant=grant,
        )
        assert attempt.status == "ok"
    # A saved run from before confirmation pinned the clean state.
    with registry._connection() as conn:
        conn.execute(
            "UPDATE runs SET git_dirty = TRUE WHERE mode = 'confirm' AND variant_id = 'v2'"
        )
    result = CliRunner().invoke(cli.app, ARGS, input="F0003\n")
    first, second = result.output.split("v2 ok", 1)
    assert "Verdict: insufficient evidence" in first
    assert "the run was recorded from a dirty working tree" in second
    assert result.exit_code == 1, result.output
