import os
import stat
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tt import cli

NOW = datetime(2027, 1, 15, 12, tzinfo=UTC)
TEMPLATE = b"FRED_API_KEY=\r\nNTFY_TOPIC=\r\n"
FRED = "fake-fred-api-key"
TOPIC = "private_test_topic"
BRISBANE_COMMAND = (
    "$trigger = New-ScheduledTaskTrigger -Daily -At '10:30'; "
    "$trigger.StartBoundary = '2027-01-15T10:30:00+10:00'; "
    "Register-ScheduledTask -TaskName 'Trading Tool daily' "
    "-Action (New-ScheduledTaskAction -Execute 'wsl.exe' "
    """-Argument '-d Ubuntu -- bash -lc "cd ''/home/x/dev/trading tool'' && uv run tt daily"') """
    "-Trigger $trigger -Settings (New-ScheduledTaskSettingsSet -StartWhenAvailable "
    "-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries) -Force"
)


@pytest.fixture
def setup_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / ".env.example").write_bytes(TEMPLATE)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/uv").touch(mode=0o700)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(cli, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "now", lambda: NOW)
    return tmp_path


@pytest.fixture
def local_zone(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    def set_zone(zone: str) -> None:
        monkeypatch.setenv("TZ", zone)
        time.tzset()

    yield set_zone
    monkeypatch.undo()
    time.tzset()


def test_setup_creates_env(setup_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", FRED)
    monkeypatch.setenv("NTFY_TOPIC", TOPIC)
    result = CliRunner().invoke(cli.app, ["setup"])
    assert result.exit_code == 0, result.output
    env = setup_root / ".env"
    assert env.read_bytes() == TEMPLATE
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert (setup_root / "data").is_dir()
    assert FRED not in result.output
    assert TOPIC not in result.output


def test_setup_preserves_env(setup_root: Path) -> None:
    env = setup_root / ".env"
    original = f"# keep this\r\nFRED_API_KEY='{FRED}'\r\nNTFY_TOPIC='{TOPIC}'\r\n".encode()
    env.write_bytes(original)
    env.chmod(0o644)
    result = CliRunner().invoke(cli.app, ["setup"])
    assert result.exit_code == 0, result.output
    assert env.read_bytes() == original
    assert stat.S_IMODE(env.stat().st_mode) == 0o644
    assert "Warning" in result.output
    assert "read" in result.output
    assert FRED not in result.output
    assert TOPIC not in result.output


@pytest.mark.parametrize(
    ("zone", "local_time", "boundary"),
    [
        ("Australia/Brisbane", "10:30", "2027-01-15T10:30:00+10:00"),
        ("America/New_York", "19:30", "2027-01-14T19:30:00-05:00"),
    ],
)
def test_local_schedule(
    setup_root: Path, local_zone: Callable[[str], None], zone: str, local_time: str, boundary: str
) -> None:
    local_zone(zone)
    result = CliRunner().invoke(cli.app, ["setup"])
    assert f"-Daily -At '{local_time}'" in result.output
    assert f"$trigger.StartBoundary = '{boundary}'" in result.output


def test_exact_powershell_command(setup_root: Path, local_zone: Callable[[str], None]) -> None:
    from tt.setup import schedule_command

    local_zone("Australia/Brisbane")
    assert schedule_command(
        Path("/home/x/dev/trading tool"), os.environ["WSL_DISTRO_NAME"], NOW
    ) == (BRISBANE_COMMAND)
    result = CliRunner().invoke(cli.app, ["setup"])
    assert BRISBANE_COMMAND.replace("/home/x/dev/trading tool", str(setup_root)) in (
        result.output.splitlines()
    )


def test_fred_required_ntfy_optional(setup_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    result = runner.invoke(cli.app, ["setup"])
    assert result.exit_code == 1
    assert "FRED_API_KEY: missing" in result.output
    monkeypatch.setenv("FRED_API_KEY", FRED)
    result = runner.invoke(cli.app, ["setup"])
    assert result.exit_code == 0, result.output
    assert "Warning" in result.output
    assert "NTFY_TOPIC: missing" in result.output


@pytest.mark.parametrize(
    ("topic", "warning"), [("short", "16"), ("invalid topic...", "invalid")], ids=["size", "syntax"]
)
def test_topic_warning(
    setup_root: Path, monkeypatch: pytest.MonkeyPatch, topic: str, warning: str
) -> None:
    monkeypatch.setenv("FRED_API_KEY", FRED)
    monkeypatch.setenv("NTFY_TOPIC", topic)
    result = CliRunner().invoke(cli.app, ["setup"])
    assert result.exit_code == 0, result.output
    assert warning in result.output
    assert topic not in result.output


@pytest.mark.parametrize("distro", [None, "bad'distro", 'bad"distro', "bad\ndistro"])
def test_no_command_for_missing_or_unsupported_distro(
    setup_root: Path, monkeypatch: pytest.MonkeyPatch, distro: str | None
) -> None:
    monkeypatch.setenv("FRED_API_KEY", FRED)
    if distro is None:
        monkeypatch.delenv("WSL_DISTRO_NAME")
    else:
        monkeypatch.setenv("WSL_DISTRO_NAME", distro)
    result = CliRunner().invoke(cli.app, ["setup"])
    assert "Register-ScheduledTask" not in result.output
    assert ("inside WSL" if distro is None else "quote or newline") in result.output


def test_missing_uv(setup_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", FRED)
    (setup_root / "bin/uv").unlink()
    result = CliRunner().invoke(cli.app, ["setup"])
    assert result.exit_code == 1
    assert "uv: missing" in result.output
