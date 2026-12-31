"""Check local prerequisites and print the Windows scheduling command."""

import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from shutil import which

import typer

from tt.config import load_secrets


def schedule_command(root: Path, distro: str, now: datetime) -> str:
    path = str(root)
    if any(char in path or char in distro for char in "'\"‘’“”\r\n"):
        raise ValueError("Cannot schedule a repo path or WSL distro containing a quote or newline.")
    # A quoted Windows argument ending in a backslash needs that backslash doubled.
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", distro):
        trailing = len(distro) - len(distro.rstrip("\\"))
        distro = f'"{distro}' + "\\" * trailing + '"'
    arguments = f"-d {distro} -- bash -lc \"cd '{path}' && uv run tt daily\""
    # PowerShell single-quoted literals escape embedded single quotes by doubling them.
    arguments = arguments.replace("'", "''")
    local = now.astimezone(UTC).replace(hour=0, minute=30, second=0, microsecond=0).astimezone()
    return (
        f"$trigger = New-ScheduledTaskTrigger -Daily -At '{local:%H:%M}'; "
        # The explicit offset keeps the daily trigger tied to 00:30 UTC through DST.
        f"$trigger.StartBoundary = '{local.isoformat(timespec='seconds')}'; "
        "Register-ScheduledTask -TaskName 'Trading Tool daily' "
        f"-Action (New-ScheduledTaskAction -Execute 'wsl.exe' -Argument '{arguments}') "
        "-Trigger $trigger -Settings (New-ScheduledTaskSettingsSet -StartWhenAvailable "
        "-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries) -Force"
    )


def _prepare_env(root: Path) -> None:
    env = root / ".env"
    if not env.exists() and not env.is_symlink():
        template = (root / ".env.example").read_bytes()
        try:
            fd = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "wb") as file:
                os.fchmod(file.fileno(), 0o600)
                file.write(template)
            typer.echo("Created .env from .env.example.")
    if env.stat().st_mode & 0o044:
        typer.echo("Warning: others can read .env. Set its permissions to 600.")


def run_setup(root: Path, now: datetime) -> int:
    python_ok = sys.version_info >= (3, 12)
    uv_ok = which("uv") is not None
    typer.echo("Python: OK" if python_ok else "Python: 3.12 or newer required")
    typer.echo("uv: OK" if uv_ok else "uv: missing")
    failed = not (python_ok and uv_ok)

    try:
        (root / "data").mkdir(exist_ok=True)
    except OSError:
        typer.echo("Could not create data/.")
        failed = True

    try:
        _prepare_env(root)
        secrets = load_secrets(root)
    except (OSError, ValueError):
        typer.echo("Could not prepare or read .env.")
        failed = True
    else:
        fred_set = secrets.fred_api_key is not None
        typer.echo("FRED_API_KEY: set" if fred_set else "FRED_API_KEY: missing")
        failed = failed or not fred_set

        if secrets.ntfy_topic is None:
            typer.echo("Warning: NTFY_TOPIC: missing. Phone alerts need a private topic.")
        else:
            typer.echo("NTFY_TOPIC: set")
            topic = secrets.ntfy_topic.reveal()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", topic):
                typer.echo("Warning: NTFY_TOPIC is invalid. Use 1–64 letters, digits, _ or -.")
            elif len(topic) < 16:
                typer.echo("Warning: use at least 16 characters for NTFY_TOPIC.")

    distro = os.environ.get("WSL_DISTRO_NAME")
    if not distro:
        typer.echo("Run tt setup inside WSL to get the PowerShell command.")
    else:
        try:
            command = schedule_command(root, distro, now)
        except ValueError as error:
            typer.echo(str(error))
        else:
            typer.echo("Paste this command into Windows PowerShell to schedule the daily run.")
            typer.echo(command)
    return int(failed)
