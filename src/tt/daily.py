"""Run the scheduled commands and log their output."""

import sys
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from io import TextIOBase
from pathlib import Path
from typing import TextIO
from urllib.parse import quote, quote_plus

import typer

from tt.config import load_secrets
from tt.sources.http import redact_error


def _redactor(root: Path) -> Callable[[str], str]:
    try:
        secrets = load_secrets(root)
    except (OSError, ValueError):
        # The commands still need to run. Their output cannot be checked for credentials.
        return lambda _: "[output withheld because credentials could not be read]"

    values = set()
    for secret in (secrets.fred_api_key, secrets.ntfy_topic):
        if secret is not None:
            value = secret.reveal()
            values.update((quote(value, safe=""), quote_plus(value), *value.splitlines()))
    variants = sorted(values - {""}, key=lambda value: (-len(value), value))

    def redact(line: str) -> str:
        line = redact_error(line)
        for variant in variants:
            line = line.replace(variant, "***")
        return line

    return redact


class _DailyOutput(TextIOBase):
    def __init__(self, screen: TextIO, log: TextIO, redact: Callable[[str], str]) -> None:
        self._screen = screen
        self._log = log
        self._redact = redact
        self._pending = ""

    def write(self, text: str) -> int:
        # Hold partial writes so a credential split across writes can still be masked.
        lines = (self._pending + text).split("\n")
        self._pending = lines.pop()
        for line in lines:
            self._emit(line)
        return len(text)

    def _emit(self, line: str) -> None:
        line = self._redact(line) + "\n"
        self._log.write(line)
        self._screen.write(line)
        self._screen.flush()

    def finish_line(self) -> None:
        if self._pending:
            self._emit(self._pending)
            self._pending = ""


def run_daily(
    root: Path,
    clock: Callable[[], datetime],
    update: Callable[[], int | None],
    resolve: Callable[[], int | None],
    alerts: Callable[[], int | None],
    weekly: Callable[[datetime], int | None],
) -> int:
    started = clock().astimezone(UTC)
    log_path = root / "data" / "logs" / f"daily-{started.date()}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    redact = _redactor(root)

    def report_if_missing() -> int | None:
        # Use the same Monday-to-Sunday UTC week as write_weekly.
        monday = started.date() - timedelta(days=started.weekday() + 7)
        if (root / "reports" / f"weekly-{monday}.md").is_file():
            typer.echo("Report already exists.")
            return None
        return weekly(started)

    steps = (
        ("Data update", update),
        ("Scenarios resolve", resolve),
        ("Alerts check", alerts),
        ("Weekly report", report_if_missing),
    )
    failed = False
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        stdout_screen = sys.stdout
        stdout = _DailyOutput(stdout_screen, log, redact)
        stderr = _DailyOutput(sys.stderr, log, redact)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            # Keep fixed run status and headings visible even if credential loading failed.
            def status(line: str) -> None:
                log.write(line + "\n")
                stdout_screen.write(line + "\n")
                stdout_screen.flush()

            status(f"Started daily run at {started.isoformat()}")
            try:
                for heading, action in steps:
                    status(f"\n=== {heading} ===")
                    detail = None
                    try:
                        code = action()
                    except typer.Exit as error:
                        code = error.exit_code
                    except SystemExit as error:
                        code = (
                            error.code
                            if isinstance(error.code, int)
                            else int(error.code is not None)
                        )
                    except Exception as error:
                        code = 1
                        detail = redact(f"{type(error).__name__}: {error}")
                    finally:
                        stdout.finish_line()
                        stderr.finish_line()

                    if code:
                        failed = True
                        status(f"{heading} failed ({detail or f'exit {code}'})")
            except KeyboardInterrupt:
                status("Daily run interrupted.")
                raise
            finally:
                status(f"Finished daily run at {clock().astimezone(UTC).isoformat()}")
    return int(failed)
