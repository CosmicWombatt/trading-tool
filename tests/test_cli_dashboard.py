import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from tt import cli


def test_dashboard_launches_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root / "src")
    run = Mock(return_value=subprocess.CompletedProcess([], 7))
    monkeypatch.setattr(subprocess, "run", run)

    result = CliRunner().invoke(cli.app, ["dashboard"])

    assert result.exit_code == 7
    assert result.output == (
        "Chartbook: open http://localhost:8501 in your browser. Press Ctrl+C to stop.\n"
    )
    run.assert_called_once_with(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(root / "src/tt/dashboard/app.py"),
            "--server.address",
            "localhost",
            "--server.port",
            "8501",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=root,
    )
