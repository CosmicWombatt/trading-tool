import socket

import pytest
from typer.testing import CliRunner

from tt.cli import app


def test_version() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "tt 0.1.0"


def test_help_lists_data_group() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "data" in result.stdout
    data_help = runner.invoke(app, ["data", "--help"])
    assert data_help.exit_code == 0
    assert "Fetch, build, check and inspect curated data." in data_help.stdout


def test_tcp_connection_is_blocked() -> None:
    with socket.socket() as connection, pytest.raises(RuntimeError, match="network blocked"):
        connection.connect(("127.0.0.1", 9))
