import hashlib
from datetime import UTC, datetime
from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
from typer.testing import CliRunner

from tt import cli


def test_cli_lock_family(
    tmp_path: Path, family_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copytree(
        Path(__file__).parents[2] / "config",
        tmp_path / "config",
        ignore=ignore_patterns("families"),
        dirs_exist_ok=True,
    )
    nested = tmp_path / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    locked_at = datetime(2026, 12, 9, 10, tzinfo=UTC)
    monkeypatch.setattr(cli, "now", lambda: locked_at)
    runner = CliRunner()
    args = ["families", "lock", "F0003"]

    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    sha256 = hashlib.sha256(family_file.read_bytes()).hexdigest()
    assert result.output.strip() == f"Locked F0003 (sha256 {sha256[:12]})"

    monkeypatch.setattr(cli, "now", lambda: datetime(2026, 12, 10, tzinfo=UTC))
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert result.output.strip() == f"F0003 is already locked (since {locked_at.isoformat()})"

    family_file.write_bytes(family_file.read_bytes() + b"\n# edit\n")
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 1
    assert "new family" in result.output

    result = runner.invoke(cli.app, ["families", "lock", "F0009"])
    assert result.exit_code == 1
    assert "F0009" in result.output
