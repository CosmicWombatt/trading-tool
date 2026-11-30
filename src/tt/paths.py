"""Locate the repository for commands run from any of its directories."""

from pathlib import Path


def find_repo_root(start: Path) -> Path:
    start = start.resolve()
    for directory in (start, *start.parents):
        if (directory / "config/instruments.yaml").is_file():
            return directory
    raise FileNotFoundError(f"No config/instruments.yaml found at or above {start}")
