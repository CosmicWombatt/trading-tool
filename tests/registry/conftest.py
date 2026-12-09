import random
import subprocess
from datetime import date
from pathlib import Path
from shutil import copyfile

import pytest

from tt.access import DataAccess
from tt.registry import Registry
from tt.registry.families import Family, Variant
from tt.registry.runs import Metric, Runner


@pytest.fixture
def family_file(tmp_path: Path) -> Path:
    path = tmp_path / "config/families/F0003-donalt-weekly-range-reclaim.yaml"
    path.parent.mkdir(parents=True)
    copyfile(Path(__file__).with_name(path.name), path)
    return path


@pytest.fixture
def run_repo(holdout_data_root: Path, family_file: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = holdout_data_root.parent
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    assert family_file.is_relative_to(root)
    git("init")
    git("config", "user.name", "Registry Tests")
    git("config", "user.email", "registry@example.invalid")
    (root / ".git/info/exclude").write_text("/data/\n", encoding="utf-8")
    git("add", "config")
    git("-c", "commit.gpgsign=false", "commit", "--no-verify", "-m", "Evaluation fixture")
    return root


@pytest.fixture
def registry(run_repo: Path) -> Registry:
    return Registry(run_repo / "data/tt.duckdb")


@pytest.fixture
def count_runner() -> Runner:
    def count(
        access: DataAccess, family: Family, variant: Variant, start: date, end: date, seed: int
    ) -> list[Metric]:
        return [
            Metric("BTC.spot.test", "n_bars", float(access.bars("BTC.spot.test", "1d").height)),
            Metric("BTC.spot.test", "draw", random.Random(seed).random()),
        ]

    return count
