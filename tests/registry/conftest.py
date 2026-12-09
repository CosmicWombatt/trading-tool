from pathlib import Path
from shutil import copyfile

import pytest


@pytest.fixture
def family_file(tmp_path: Path) -> Path:
    path = tmp_path / "config/families/F0003-donalt-weekly-range-reclaim.yaml"
    path.parent.mkdir(parents=True)
    copyfile(Path(__file__).with_name(path.name), path)
    return path
