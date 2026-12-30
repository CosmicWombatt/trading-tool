from pathlib import Path

import pytest

from tt.config import load_config
from tt.registry.families import load_family
from tt.validate.runners import check_registrations

ROOT = Path(__file__).parents[2]
FAMILIES = sorted((ROOT / "config/families").glob("*.yaml"))


def test_project_has_families() -> None:
    assert FAMILIES


@pytest.mark.parametrize("path", FAMILIES, ids=lambda path: path.stem)
def test_project_family_can_run(path: Path) -> None:
    family = load_family(path)
    specs = check_registrations(family, load_config(ROOT))
    assert len(specs) == len(family.variants)
