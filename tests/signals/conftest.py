from pathlib import Path

import pytest

from tt.config import Config, load_config


@pytest.fixture
def config() -> Config:
    return load_config(Path(__file__).parents[2])
