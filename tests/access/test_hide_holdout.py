from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import polars as pl
import pytest

from tt.access import DataAccess
from tt.registry import Registry
from tt.registry.families import lock_family

SIGNAL = "donalt.range_reclaim@1"
SERIES = "BTC.spot.bitstamp"
PARAMS: dict[object, object] = {"range_weeks": 6, "reclaim_within_weeks": 8}
NOW = datetime(2026, 12, 30, tzinfo=UTC)


@pytest.fixture
def items() -> pl.DataFrame:
    start = datetime(2022, 1, 1, tzinfo=UTC)
    end = datetime(2026, 1, 1, tzinfo=UTC)
    day = timedelta(days=1)
    return pl.DataFrame(
        {
            "bar_start": [end, start - day, end - day, start - 2 * day, start - day],
            "bar_end": [end + day, start + day, end + day, start - day, start],
            "available_at": [end + day, start + day, end + day, start, start - day],
            "item": ["after", "crosses start", "crosses end", "late release", "before"],
        }
    )


@pytest.fixture
def confirmed(holdout_data_root: Path) -> Registry:
    config = holdout_data_root.parent / "config/families"
    config.mkdir()
    family_name = "F0003-donalt-weekly-range-reclaim.yaml"
    copyfile(Path(__file__).parents[2] / "config/families" / family_name, config / family_name)
    registry = Registry(holdout_data_root / "tt.duckdb")
    lock_family(registry, holdout_data_root.parent, "F0003", NOW)
    with registry._connection() as conn:
        conn.execute("UPDATE families SET confirmed_at = ? WHERE family_id = 'F0003'", [NOW])
    return registry


@pytest.mark.parametrize(
    ("mode", "family_id", "signal", "params", "series_id", "timeframe", "show_all"),
    [
        ("dev", None, SIGNAL, PARAMS, SERIES, "1w", False),
        ("live", None, SIGNAL, PARAMS, SERIES, "1w", False),
        ("live", "F0004", SIGNAL, PARAMS, SERIES, "1w", False),
        ("live", "F0003", "donalt.range_reclaim@2", PARAMS, SERIES, "1w", False),
        ("live", "F0003", SIGNAL, {"range_weeks": 6}, SERIES, "1w", False),
        ("live", "F0003", SIGNAL, PARAMS, "BTC.spot.coinbase", "1w", False),
        ("live", "F0003", SIGNAL, PARAMS, SERIES, "1d", False),
        ("live", "F0003", SIGNAL, PARAMS, SERIES, "1w", True),
    ],
)
def test_holdout_filter_requires_exact_confirmed_live_family(
    holdout_data_root: Path,
    confirmed: Registry,
    items: pl.DataFrame,
    mode: str,
    family_id: str | None,
    signal: str,
    params: dict[object, object],
    series_id: str,
    timeframe: str,
    show_all: bool,
) -> None:
    access = DataAccess(mode, holdout_data_root, family_id=family_id)
    result = access.hide_holdout(
        items, signal=signal, params=params, series_id=series_id, timeframe=timeframe
    )
    assert result.equals(items if show_all else items[[0, 4]])


def test_holdout_filter_hides_items_when_registry_cannot_be_read(
    holdout_data_root: Path, confirmed: Registry, items: pl.DataFrame
) -> None:
    access = DataAccess("live", holdout_data_root, family_id="F0003")

    def assert_hidden() -> None:
        result = access.hide_holdout(
            items, signal=SIGNAL, params=PARAMS, series_id=SERIES, timeframe="1w"
        )
        assert result.equals(items[[0, 4]])

    with confirmed._connection() as conn:
        assert_hidden()
        contents = "bad yaml"
        conn.execute(
            "UPDATE families SET yaml = ?, sha256 = ? WHERE family_id = 'F0003'",
            [contents, sha256(contents.encode()).hexdigest()],
        )
    assert_hidden()
    path = holdout_data_root / "tt.duckdb"
    path.unlink()
    assert_hidden()
    path.write_bytes(b"not a database")
    assert_hidden()
