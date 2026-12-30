from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path

import polars as pl
import pytest

from tt.access import DataAccess
from tt.config import Config, load_config
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(ROOT)


def _publish(data_root: Path, closes: pl.DataFrame) -> DataAccess:
    path = data_root / "curated/snapshots/S1"
    path.mkdir(parents=True)
    (path / "quality.json").write_text('{"issues":[],"cross_checks":[]}', encoding="utf-8")
    bars = closes.with_columns(
        pl.lit("1d").alias("timeframe"),
        pl.col("close").alias("open"),
        pl.col("close").alias("high"),
        pl.col("close").alias("low"),
        pl.lit(1.0).alias("volume"),
        (pl.col("bar_end") + timedelta(minutes=15)).alias("available_at"),
        pl.lit("ok").alias("quality"),
    )
    bars.select(BARS_SCHEMA.names()).cast(BARS_SCHEMA).write_parquet(path / "bars.parquet")
    snapshot.publish(data_root, "S1")
    return DataAccess("dev", data_root)


@pytest.fixture(scope="module")
def reviewer_bars() -> pl.DataFrame:
    return pl.read_csv(
        ROOT / "tests/fixtures/engine/fill_series_2021-12.csv",
        schema_overrides={
            column: BARS_SCHEMA[column]
            for column in ("series_id", "label_date", "bar_start", "bar_end", "close")
        },
    )


@pytest.fixture(scope="module")
def reviewer_access(
    tmp_path_factory: pytest.TempPathFactory, reviewer_bars: pl.DataFrame
) -> DataAccess:
    return _publish(tmp_path_factory.mktemp("reviewer"), reviewer_bars)


@pytest.fixture(scope="module")
def daily_access(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[[str, list[float]], DataAccess]:
    root = tmp_path_factory.mktemp("daily")
    ids = count()

    def publish(series_id: str, prices: list[float]) -> DataAccess:
        first_close = datetime(2021, 12, 20, 21, tzinfo=UTC)
        bar_ends = [first_close + timedelta(days=index) for index in range(len(prices))]
        closes = pl.DataFrame(
            {
                "series_id": [series_id] * len(prices),
                "label_date": [end.date() for end in bar_ends],
                "bar_start": [end - timedelta(hours=6, minutes=30) for end in bar_ends],
                "bar_end": bar_ends,
                "close": prices,
            }
        )
        return _publish(root / str(next(ids)), closes)

    return publish
