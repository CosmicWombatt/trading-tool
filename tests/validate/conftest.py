from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from itertools import count
from pathlib import Path

import polars as pl
import pytest

from tt.access import DataAccess
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA

type DailyRow = tuple[date, float | None, float | None, float | None]


@pytest.fixture
def publish(tmp_path: Path) -> Callable[[Sequence[DailyRow], str], DataAccess]:
    ids = count()

    def publish_rows(rows: Sequence[DailyRow], series_id: str = "BTC.spot.test") -> DataAccess:
        daily = []
        for label, high, low, close in rows:
            start = datetime.combine(label, time.min, tzinfo=UTC)
            end = start + timedelta(days=1)
            daily.append(
                {
                    "series_id": series_id,
                    "timeframe": "1d",
                    "bar_start": start,
                    "bar_end": end,
                    "label_date": label,
                    "open": close,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": 1.0,
                    "available_at": end + timedelta(minutes=5),
                    "quality": "ok",
                }
            )
        bars = pl.DataFrame(daily, schema=BARS_SCHEMA)
        weekly = (
            bars.sort("label_date")
            .group_by(week=pl.col("label_date").dt.truncate("1w"), maintain_order=True)
            .agg(
                pl.len().alias("count"),
                pl.col("label_date").n_unique().alias("days"),
                pl.col("bar_start", "open").first(),
                pl.col("bar_end", "close", "available_at").last(),
                pl.col("high").max(),
                pl.col("low").min(),
                pl.col("volume").sum(),
            )
            .filter((pl.col("count") == 7) & (pl.col("days") == 7))
            .with_columns(
                series_id=pl.lit(series_id),
                timeframe=pl.lit("1w"),
                label_date=pl.col("week"),
                quality=pl.lit("ok"),
            )
            .select(BARS_SCHEMA.names())
            .cast(BARS_SCHEMA)
        )
        data_root = tmp_path / str(next(ids))
        path = data_root / "curated/snapshots/S1"
        path.mkdir(parents=True)
        (path / "quality.json").write_text('{"issues":[],"cross_checks":[]}', encoding="utf-8")
        pl.concat([bars, weekly]).write_parquet(path / "bars.parquet")
        snapshot.publish(data_root, "S1")
        return DataAccess("dev", data_root)

    return publish_rows
