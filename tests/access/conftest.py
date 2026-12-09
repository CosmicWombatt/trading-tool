from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copytree

import polars as pl
import pytest

from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA


@pytest.fixture
def holdout_data_root(tmp_path: Path) -> Path:
    copytree(Path(__file__).parents[2] / "config", tmp_path / "config")
    data_root = tmp_path / "data"
    path = data_root / "curated/snapshots/S1"
    path.mkdir(parents=True)
    (path / "quality.json").write_text('{"issues":[],"cross_checks":[]}', encoding="utf-8")

    bars = []
    for timeframe, days, starts in (
        (
            "1d",
            1,
            (
                "2021-12-30",
                "2021-12-31",
                "2022-01-01",
                "2022-01-02",
                "2025-12-30",
                "2025-12-31",
                "2026-01-01",
                "2026-01-02",
            ),
        ),
        ("1w", 7, ("2021-12-20", "2021-12-27", "2025-12-22", "2025-12-29", "2026-01-05")),
    ):
        # Store bars in reverse order to exercise outcome sorting.
        for start in reversed(starts):
            bar_start = datetime.fromisoformat(start).replace(tzinfo=UTC)
            bar_end = bar_start + timedelta(days=days)
            bars.append(
                {
                    "series_id": "BTC.spot.test",
                    "timeframe": timeframe,
                    "bar_start": bar_start,
                    "bar_end": bar_end,
                    "label_date": bar_start.date(),
                    "open": 100.0,
                    "high": 102.0,
                    "low": 99.0,
                    "close": 101.0,
                    "volume": 1.0,
                    "available_at": bar_end + timedelta(minutes=15),
                    "quality": "ok",
                }
            )
    pl.DataFrame(bars, schema=BARS_SCHEMA).write_parquet(path / "bars.parquet")

    observations = []
    for published in (
        "2021-12-31T12:00Z",
        "2022-01-01T00:00Z",
        "2022-01-05T00:00Z",
        "2025-12-31T23:59Z",
        "2026-01-01T00:00Z",
    ):
        available_at = datetime.fromisoformat(published)
        period = (available_at - timedelta(days=1)).date()
        observations.append(
            {
                "series_id": "US.macro.TEST",
                "field": "value",
                "period_date": period,
                "period_end": period,
                "vintage": available_at.date(),
                "value": 1.0,
                "available_at": available_at,
                "estimated": False,
                "quality": "ok",
            }
        )
    pl.DataFrame(observations, schema=OBSERVATIONS_SCHEMA).write_parquet(
        path / "observations.parquet"
    )
    snapshot.publish(data_root, "S1")
    return data_root
