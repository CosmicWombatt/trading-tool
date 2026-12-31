import socket
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from itertools import count
from pathlib import Path
from shutil import copytree, ignore_patterns

import polars as pl
import pytest

from tt.access import DataAccess
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA


@pytest.fixture(autouse=True)
def unset_credentials(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is None:
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        monkeypatch.delenv("NTFY_TOPIC", raising=False)


@pytest.fixture(autouse=True)
def block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is not None:
        return

    def blocked_connect(self: socket.socket, address: object) -> None:
        raise RuntimeError("network blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)


@pytest.fixture
def holdout_data_root(tmp_path: Path) -> Path:
    # Tests write their own families, so the project's real ones stay out.
    copytree(
        Path(__file__).parents[1] / "config",
        tmp_path / "config",
        ignore=ignore_patterns("families"),
        dirs_exist_ok=True,
    )
    data_root = tmp_path / "data"
    _publish_holdout_snapshot(data_root, "S1")
    return data_root


@pytest.fixture
def covering_snapshot(holdout_data_root: Path) -> str:
    _publish_holdout_snapshot(holdout_data_root, "S-covering", cover_holdout=True)
    return "S-covering"


@pytest.fixture
def publish_s2(holdout_data_root: Path) -> Callable[[], None]:
    def publish() -> None:
        _publish_holdout_snapshot(holdout_data_root, "S2", ("2021-12-29",))

    return publish


HOLDOUT_FIRST = date(2022, 1, 1)
HOLDOUT_STOP = date(2026, 1, 1)
HOLDOUT_DAYS = (HOLDOUT_STOP - HOLDOUT_FIRST).days


def _publish_holdout_snapshot(
    data_root: Path,
    snapshot_id: str,
    extra_daily_starts: tuple[str, ...] = (),
    *,
    cover_holdout: bool = False,
) -> None:
    path = data_root / "curated/snapshots" / snapshot_id
    path.mkdir(parents=True)
    (path / "quality.json").write_text('{"issues":[],"cross_checks":[]}', encoding="utf-8")

    bars = []
    for timeframe, days, starts in (
        (
            "1d",
            1,
            (
                *extra_daily_starts,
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
        if cover_holdout:
            first = HOLDOUT_FIRST if timeframe == "1d" else date(2022, 1, 3)
            coverage = (
                (first + timedelta(days=offset)).isoformat()
                for offset in range(0, (HOLDOUT_STOP - first).days, days)
            )
            starts = tuple(sorted(set(starts).union(coverage)))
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
    snapshot.publish(data_root, snapshot_id)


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
