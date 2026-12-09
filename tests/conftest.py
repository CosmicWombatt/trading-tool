import socket
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copytree

import polars as pl
import pytest

from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA


@pytest.fixture(autouse=True)
def unset_fred_key(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is None:
        monkeypatch.delenv("FRED_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is not None:
        return

    def blocked_connect(self: socket.socket, address: object) -> None:
        raise RuntimeError("network blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)


@pytest.fixture
def holdout_data_root(tmp_path: Path) -> Path:
    copytree(Path(__file__).parents[1] / "config", tmp_path / "config", dirs_exist_ok=True)
    data_root = tmp_path / "data"
    _publish_holdout_snapshot(data_root, "S1")
    return data_root


@pytest.fixture
def publish_s2(holdout_data_root: Path) -> Callable[[], None]:
    def publish() -> None:
        _publish_holdout_snapshot(holdout_data_root, "S2", ("2021-12-29",))

    return publish


def _publish_holdout_snapshot(
    data_root: Path, snapshot_id: str, extra_daily_starts: tuple[str, ...] = ()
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
