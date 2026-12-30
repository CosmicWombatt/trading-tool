from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import tt.playbooks  # noqa: F401
from tt.detect import DETECTORS, DetectorError

KEY = "cycle.low_15d@1"
STAMP = pl.Datetime("us", "UTC")


def _bars(count: int, lows: dict[int, int]) -> pl.DataFrame:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    starts = [start + timedelta(days=i) for i in range(count)]
    return (
        pl.DataFrame(
            {
                "bar_start": pl.Series(starts, dtype=STAMP),
                "low": pl.Series([lows.get(i, 100) for i in range(count)], dtype=pl.Float64),
            }
        )
        .with_columns(
            bar_end=pl.col("bar_start") + timedelta(days=1),
            label_date=pl.col("bar_start").dt.date(),
        )
        .with_columns(available_at=pl.col("bar_end") + timedelta(minutes=5))
    )


@pytest.mark.parametrize(
    ("count", "lows", "expected_positions"),
    [
        pytest.param(36, {20: 90}, [20], id="confirmed-on-last-bar"),
        pytest.param(35, {20: 90}, [], id="missing-last-bar"),
        pytest.param(36, {14: 90}, [], id="too-early"),
        pytest.param(36, {15: 90}, [15], id="first-eligible-bar"),
        pytest.param(51, {20: 90, 25: 90}, [20], id="earlier-tied-low"),
        pytest.param(51, {20: 90, 30: 80}, [30], id="later-lower-low"),
        pytest.param(52, {20: 90, 36: 90}, [20, 36], id="lows-16-bars-apart"),
        pytest.param(52, {}, [], id="flat"),
        pytest.param(30, {15: 90}, [], id="too-few-bars"),
        pytest.param(0, {}, [], id="empty"),
    ],
)
def test_cycle_lows(count: int, lows: dict[int, int], expected_positions: list[int]) -> None:
    bars = _bars(count, lows)
    expected = pl.DataFrame(
        [(bars[i, "bar_end"], bars[i + 15, "available_at"]) for i in expected_positions],
        schema={"bar_end": STAMP, "confirmed_at": STAMP},
        orient="row",
    )
    assert_frame_equal(DETECTORS[KEY](bars, "low"), expected, check_exact=True)


def test_shuffled_bars_give_the_same_lows() -> None:
    bars = _bars(52, {20: 90, 36: 90})
    indices = [*range(1, bars.height, 2), *range(0, bars.height, 2)]
    detect = DETECTORS[KEY]
    assert_frame_equal(detect(bars[indices], "low"), detect(bars, "low"), check_exact=True)


def test_high_is_undefined() -> None:
    with pytest.raises(DetectorError):
        DETECTORS[KEY](_bars(36, {20: 90}), "high")
