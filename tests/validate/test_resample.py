from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray
from polars.testing import assert_frame_equal

from tt.store.curate import BARS_SCHEMA
from tt.validate.families import ComparatorError
from tt.validate.resample import DailyResampler, FamilyResampler

START = datetime(2020, 6, 29, tzinfo=UTC)
DAY = timedelta(days=1)
OHLC = ("open", "high", "low", "close")
TIMESTAMPS = ("bar_start", "bar_end", "label_date", "available_at")


def _bars(prices: list[tuple[float, float, float, float]], days: int = 1) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "series_id": "BTC.spot.bitstamp",
                "timeframe": "1d" if days == 1 else "1w",
                "bar_start": START + i * days * DAY,
                "bar_end": START + (i + 1) * days * DAY,
                "label_date": (START + i * days * DAY).date(),
                **dict(zip(OHLC, row, strict=True)),
                "volume": 10.0,
                "available_at": START + (i + 1) * days * DAY + timedelta(minutes=5),
                "quality": "ok",
            }
            for i, row in enumerate(prices)
        ],
        schema=BARS_SCHEMA,
    )


def _shuffled(window: pl.DataFrame, prior_close: float, indices: Sequence[int]) -> NDArray:
    """Chain the window's OHLC ratios in another order, as plain arithmetic."""
    rows = window.select(OHLC).rows()
    previous = [prior_close, *(row[3] for row in rows)]
    out, last = [], prior_close
    for i in indices:
        out.append([last * price / previous[i] for price in rows[i]])
        last = out[-1][3]
    return np.array(out)


def test_block_draw_anchors_first_bar_without_prior_history() -> None:
    daily = _bars([(close, close, close, close) for close in (100.0, 110.0, 99.0, 108.9)])
    resampler = DailyResampler(daily, prior_close=None)
    # Close ratios after the first bar are 1.1, 0.9 and 1.1.
    assert resampler.closes(np.array([1, 2, 0])) == pytest.approx([100, 90, 99, 108.9])
    assert resampler.closes(np.arange(3)) == pytest.approx(daily["close"].to_list())


def test_block_draw_uses_prior_close_and_samples_every_day() -> None:
    daily = _bars([(60.0, 60.0, 60.0, 60.0), (75.0, 75.0, 75.0, 75.0)])
    resampler = DailyResampler(daily, prior_close=50)
    assert resampler.closes(np.array([1, 0])) == pytest.approx([62.5, 75])


def test_flipped_days_mirror_around_the_average_move() -> None:
    daily = _bars(
        [(98.0, 101.0, 97.0, 100.0), (101.0, 112.0, 98.0, 110.0), (109.0, 111.0, 98.0, 99.0)]
    )
    resampler = DailyResampler(daily, prior_close=None)
    # Close ratios are 1.1 and 0.9, so a flipped ratio x becomes 0.99 / x.
    first = resampler.flipped(np.array([True, False]))
    np.testing.assert_allclose(first[0], [98, 101, 97, 100])
    np.testing.assert_allclose(first[1], [99 / 1.01, 99 / 0.98, 99 / 1.12, 90])
    np.testing.assert_allclose(first[2], np.array([109, 111, 98, 99]) * 90 / 110)
    both = resampler.flipped(np.array([True, True]))
    assert both[:, 3] == pytest.approx([100, 90, 99])
    np.testing.assert_allclose(
        resampler.flipped(np.array([False, False])), daily.select(OHLC).to_numpy()
    )


def test_flips_keep_bars_valid_and_every_day_in_place() -> None:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(rng.normal(0, 0.03, 200).cumsum())
    daily = _bars([(c, c * 1.02, c * 0.97, c) for c in closes.tolist()])
    resampler = DailyResampler(daily, prior_close=100)
    draws = list(resampler.flips(50, np.random.default_rng(1)))
    assert 0.45 < np.mean(draws) < 0.55
    moves = np.log(closes / np.r_[100, closes[:-1]])
    for flip in draws:
        path = resampler.flipped(flip)
        assert np.all((path[:, 1] >= path[:, 3]) & (path[:, 2] <= path[:, 3]))
        drawn = np.log(path[:, 3] / np.r_[100, path[:-1, 3]])
        np.testing.assert_allclose(abs(drawn - moves.mean()), abs(moves - moves.mean()))


def test_weekly_resample_keeps_days_before_window_and_calendar() -> None:
    daily = _bars(
        [(98.0, 105.0, 95.0, 100.0)] * 3
        + [(100.0, 120.0, 90.0, 110.0)]
        + [(110.0, 110.0, 100.0, 100.0)]
        + [(100.0, 101.0, 99.0, 100.0)] * 16
    )
    weekly = _bars(
        [(98.0, 120.0, 90.0, 100.0), (100.0, 101.0, 99.0, 100.0), (100.0, 101.0, 99.0, 100.0)],
        days=7,
    )
    # Swap the two nonflat days from the first week into the starts of weeks two and three.
    indices = np.arange(18)
    indices[[0, 4, 1, 11]] = [4, 0, 11, 1]
    history, window = daily.head(3), daily.slice(3)
    family = FamilyResampler(weekly, history, window)
    rebuilt = family.bars(_shuffled(window, 100, indices.tolist()))

    np.testing.assert_allclose(
        rebuilt.select(OHLC).to_numpy(),
        [[98, 105, 95, 100], [100, 120, 90, 110], [110, 110, 99, 100]],
    )
    assert rebuilt["volume"].null_count() == 3
    assert family.real_bars["volume"].null_count() == 3
    for draw in (rebuilt, family.bars(_shuffled(window, 100, range(18))), family.real_bars):
        assert_frame_equal(draw.select(TIMESTAMPS), weekly.select(TIMESTAMPS))
    assert_frame_equal(
        family.bars(_shuffled(window, 100, range(18))).select(OHLC), weekly.select(OHLC)
    )

    bad_weekly = weekly.with_columns(pl.col("high") + 0.01)
    with pytest.raises(ComparatorError, match="daily"):
        FamilyResampler(bad_weekly, history, window)


def test_family_bar_without_daily_bars_is_refused() -> None:
    daily = _bars([(100.0, 101.0, 99.0, 100.0)] * 21)
    weekly = _bars([(100.0, 101.0, 99.0, 100.0)] * 3, days=7)
    without_week_two = pl.concat([daily.head(7), daily.tail(7)])
    with pytest.raises(ComparatorError, match="no daily"):
        FamilyResampler(weekly, daily.head(0), without_week_two)


def test_weekly_resample_with_holidays_and_session_hours() -> None:
    # Two New York style weeks: 13:30 to 20:00, no weekend, and a holiday on the first Friday.
    rows = [(100.0, 101.0 + i, 99.0 - i, 100.0) for i in range(12)]
    sessions = [0, 1, 2, 3, 7, 8, 9, 10, 11]
    hours = [
        pl.col("bar_start") + timedelta(hours=13.5),
        pl.col("bar_end") - timedelta(hours=4),
    ]
    daily = _bars(rows).with_columns(hours).filter(pl.col("label_date").dt.weekday() <= 5)
    daily = daily.filter(pl.col("label_date") != (START + 4 * DAY).date())
    assert daily.height == len(sessions)
    weekly = pl.DataFrame(
        [
            {
                **daily.row(first, named=True),
                "timeframe": "1w",
                "bar_end": daily["bar_end"][last],
                "available_at": daily["available_at"][last],
                "high": daily["high"][first : last + 1].max(),
                "low": daily["low"][first : last + 1].min(),
            }
            for first, last in ((0, 3), (4, 8))
        ],
        schema=BARS_SCHEMA,
    )
    window = daily.slice(2)
    family = FamilyResampler(weekly, daily.head(2), window)
    # Window days are sessions 2, 3 | 7 to 11. Reversing them puts 11 and 10 in the first week.
    rebuilt = family.bars(_shuffled(window, 100, range(6, -1, -1)))
    np.testing.assert_allclose(
        rebuilt.select(OHLC).to_numpy(), [[100, 112, 88, 100], [100, 110, 90, 100]]
    )


def test_window_without_daily_bars_changes_nothing() -> None:
    daily = _bars([(100.0, 101.0, 99.0, 100.0)] * 14)
    weekly = _bars([(100.0, 101.0, 99.0, 100.0)] * 2, days=7)
    family = FamilyResampler(weekly, daily, daily.head(0))
    assert_frame_equal(family.bars(np.empty((0, 4))).select(OHLC), weekly.select(OHLC))
