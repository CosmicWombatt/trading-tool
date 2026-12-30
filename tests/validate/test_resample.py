from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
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


def test_daily_resample_anchors_first_bar_without_prior_history() -> None:
    daily = _bars(
        [
            (98.0, 101.0, 97.0, 100.0),
            (101.0, 112.0, 98.0, 110.0),
            (109.0, 111.0, 98.0, 99.0),
            (100.0, 109.0, 98.0, 108.9),
        ]
    )
    resampler = DailyResampler(daily, prior_close=None)
    sampled = resampler.prices(np.array([1, 2, 0]))

    assert sampled[:, 3] == pytest.approx([100, 90, 99, 108.9])
    assert sampled[0] == pytest.approx([98, 101, 97, 100])
    assert sampled[-1] == pytest.approx([99.99, 110.88, 97.02, 108.9])
    np.testing.assert_allclose(resampler.prices(np.arange(3)), daily.select(OHLC).to_numpy())


def test_daily_resample_uses_prior_close_and_samples_every_day() -> None:
    daily = _bars([(51.0, 62.0, 49.0, 60.0), (63.0, 76.0, 57.0, 75.0)])
    resampler = DailyResampler(daily, prior_close=50)
    sampled = resampler.prices(np.array([1, 0]))

    np.testing.assert_allclose(sampled, [[52.5, 190 / 3, 47.5, 62.5], [63.75, 77.5, 61.25, 75]])
    np.testing.assert_allclose(resampler.prices(np.arange(2)), daily.select(OHLC).to_numpy())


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
    daily_resampler = DailyResampler(window, prior_close=100)
    family = FamilyResampler(weekly, history, window)
    rebuilt = family.bars(daily_resampler.prices(indices))

    np.testing.assert_allclose(
        rebuilt.select(OHLC).to_numpy(),
        [[98, 105, 95, 100], [100, 120, 90, 110], [110, 110, 99, 100]],
    )
    assert rebuilt["volume"].null_count() == 3
    assert family.real_bars["volume"].null_count() == 3
    for draw in (rebuilt, family.bars(daily_resampler.prices(np.arange(18))), family.real_bars):
        assert_frame_equal(draw.select(TIMESTAMPS), weekly.select(TIMESTAMPS))
    assert_frame_equal(
        family.bars(daily_resampler.prices(np.arange(18))).select(OHLC), weekly.select(OHLC)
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
    resampler = DailyResampler(window, prior_close=100)
    family = FamilyResampler(weekly, daily.head(2), window)
    # Window days are sessions 2, 3 | 7 to 11. Reversing them puts 11 and 10 in the first week.
    rebuilt = family.bars(resampler.prices(np.arange(7)[::-1]))
    np.testing.assert_allclose(
        rebuilt.select(OHLC).to_numpy(), [[100, 112, 88, 100], [100, 110, 90, 100]]
    )


def test_window_without_daily_bars_changes_nothing() -> None:
    daily = _bars([(100.0, 101.0, 99.0, 100.0)] * 14)
    weekly = _bars([(100.0, 101.0, 99.0, 100.0)] * 2, days=7)
    family = FamilyResampler(weekly, daily, daily.head(0))
    assert_frame_equal(family.bars(np.empty((0, 4))).select(OHLC), weekly.select(OHLC))
