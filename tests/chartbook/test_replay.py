from datetime import UTC, date, datetime, timedelta, timezone

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tt.chartbook.replay import HoldoutAsOfError, check_as_of, default_as_of, replay_window
from tt.store.curate import BARS_SCHEMA

HOLDOUT_START = date(2022, 1, 1)
HOLDOUT_END = date(2025, 12, 31)


def _bars(start_days: list[int], timeframe: str, duration_days: int) -> pl.DataFrame:
    rows = []
    for day in start_days:
        start = datetime(2021, 12, day, tzinfo=UTC)
        end = start + timedelta(days=duration_days)
        rows.append(
            {
                "series_id": "BTC.spot.bitstamp",
                "timeframe": timeframe,
                "bar_start": start,
                "bar_end": end,
                "label_date": (end - timedelta(days=1)).date(),
                "open": 100.0,
                "high": 105.0,
                "low": 95.0,
                "close": 104.0,
                "volume": 10.0,
                "available_at": end + timedelta(minutes=5),
                "quality": "ok",
            }
        )
    return pl.DataFrame(rows, schema=BARS_SCHEMA)


@pytest.fixture
def daily() -> pl.DataFrame:
    return _bars([30, 27, 31, 29, 28], "1d", 1)


@pytest.mark.parametrize(
    ("as_of", "step", "visible_days", "hidden"),
    [
        (datetime(2021, 12, 29, 12, tzinfo=UTC), 0, [27, 28], 3),
        (datetime(2021, 12, 29, 0, 5, tzinfo=UTC), 0, [27, 28], 3),
        (datetime(2021, 12, 29, 0, 4, 59, tzinfo=UTC), 0, [27], 4),
        (datetime(2021, 12, 29, 12, tzinfo=UTC), 1, [27, 28, 29], 2),
        (datetime(2021, 12, 29, 12, tzinfo=UTC), 3, [27, 28, 29, 30, 31], 0),
        (datetime(2021, 12, 29, 12, tzinfo=UTC), 10, [27, 28, 29, 30, 31], 0),
        (datetime(2021, 12, 26, tzinfo=UTC), 0, [], 5),
        (datetime(2021, 12, 26, tzinfo=UTC), 2, [27, 28], 3),
    ],
)
def test_replay_window(
    daily: pl.DataFrame, as_of: datetime, step: int, visible_days: list[int], hidden: int
) -> None:
    visible, remaining = replay_window(daily, as_of, step)

    expected = daily.filter(pl.col("bar_start").dt.day().is_in(visible_days)).sort("bar_start")
    assert_frame_equal(visible, expected, check_exact=True)
    assert remaining == hidden


def test_replay_hides_unfinished_week() -> None:
    weekly = _bars([20, 13], "1w", 7)

    visible, hidden = replay_window(weekly, datetime(2021, 12, 23, tzinfo=UTC))

    assert_frame_equal(visible, weekly.tail(1), check_exact=True)
    assert hidden == 1


def test_replay_rejects_naive_as_of(daily: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="as_of"):
        replay_window(daily, datetime(2021, 12, 29, 12))


def test_replay_rejects_negative_step(daily: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="step"):
        replay_window(daily, datetime(2021, 12, 29, 12, tzinfo=UTC), step=-1)


@pytest.mark.parametrize(
    ("column", "value"), [("series_id", "BTC.spot.coinbase"), ("timeframe", "1w")]
)
def test_replay_rejects_mixed_bars(daily: pl.DataFrame, column: str, value: str) -> None:
    mixed = daily.with_columns(
        pl.when(pl.col("bar_start").dt.day() == 31)
        .then(pl.lit(value))
        .otherwise(pl.col(column))
        .alias(column)
    )

    with pytest.raises(ValueError, match=column):
        replay_window(mixed, datetime(2021, 12, 29, 12, tzinfo=UTC))


def test_replay_rejects_available_bars_with_a_gap(daily: pl.DataFrame) -> None:
    day = pl.col("bar_start").dt.day()
    available_at = pl.col("available_at")
    out_of_order = daily.with_columns(
        pl.when(day == 28)
        .then(available_at + pl.duration(days=1))
        .when(day == 29)
        .then(available_at - pl.duration(days=1))
        .otherwise(available_at)
        .alias("available_at")
    )

    with pytest.raises(ValueError, match="publish order"):
        replay_window(out_of_order, datetime(2021, 12, 29, 12, tzinfo=UTC))


def test_default_as_of_is_latest_availability(daily: pl.DataFrame) -> None:
    assert default_as_of(daily) == datetime(2022, 1, 1, 0, 5, tzinfo=UTC)


def test_default_as_of_requires_a_bar(daily: pl.DataFrame) -> None:
    with pytest.raises(ValueError):
        default_as_of(daily.clear())


@pytest.mark.parametrize(
    "as_of",
    [
        datetime(2021, 12, 31, 23, 59, 59, tzinfo=UTC),
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2022, 1, 1, 9, tzinfo=timezone(timedelta(hours=10))),
    ],
)
def test_check_as_of_accepts_dates_outside_holdout(as_of: datetime) -> None:
    check_as_of(as_of, HOLDOUT_START, HOLDOUT_END)


@pytest.mark.parametrize(
    "as_of",
    [
        datetime(2022, 1, 1, tzinfo=UTC),
        datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC),
        datetime(2021, 12, 31, 20, tzinfo=timezone(timedelta(hours=-5))),
    ],
)
def test_check_as_of_rejects_dates_inside_holdout(as_of: datetime) -> None:
    with pytest.raises(HoldoutAsOfError):
        check_as_of(as_of, HOLDOUT_START, HOLDOUT_END)


def test_check_as_of_rejects_naive_as_of() -> None:
    with pytest.raises(ValueError, match="as_of") as error:
        check_as_of(datetime(2022, 1, 1), HOLDOUT_START, HOLDOUT_END)

    assert not isinstance(error.value, HoldoutAsOfError)


def test_replay_rejects_duplicate_bar_start(daily: pl.DataFrame) -> None:
    duplicated = pl.concat([daily, daily.head(1)])

    with pytest.raises(ValueError, match="duplicate bar_start"):
        replay_window(duplicated, datetime(2021, 12, 29, 12, tzinfo=UTC))


def test_replay_rejects_bar_published_before_it_ends(daily: pl.DataFrame) -> None:
    early = daily.with_columns(pl.col("bar_end") + pl.duration(minutes=10))

    with pytest.raises(ValueError, match="before it ends"):
        replay_window(early, datetime(2021, 12, 29, 12, tzinfo=UTC))
