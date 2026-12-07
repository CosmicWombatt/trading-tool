from datetime import UTC, date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from tt.config import BarCalendar, Instrument, Series, Session
from tt.sources.registry import get_parser
from tt.store.curate import ParsedRaw, curate_bars

FIXTURES = Path(__file__).parent / "fixtures/handchecked"
GOOD_FRIDAY = date(2024, 3, 29)
EASTER_MONDAY = date(2024, 4, 1)
METALS_WEEK = date(2024, 3, 25)
NEW_YORK = ZoneInfo("America/New_York")


@pytest.mark.parametrize(
    ("symbol", "fixture", "price_type", "session", "holidays", "week", "expected"),
    [
        (
            "GLD",
            "yahoo_GLD_2024-03-18_3w.json",
            "tradable",
            Session(NEW_YORK, time(9, 30), time(16)),
            {GOOD_FRIDAY},
            METALS_WEEK,
            {
                "bar_start": datetime(2024, 3, 25, 13, 30, tzinfo=UTC),
                "bar_end": datetime(2024, 3, 28, 20, tzinfo=UTC),
                "open": 201.19000244140625,
                "high": 206.0500030517578,
                "low": 200.97000122070312,
                "close": 205.72000122070312,
                "volume": 25023000,
                "available_at": datetime(2024, 3, 28, 20, 30, tzinfo=UTC),
            },
        ),
        (
            "GC=F",
            "yahoo_GC_2024-03-18_3w.json",
            "futures",
            Session(NEW_YORK, time(18), time(17)),
            {GOOD_FRIDAY},
            METALS_WEEK,
            {
                "bar_start": datetime(2024, 3, 24, 22, tzinfo=UTC),
                "bar_end": datetime(2024, 3, 28, 21, tzinfo=UTC),
                "open": 2166.60009765625,
                "high": 2234.10009765625,
                "low": 2164.39990234375,
                "close": 2217.39990234375,
                "volume": 695431,
                "available_at": datetime(2024, 3, 28, 21, 30, tzinfo=UTC),
            },
        ),
        (
            "^AXJO",
            "yahoo_AXJO_2024-03-18_3w.json",
            "benchmark",
            Session(ZoneInfo("Australia/Sydney"), time(10), time(16, 15)),
            {GOOD_FRIDAY, EASTER_MONDAY},
            EASTER_MONDAY,
            {
                "bar_start": datetime(2024, 4, 1, 23, tzinfo=UTC),
                "bar_end": datetime(2024, 4, 5, 5, 15, tzinfo=UTC),
                "open": 7896.89990234375,
                "high": 7910.5,
                "low": 7741.5,
                "close": 7773.2998046875,
                "volume": 2324000,
                "available_at": datetime(2024, 4, 5, 5, 45, tzinfo=UTC),
            },
        ),
    ],
)
def test_handchecked_holiday_week(
    symbol: str,
    fixture: str,
    price_type: str,
    session: Session,
    holidays: set[date],
    week: date,
    expected: dict[str, datetime | float],
) -> None:
    series = Series(
        id=f"{symbol}.{price_type}.yahoo",
        instrument=symbol,
        type=price_type,
        source="yahoo",
        symbol=symbol,
        price="close",
        ccy="AUD" if symbol == "^AXJO" else "USD",
        units=symbol,
        calendar=symbol,
        session=session,
        weekend="keep",
    )
    instrument = Instrument(
        id=symbol,
        calendar=series.calendar,
        session=session,
        timeframes=("1d", "1w"),
        history_start=None,
        series={series.id: series},
        cross_check=(),
        fill_series=series.id,
    )
    calendar = BarCalendar(frozenset(holidays), frozenset(range(5)))
    raw = get_parser("yahoo")((FIXTURES / fixture).read_bytes())
    curated = curate_bars(
        series,
        instrument,
        calendar,
        delay_minutes=30,
        raw=[ParsedRaw(datetime(2024, 4, 10, tzinfo=UTC), fixture, raw)],
    )

    weekly = curated.filter(timeframe="1w", label_date=week)
    assert weekly.height == 1
    assert weekly.row(0, named=True) == {
        "series_id": series.id,
        "timeframe": "1w",
        "label_date": week,
        "quality": "ok",
        **expected,
    }
    daily = curated.filter(timeframe="1d")
    assert daily.filter(pl.col("label_date").is_in(holidays)).is_empty()
