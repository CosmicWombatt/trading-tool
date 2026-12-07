"""Configured metals and ASX 200 series: hand-checked weeks and single_source reporting."""

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from test_handchecked_metals import CASES as HANDCHECKED_CASES

from tt.config import Config, Session, load_config
from tt.quality.checks import run_checks
from tt.sources.registry import get_parser
from tt.store.curate import ParsedRaw, curate_bars

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures/handchecked"
SOURCES = Path(__file__).parent / "fixtures/sources"
FETCHED = datetime(2024, 4, 10, tzinfo=UTC)
CASES = {
    "XAU.tradable.GLD": "yahoo_GLD_2024-03-18_3w.json",
    "XAU.futures.GC": "yahoo_GC_2024-03-18_3w.json",
    "XAG.tradable.SLV": "yahoo_GLD_2024-03-18_3w.json",  # any NYSE ETF payload will do
    "ASX200.spot.yahoo": "yahoo_AXJO_2024-03-18_3w.json",
}


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(REPO)


def _curate(config: Config, series_id: str) -> pl.DataFrame:
    instrument = config.instruments[series_id.split(".")[0]]
    series = instrument.series[series_id]
    raw = get_parser("yahoo")((FIXTURES / CASES[series_id]).read_bytes())
    return curate_bars(
        series,
        instrument,
        config.bar_calendar(series.calendar),
        config.curation.bar_delay_minutes[series.source],
        [ParsedRaw(FETCHED, CASES[series_id], raw)],
    )


def test_gold_silver_asx200_are_single_source(config: Config) -> None:
    for instrument in ("XAU", "XAG", "ASX200"):
        assert config.instruments[instrument].cross_check == ()
    bars = pl.concat([_curate(config, series_id) for series_id in CASES])
    report = run_checks(bars, config, FETCHED)

    assert not [pair for pair in report.cross_checks if {pair.left, pair.right} & set(CASES)]
    daily = report.bars.filter(pl.col("timeframe") == "1d")
    assert set(daily["series_id"]) == set(CASES)
    assert set(daily["quality"]) == {"single_source"}


HANDCHECKED_SERIES = {
    "GLD": "XAU.tradable.GLD",
    "GC=F": "XAU.futures.GC",
    "^AXJO": "ASX200.spot.yahoo",
}


@pytest.mark.parametrize(
    ("symbol", "fixture", "price_type", "session", "holidays", "week", "expected"),
    HANDCHECKED_CASES,
)
def test_configured_series_reproduce_handchecked_week(
    config: Config,
    symbol: str,
    fixture: str,
    price_type: str,
    session: Session,
    holidays: set[date],
    week: date,
    expected: dict[str, datetime | float],
) -> None:
    series_id = HANDCHECKED_SERIES[symbol]
    series = config.instruments[series_id.split(".")[0]].series[series_id]
    assert series.session == session
    calendar = config.bar_calendar(series.calendar)
    curated = _curate(config, series_id)

    weekly = curated.filter(timeframe="1w", label_date=week)
    assert weekly.height == 1
    bar_end = expected["bar_end"]
    assert isinstance(bar_end, datetime)
    assert weekly.row(0, named=True) == {
        "series_id": series_id,
        "timeframe": "1w",
        "label_date": week,
        "quality": "ok",
        **expected,
        "available_at": bar_end + timedelta(minutes=60),
    }
    days = {week + timedelta(days=offset) for offset in range(5)}
    trading = {day for day in days if day not in calendar.holidays}
    assert trading == days - holidays
    daily = curated.filter(pl.col("timeframe") == "1d", pl.col("label_date").is_in(days))
    assert set(daily["label_date"]) == trading


SETTINGS = {
    "XAU.spot.dukascopy": ("metals_spot", "UTC", time(0), None, "fold"),
    "XAG.spot.dukascopy": ("metals_spot", "UTC", time(0), None, "fold"),
    "XAU.tradable.GLD": ("nyse", "America/New_York", time(9, 30), time(16), "keep"),
    "XAU.tradable.IAU": ("nyse", "America/New_York", time(9, 30), time(16), "keep"),
    "XAG.tradable.SLV": ("nyse", "America/New_York", time(9, 30), time(16), "keep"),
    "XAU.futures.GC": ("nyse", "America/New_York", time(18), time(17), "keep"),
    "XAG.futures.SI": ("nyse", "America/New_York", time(18), time(17), "keep"),
    "ASX200.spot.yahoo": ("asx", "Australia/Sydney", time(10), time(16, 15), "keep"),
    "ASX200.tradable.STW": ("asx", "Australia/Sydney", time(10), time(16, 15), "keep"),
}


def test_new_series_settings(config: Config) -> None:
    configured = {
        series_id
        for instrument in ("XAU", "XAG", "ASX200")
        for series_id in config.instruments[instrument].series
    }
    assert configured == set(SETTINGS)
    for series_id, (calendar, timezone, start, end, weekend) in SETTINGS.items():
        series = config.instruments[series_id.split(".")[0]].series[series_id]
        assert series.calendar == calendar, series_id
        assert series.session.timezone == ZoneInfo(timezone), series_id
        assert (series.session.open, series.session.close) == (start, end), series_id
        assert series.weekend == weekend, series_id


def test_dukascopy_good_friday_week(config: Config) -> None:
    # Good Friday 2025-04-18 had no spot trading; the Sunday 04-13 candle folds into Monday.
    instrument = config.instruments["XAU"]
    series = instrument.series["XAU.spot.dukascopy"]
    name = "20260101T000000000000Z.XAUUSD.2025.day.bi5"
    raw = get_parser("dukascopy")((SOURCES / "dukascopy_XAUUSD_2025_day.bi5").read_bytes(), name)
    candles = {row["bar_start"].date(): row for row in raw.iter_rows(named=True)}
    curated = curate_bars(
        series,
        instrument,
        config.bar_calendar(series.calendar),
        config.curation.bar_delay_minutes[series.source],
        [ParsedRaw(datetime(2026, 1, 1, tzinfo=UTC), name, raw)],
    )

    daily = curated.filter(
        pl.col("timeframe") == "1d",
        pl.col("label_date").is_between(date(2025, 4, 12), date(2025, 4, 20)),
    )
    assert daily["label_date"].to_list() == [date(2025, 4, day) for day in (14, 15, 16, 17)]
    assert daily.row(0, named=True)["open"] == candles[date(2025, 4, 13)]["open"]
    (weekly,) = curated.filter(timeframe="1w", label_date=date(2025, 4, 14)).iter_rows(named=True)
    assert weekly["quality"] == "ok"
    assert weekly["open"] == candles[date(2025, 4, 13)]["open"]
    assert weekly["close"] == candles[date(2025, 4, 17)]["close"]
    assert weekly["bar_start"] == datetime(2025, 4, 13, tzinfo=UTC)
    assert weekly["bar_end"] == datetime(2025, 4, 18, tzinfo=UTC)  # Friday is a holiday
    assert weekly["available_at"] == datetime(2025, 4, 18, 0, 15, tzinfo=UTC)
