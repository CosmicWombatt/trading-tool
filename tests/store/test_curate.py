from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copytree
from unittest.mock import Mock

import polars as pl
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from tt.config import BarCalendar, Config, Instrument, load_config
from tt.sources.base import DAILY_BARS_SCHEMA, DailyBar
from tt.sources.bitstamp import BitstampAdapter
from tt.sources.http import HttpClient
from tt.store.curate import ParsedRaw, curate_bars

REPO = Path(__file__).parents[2]
BITSTAMP_FIXTURE = REPO / "tests/fixtures/sources/bitstamp_2024-03-01_14d.json"
SERIES_ID = "BTC.spot.bitstamp"
FETCHED_AT = datetime(2026, 11, 30, tzinfo=UTC)
ONE_DAY = timedelta(days=1)
DELAY_MINUTES = 5


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


@pytest.fixture(scope="module")
def btc() -> Instrument:
    return load_config(REPO).instruments["BTC"]


@pytest.fixture(scope="module")
def bitstamp_raw() -> ParsedRaw:
    adapter = BitstampAdapter(Mock(spec=HttpClient), lambda: FETCHED_AT)
    bars = adapter.parse(BITSTAMP_FIXTURE.read_bytes())
    return ParsedRaw(FETCHED_AT, BITSTAMP_FIXTURE.name, bars)


@pytest.fixture(scope="module")
def synthetic_raw() -> ParsedRaw:
    rows: list[DailyBar] = [
        (_utc(2024, 1, 1) + i * ONE_DAY, 100 + i, 200 + i, 50 + i, 101 + i, 1.0) for i in range(33)
    ]
    bars = pl.DataFrame(rows, schema=DAILY_BARS_SCHEMA, orient="row")
    return ParsedRaw(FETCHED_AT, "synthetic.json", bars)


def _curate(
    instrument: Instrument, *raw: ParsedRaw, holidays: frozenset[date] = frozenset()
) -> pl.DataFrame:
    calendar = BarCalendar(holidays, frozenset(range(7)))
    return curate_bars(instrument.series[SERIES_ID], instrument, calendar, DELAY_MINUTES, raw)


def _timeframe(bars: pl.DataFrame, timeframe: str) -> pl.DataFrame:
    return bars.filter(pl.col("timeframe") == timeframe)


def _bar(bars: pl.DataFrame, start: datetime) -> dict[str, object]:
    return bars.filter(pl.col("bar_start") == start).row(0, named=True)


def test_bitstamp_daily_weekend(btc: Instrument, bitstamp_raw: ParsedRaw) -> None:
    daily = _timeframe(_curate(btc, bitstamp_raw), "1d")

    assert daily.height == 14
    saturday = _bar(daily, _utc(2024, 3, 9))
    assert saturday["bar_start"] == _utc(2024, 3, 9)
    assert saturday["bar_end"] == _utc(2024, 3, 10)
    assert saturday["label_date"] == date(2024, 3, 9)
    assert saturday["available_at"] == _utc(2024, 3, 10, minute=5)
    assert saturday["close"] == 68463.0
    sunday = _bar(daily, _utc(2024, 3, 10))
    assert sunday["bar_end"] == _utc(2024, 3, 11)
    assert sunday["available_at"] == _utc(2024, 3, 11, minute=5)
    assert sunday["close"] == 69026.0
    assert daily["quality"].to_list() == ["ok"] * 14


def test_bitstamp_weekly_weekend(btc: Instrument, bitstamp_raw: ParsedRaw) -> None:
    bars = _curate(btc, bitstamp_raw)
    weekly = _timeframe(bars, "1w")

    assert weekly.rows(named=True) == [
        {
            "series_id": SERIES_ID,
            "timeframe": "1w",
            "bar_start": _utc(2024, 2, 26),
            "bar_end": _utc(2024, 3, 4),
            "label_date": date(2024, 2, 26),
            "open": 61161.0,
            "high": 63265.0,
            "low": 60801.0,
            "close": 63142.0,
            "volume": pytest.approx(4215.2607839, rel=1e-12),
            "available_at": _utc(2024, 3, 4, minute=5),
            "quality": "low",
        },
        {
            "series_id": SERIES_ID,
            "timeframe": "1w",
            "bar_start": _utc(2024, 3, 4),
            "bar_end": _utc(2024, 3, 11),
            "label_date": date(2024, 3, 4),
            "open": 63140.0,
            "high": 70184.0,
            "low": 59313.0,
            "close": 69026.0,
            "volume": pytest.approx(26671.21268654, rel=1e-12),
            "available_at": _utc(2024, 3, 11, minute=5),
            "quality": "ok",
        },
    ]
    assert _timeframe(bars, "1M").is_empty()


@pytest.mark.parametrize(
    ("fetched_at", "count", "last_day"),
    [
        (_utc(2024, 3, 14, hour=12), 13, 13),
        # The 14 March bar ends at midnight and is available 5 minutes later (bitstamp delay).
        (_utc(2024, 3, 15, 0, 4), 13, 13),
        (_utc(2024, 3, 15, 0, 5), 14, 14),
    ],
)
def test_drop_unfinished_daily_bars(
    btc: Instrument, bitstamp_raw: ParsedRaw, fetched_at: datetime, count: int, last_day: int
) -> None:
    daily = _timeframe(_curate(btc, replace(bitstamp_raw, fetched_at=fetched_at)), "1d")

    assert daily.height == count
    assert daily["bar_start"][-1] == _utc(2024, 3, last_day)


def test_newest_fetch_wins(btc: Instrument, bitstamp_raw: ParsedRaw) -> None:
    older = replace(bitstamp_raw, fetched_at=_utc(2024, 3, 14, hour=12), name="z.json")
    correction = bitstamp_raw.bars.filter(pl.col("bar_start") >= _utc(2024, 3, 13)).with_columns(
        close=pl.when(pl.col("bar_start") == _utc(2024, 3, 13))
        .then(73000.0)
        .otherwise(pl.col("close"))
    )
    newer = ParsedRaw(_utc(2024, 3, 20), "a.json", correction)

    bars = _curate(btc, older, newer)
    daily = _timeframe(bars, "1d")

    assert _bar(daily, _utc(2024, 3, 13))["close"] == 73000.0
    assert _bar(daily, _utc(2024, 3, 14))["close"] == 71371.0
    assert _bar(daily, _utc(2024, 3, 12))["close"] == 71473.0
    assert_frame_equal(bars, _curate(btc, newer, older), check_exact=True)


def test_greater_raw_name_breaks_fetch_time_tie(btc: Instrument, bitstamp_raw: ParsedRaw) -> None:
    first = replace(bitstamp_raw, name="a.json")
    last = replace(first, name="z.json", bars=first.bars.with_columns(close=pl.lit(75000.0)))

    bars = _curate(btc, last, first)

    assert _timeframe(bars, "1d")["close"].to_list() == [75000.0] * 14
    assert_frame_equal(bars, _curate(btc, first, last), check_exact=True)


def test_history_start_cuts_daily_and_weekly(btc: Instrument, bitstamp_raw: ParsedRaw) -> None:
    bars = _curate(replace(btc, history_start=date(2024, 3, 5)), bitstamp_raw)
    daily = _timeframe(bars, "1d")
    weekly = _timeframe(bars, "1w")

    assert daily["bar_start"][0] == _utc(2024, 3, 5)
    assert weekly["bar_start"].to_list() == [_utc(2024, 3, 4)]
    week = weekly.row(0, named=True)
    assert week["open"] == 68359.0
    assert week["high"] == 70184.0
    assert week["low"] == 59313.0
    assert week["volume"] == pytest.approx(22247.97658503, rel=1e-12)
    assert week["quality"] == "low"


def test_monthly_rollup(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    monthly = _timeframe(_curate(btc, synthetic_raw), "1M")

    assert monthly.rows(named=True) == [
        {
            "series_id": SERIES_ID,
            "timeframe": "1M",
            "bar_start": _utc(2024, 1, 1),
            "bar_end": _utc(2024, 2, 1),
            "label_date": date(2024, 1, 1),
            "open": 100.0,
            "high": 230.0,
            "low": 50.0,
            "close": 131.0,
            "volume": 31.0,
            "available_at": _utc(2024, 2, 1, minute=5),
            "quality": "ok",
        }
    ]


def test_weekly_rollup(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    weekly = _timeframe(_curate(btc, synthetic_raw), "1w")

    assert weekly["bar_start"].to_list() == [_utc(2024, 1, day) for day in (1, 8, 15, 22)]
    first_week = weekly.row(0, named=True)
    assert first_week["open"] == 100.0
    assert first_week["high"] == 206.0
    assert first_week["low"] == 50.0
    assert first_week["close"] == 107.0
    assert first_week["volume"] == 7.0


def test_missing_day_lowers_quality(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    missing = _utc(2024, 1, 15)
    raw = replace(synthetic_raw, bars=synthetic_raw.bars.filter(pl.col("bar_start") != missing))

    bars = _curate(btc, raw)
    week = _bar(_timeframe(bars, "1w"), missing)
    month = _bar(_timeframe(bars, "1M"), _utc(2024, 1, 1))

    assert _timeframe(bars, "1d").filter(pl.col("bar_start") == missing).is_empty()
    assert (week["quality"], week["volume"]) == ("low", 6.0)
    assert (month["quality"], month["volume"]) == ("low", 30.0)


def test_missing_sunday_delays_weekly_bar(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    bars = synthetic_raw.bars.filter(pl.col("bar_start") != _utc(2024, 1, 28))
    weekly = _timeframe(_curate(btc, replace(synthetic_raw, bars=bars)), "1w")
    week = _bar(weekly, _utc(2024, 1, 22))

    assert week["close"] == 127.0
    assert week["available_at"] == _utc(2024, 1, 30, minute=5)
    assert week["quality"] == "low"


def test_holiday_does_not_lower_quality(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    holiday = _utc(2024, 1, 15)
    raw = replace(synthetic_raw, bars=synthetic_raw.bars.filter(pl.col("bar_start") != holiday))

    bars = _curate(btc, raw, holidays=frozenset({holiday.date()}))

    weekly = (
        _timeframe(bars, "1w").filter(pl.col("label_date") == holiday.date()).row(0, named=True)
    )
    assert weekly["quality"] == "ok"
    # A week whose Monday is a holiday starts at its first expected session.
    assert weekly["bar_start"] == _utc(2024, 1, 16)
    assert _bar(_timeframe(bars, "1M"), _utc(2024, 1, 1))["quality"] == "ok"


DAY_PRICES = st.tuples(
    st.floats(min_value=1, max_value=100_000),
    st.floats(min_value=1, max_value=100_000),
    st.floats(min_value=0, max_value=1000),
    st.floats(min_value=0.01, max_value=1),
    st.floats(min_value=0.01, max_value=1000),
)


@settings(max_examples=200, derandomize=True, deadline=None)
@given(
    days=st.lists(st.one_of(st.none(), DAY_PRICES), min_size=121, max_size=121),
    decision_time=st.datetimes(
        min_value=datetime(2024, 1, 1),
        max_value=datetime(2024, 4, 30, 23, 59, 59, 999999),
        timezones=st.just(UTC),
    ),
)
def test_no_lookahead(
    btc: Instrument,
    days: list[tuple[float, float, float, float, float] | None],
    decision_time: datetime,
) -> None:
    rows: list[DailyBar] = []
    for i, prices in enumerate(days):
        if prices is None:
            continue
        open_, close, high_offset, low_fraction, volume = prices
        high = max(open_, close) + high_offset
        low = min(open_, close) * low_fraction
        rows.append((_utc(2024, 1, 1) + i * ONE_DAY, open_, high, low, close, volume))
    full = pl.DataFrame(rows, schema=DAILY_BARS_SCHEMA, orient="row")
    truncated = full.filter(
        pl.col("bar_start") + pl.duration(days=1, minutes=DELAY_MINUTES) <= decision_time
    )
    as_of = pl.col("available_at") <= decision_time

    from_full = _curate(btc, ParsedRaw(FETCHED_AT, "full.json", full)).filter(as_of)
    from_truncated = _curate(btc, ParsedRaw(FETCHED_AT, "full.json", truncated))

    assert_frame_equal(from_full, from_truncated.filter(as_of), check_exact=True)
    assert_frame_equal(from_full, from_truncated, check_exact=True)


def test_deterministic_parquet(btc: Instrument, synthetic_raw: ParsedRaw, tmp_path: Path) -> None:
    first = _curate(btc, synthetic_raw)
    second = _curate(btc, synthetic_raw)
    assert_frame_equal(first, second, check_exact=True)

    first_path, second_path = tmp_path / "first.parquet", tmp_path / "second.parquet"
    first.write_parquet(first_path)
    second.write_parquet(second_path)
    assert first_path.read_bytes() == second_path.read_bytes()


def test_schema_and_timeframe_order(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    bars = _curate(replace(btc, timeframes=("1M", "1w", "1d")), synthetic_raw)
    expected_schema = pl.Schema(
        {
            "series_id": pl.Utf8,
            "timeframe": pl.Utf8,
            "bar_start": pl.Datetime("us", "UTC"),
            "bar_end": pl.Datetime("us", "UTC"),
            "label_date": pl.Date,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "available_at": pl.Datetime("us", "UTC"),
            "quality": pl.Utf8,
        }
    )

    assert bars.schema == expected_schema
    assert _curate(btc).schema == expected_schema
    assert bars["series_id"].to_list() == [SERIES_ID] * bars.height
    assert bars["timeframe"].to_list() == ["1d"] * 33 + ["1w"] * 4 + ["1M"]
    for timeframe in ("1d", "1w", "1M"):
        assert _timeframe(bars, timeframe)["bar_start"].is_sorted()


def test_only_requested_timeframes(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    bars = _curate(replace(btc, timeframes=("1M",)), synthetic_raw)

    assert bars["timeframe"].to_list() == ["1M"]


def test_holiday_bar_cannot_hide_missing_expected_date(
    btc: Instrument, synthetic_raw: ParsedRaw
) -> None:
    raw = replace(
        synthetic_raw,
        bars=synthetic_raw.bars.filter(pl.col("bar_start") != _utc(2024, 1, 10)),
    )

    bars = _curate(btc, raw, holidays=frozenset({date(2024, 1, 8)}))

    assert _bar(_timeframe(bars, "1d"), _utc(2024, 1, 8))["quality"] == "ok"
    assert _bar(_timeframe(bars, "1w"), _utc(2024, 1, 8))["quality"] == "low"
    assert _bar(_timeframe(bars, "1M"), _utc(2024, 1, 1))["quality"] == "low"


def test_naive_fetch_time_rejected(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    naive = replace(synthetic_raw, fetched_at=FETCHED_AT.replace(tzinfo=None))

    with pytest.raises(ValueError, match="fetched_at.*timezone-aware"):
        _curate(btc, synthetic_raw, naive)


@pytest.mark.parametrize(
    "offset",
    [timedelta(hours=1), timedelta(seconds=1), timedelta(microseconds=1)],
)
def test_non_midnight_bar_start_rejected(
    btc: Instrument, synthetic_raw: ParsedRaw, offset: timedelta
) -> None:
    raw = replace(
        synthetic_raw,
        bars=synthetic_raw.bars.with_columns(bar_start=pl.col("bar_start") + offset),
    )

    with pytest.raises(ValueError, match="bar_start.*00:00:00 UTC"):
        _curate(btc, raw)


def test_sub_microsecond_bar_start_rejected(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    raw = replace(
        synthetic_raw,
        bars=synthetic_raw.bars.with_columns(
            bar_start=pl.col("bar_start").cast(pl.Datetime("ns", "UTC"))
            + pl.duration(nanoseconds=1)
        ),
    )

    with pytest.raises(ValueError, match="bar_start.*00:00:00 UTC"):
        _curate(btc, raw)


def test_duplicate_bar_start_in_payload_rejected(btc: Instrument, synthetic_raw: ParsedRaw) -> None:
    raw = replace(synthetic_raw, bars=pl.concat([synthetic_raw.bars, synthetic_raw.bars.head(1)]))

    with pytest.raises(ValueError, match="duplicate bar_start"):
        _curate(btc, raw)


def test_millisecond_input_matches_microsecond_input(
    btc: Instrument, synthetic_raw: ParsedRaw
) -> None:
    milliseconds = replace(
        synthetic_raw,
        bars=synthetic_raw.bars.with_columns(
            bar_start=pl.col("bar_start").cast(pl.Datetime("ms", "UTC"))
        ),
    )

    assert_frame_equal(_curate(btc, milliseconds), _curate(btc, synthetic_raw), check_exact=True)


@pytest.fixture
def market_config(tmp_path: Path) -> Config:
    directory = tmp_path / "config"
    copytree(REPO / "config", directory)
    sessions = {
        "nyse": ("America/New_York", "09:30", "16:00"),
        "asx": ("Australia/Sydney", "10:00", "16:15"),
        "comex": ("America/New_York", "18:00", "17:00"),
        "metals": ("UTC", "00:00", "24:00"),
    }
    holidays = {
        "nyse": [date(2024, 3, 29)],
        "asx": [date(2024, 3, 29), date(2024, 4, 1)],
        "comex": [],
        "metals": [],
    }
    for market, dates in holidays.items():
        (directory / "calendars" / f"{market}.yaml").write_text(
            yaml.safe_dump({"holidays": dates}), encoding="utf-8"
        )
    # Different defaults make using the series' resolved session and calendar observable.
    series = {
        f"TEST.tradable.{market}": {
            "type": "tradable",
            "source": "test",
            "symbol": market,
            "price": "close",
            "ccy": "USD",
            "units": "shares",
            "calendar": market,
            "session": dict(zip(("timezone", "open", "close"), session, strict=True)),
            "weekend": "fold" if market == "metals" else "keep",
        }
        for market, session in sessions.items()
    }
    instruments = {
        "TEST": {
            "calendar": "24x7",
            "session": {"timezone": "UTC", "open": "00:00", "close": "24:00"},
            "timeframes": ["1d", "1w", "1M"],
            "series": series,
            "cross_check": [],
            "fill_series": "TEST.tradable.nyse",
        }
    }
    path = directory / "instruments.yaml"
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    content["instruments"] = instruments
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    path = directory / "settings.yaml"
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    content["costs_bps"] = dict.fromkeys(series, 0)
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return load_config(tmp_path)


MARKET_FETCH = _utc(2024, 4, 10)
NYSE_ROWS: list[DailyBar] = [
    (
        _utc(2024, 3, 25, 13, 30),
        201.19000244140625,
        201.9499969482422,
        200.97000122070312,
        200.99000549316406,
        4034800,
    ),
    (
        _utc(2024, 3, 26, 13, 30),
        202.64999389648438,
        202.75999450683594,
        201.07000732421875,
        201.63999938964844,
        5752700,
    ),
    (
        _utc(2024, 3, 27, 13, 30),
        202.32000732421875,
        203.22000122070312,
        202.32000732421875,
        203.10000610351562,
        6041000,
    ),
    (
        _utc(2024, 3, 28, 13, 30),
        204.5399932861328,
        206.0500030517578,
        203.8699951171875,
        205.72000122070312,
        9194500,
    ),
    (
        _utc(2024, 4, 1, 13, 30),
        208.67999267578125,
        208.72999572753906,
        206.2899932861328,
        207.82000732421875,
        13677100,
    ),
]
METALS_ROWS: list[DailyBar] = [
    (_utc(2024, 3, 22), 10, 12, 9, 11, 5),
    (_utc(2024, 3, 24), 11.5, 13, 11, 12, 1),
    (_utc(2024, 3, 25), 12, 14, 10.5, 13, 6),
    (_utc(2024, 3, 26), 13, 13.5, 12.5, 13.2, 4),
]
METALS_WEEK_ROWS: list[DailyBar] = [
    *METALS_ROWS,
    *((_utc(2024, 3, day), 13, 14, 12, 13, 1) for day in (27, 28, 29)),
]


def _market_raw(rows: list[DailyBar], fetched_at: datetime = MARKET_FETCH) -> ParsedRaw:
    return ParsedRaw(
        fetched_at, "market.json", pl.DataFrame(rows, schema=DAILY_BARS_SCHEMA, orient="row")
    )


def _market_bars(config: Config, market: str, *raw: ParsedRaw) -> pl.DataFrame:
    instrument = config.instruments["TEST"]
    series = instrument.series[f"TEST.tradable.{market}"]
    return curate_bars(series, instrument, config.bar_calendar(series.calendar), 30, raw)


def _labelled_bar(bars: pl.DataFrame, timeframe: str, label: date) -> dict[str, object]:
    return _timeframe(bars, timeframe).filter(pl.col("label_date") == label).row(0, named=True)


def test_nyse_holiday_week(market_config: Config) -> None:
    bars = _market_bars(market_config, "nyse", _market_raw(NYSE_ROWS))
    thursday = _labelled_bar(bars, "1d", date(2024, 3, 28))
    assert thursday["bar_start"] == _utc(2024, 3, 28, 13, 30)
    assert thursday["bar_end"] == _utc(2024, 3, 28, 20)
    assert thursday["available_at"] == _utc(2024, 3, 28, 20, 30)
    assert _labelled_bar(bars, "1w", date(2024, 3, 25)) == {
        "series_id": "TEST.tradable.nyse",
        "timeframe": "1w",
        "bar_start": _utc(2024, 3, 25, 13, 30),
        "bar_end": _utc(2024, 3, 28, 20),
        "label_date": date(2024, 3, 25),
        "open": 201.19000244140625,
        "high": 206.0500030517578,
        "low": 200.97000122070312,
        "close": 205.72000122070312,
        "volume": 25023000.0,
        "available_at": _utc(2024, 3, 28, 20, 30),
        "quality": "ok",
    }
    march = _labelled_bar(bars, "1M", date(2024, 3, 1))
    assert march["bar_start"] == _utc(2024, 3, 1, 14, 30)
    assert march["bar_end"] == _utc(2024, 3, 28, 20)
    assert march["available_at"] == _utc(2024, 3, 28, 20, 30)
    assert march["quality"] == "low"


def test_nyse_missing_friday_waits_for_monday(market_config: Config) -> None:
    config = replace(market_config, calendars={**market_config.calendars, "nyse": frozenset()})
    bars = _market_bars(config, "nyse", _market_raw(NYSE_ROWS))
    week = _labelled_bar(bars, "1w", date(2024, 3, 25))
    assert week["bar_end"] == _utc(2024, 3, 29, 20)
    assert week["available_at"] == _utc(2024, 4, 1, 20, 30)
    assert week["quality"] == "low"
    assert _timeframe(_market_bars(config, "nyse", _market_raw(NYSE_ROWS[:-1])), "1w").is_empty()


def test_nyse_unfinished_session_is_dropped(market_config: Config) -> None:
    bars = _market_bars(market_config, "nyse", _market_raw(NYSE_ROWS, _utc(2024, 3, 28, 19, 59)))
    assert _timeframe(bars, "1d")["label_date"].to_list() == [
        date(2024, 3, day) for day in (25, 26, 27)
    ]
    assert _timeframe(bars, "1w").is_empty()


def test_asx_uses_sydney_dates_and_dst(market_config: Config) -> None:
    stamps = [
        *(_utc(2024, 3, day, 23) for day in range(24, 28)),
        *(_utc(2024, 4, day, 23) for day in range(1, 5)),
        _utc(2024, 4, 8),
    ]
    bars = _market_bars(
        market_config, "asx", _market_raw([(stamp, 10, 12, 9, 11, 5) for stamp in stamps])
    )
    assert _timeframe(bars, "1d")["label_date"].to_list() == [
        *(date(2024, 3, day) for day in range(25, 29)),
        *(date(2024, 4, day) for day in range(2, 6)),
        date(2024, 4, 8),
    ]
    assert _labelled_bar(bars, "1w", date(2024, 3, 25))["bar_end"] == _utc(2024, 3, 28, 5, 15)
    april = _labelled_bar(bars, "1w", date(2024, 4, 1))
    assert (april["bar_start"], april["bar_end"], april["quality"]) == (
        _utc(2024, 4, 1, 23),
        _utc(2024, 4, 5, 5, 15),
        "ok",
    )
    after_dst = _labelled_bar(bars, "1d", date(2024, 4, 8))
    assert (after_dst["bar_start"], after_dst["bar_end"]) == (
        _utc(2024, 4, 8),
        _utc(2024, 4, 8, 6, 15),
    )
    assert _labelled_bar(bars, "1M", date(2024, 3, 1))["bar_end"] == _utc(2024, 3, 28, 5, 15)


def test_bar_kept_only_once_its_available_at_has_passed(market_config: Config) -> None:
    # Vendors publish the official close late (Yahoo's delayed ASX feed after the auction), so a
    # bar fetched between its close and close + delay may hold a provisional close.
    thursday = NYSE_ROWS[3]
    early = _market_bars(market_config, "nyse", _market_raw([thursday], _utc(2024, 3, 28, 20, 20)))
    assert _timeframe(early, "1d").is_empty()
    on_time = _market_bars(
        market_config, "nyse", _market_raw([thursday], _utc(2024, 3, 28, 20, 30))
    )
    assert _timeframe(on_time, "1d")["label_date"].to_list() == [date(2024, 3, 28)]


def test_comex_evening_stamp_belongs_to_next_session(market_config: Config) -> None:
    # 19:30 New York on Sunday is Monday's live session, not a finished Sunday bar.
    evening = (_utc(2024, 3, 24, 23, 30), 10, 12, 9, 11, 5)
    friday = (_utc(2024, 3, 22, 4), 10, 12, 9, 11, 5)
    early = _market_bars(market_config, "comex", _market_raw([friday, evening], _utc(2024, 3, 25)))
    assert _timeframe(early, "1d")["label_date"].to_list() == [date(2024, 3, 22)]
    week = _labelled_bar(early, "1w", date(2024, 3, 18))
    assert (week["bar_end"], week["close"]) == (_utc(2024, 3, 22, 21), 11)

    later = _market_bars(market_config, "comex", _market_raw([evening], _utc(2024, 3, 26)))
    monday = _labelled_bar(later, "1d", date(2024, 3, 25))
    assert (monday["bar_start"], monday["bar_end"]) == (
        _utc(2024, 3, 24, 22),
        _utc(2024, 3, 25, 21),
    )


@pytest.mark.parametrize(
    ("market", "stamp"),
    [
        ("nyse", _utc(2024, 3, 26, 0)),  # 20:00 New York, after the close plus one hour
        ("nyse", _utc(2024, 3, 25, 13, 29)),  # before the open
        ("asx", _utc(2024, 3, 25, 6, 16)),  # 17:16 Sydney
        ("comex", _utc(2024, 3, 25, 21, 30)),  # 17:30 in the COMEX break is allowed...
    ],
)
def test_source_stamp_must_fall_in_its_session(
    market_config: Config, market: str, stamp: datetime
) -> None:
    raw = _market_raw([(stamp, 10, 12, 9, 11, 5)])
    if market == "comex":
        bars = _market_bars(market_config, market, raw)
        assert _timeframe(bars, "1d")["label_date"].to_list() == [date(2024, 3, 25)]
        return
    with pytest.raises(ValueError, match="outside its session"):
        _market_bars(market_config, market, raw)


def test_late_stamp_within_an_hour_of_close_is_accepted(market_config: Config) -> None:
    # Yahoo stamps the newest ASX bar 16:25 Sydney, after the 16:15 close.
    bars = _market_bars(
        market_config, "asx", _market_raw([(_utc(2024, 3, 25, 5, 25), 10, 12, 9, 11, 5)])
    )
    assert _timeframe(bars, "1d")["label_date"].to_list() == [date(2024, 3, 25)]


@pytest.mark.parametrize("stamp", [_utc(2024, 3, 25, 4), _utc(2024, 3, 25, 13, 30)])
def test_comex_session_opens_the_previous_day(market_config: Config, stamp: datetime) -> None:
    bars = _market_bars(market_config, "comex", _market_raw([(stamp, 10, 12, 9, 11, 5)]))
    monday = _labelled_bar(bars, "1d", date(2024, 3, 25))
    assert (monday["bar_start"], monday["bar_end"], monday["available_at"]) == (
        _utc(2024, 3, 24, 22),
        _utc(2024, 3, 25, 21),
        _utc(2024, 3, 25, 21, 30),
    )


def test_metals_fold_sunday_into_monday(market_config: Config) -> None:
    bars = _market_bars(market_config, "metals", _market_raw(METALS_ROWS))
    assert _timeframe(bars, "1d")["label_date"].to_list() == [
        date(2024, 3, day) for day in (22, 25, 26)
    ]
    assert _labelled_bar(bars, "1d", date(2024, 3, 25)) == {
        "series_id": "TEST.tradable.metals",
        "timeframe": "1d",
        "bar_start": _utc(2024, 3, 24),
        "bar_end": _utc(2024, 3, 26),
        "label_date": date(2024, 3, 25),
        "open": 11.5,
        "high": 14.0,
        "low": 10.5,
        "close": 13.0,
        "volume": 7.0,
        "available_at": _utc(2024, 3, 26, 0, 30),
        "quality": "ok",
    }


def test_metals_hold_sunday_until_receiving_bar_completes(market_config: Config) -> None:
    bars = _market_bars(market_config, "metals", _market_raw(METALS_ROWS, _utc(2024, 3, 25, 12)))
    assert _timeframe(bars, "1d")["label_date"].to_list() == [date(2024, 3, 22)]


def test_metals_fold_weekday_holiday(market_config: Config) -> None:
    config = replace(
        market_config,
        calendars={**market_config.calendars, "metals": frozenset({date(2024, 3, 26)})},
    )
    rows = [*METALS_ROWS, (_utc(2024, 3, 27), 13.2, 15, 12, 14, 5)]
    daily = _timeframe(_market_bars(config, "metals", _market_raw(rows)), "1d")
    assert daily["label_date"].to_list() == [date(2024, 3, day) for day in (22, 25, 27)]
    assert daily.tail(1).select(
        "bar_start", "bar_end", "open", "high", "low", "close", "volume", "available_at"
    ).row(0) == (
        _utc(2024, 3, 26),
        _utc(2024, 3, 28),
        13.0,
        15.0,
        12.0,
        14.0,
        9.0,
        _utc(2024, 3, 28, 0, 30),
    )


def test_metals_folded_open_extends_weekly_bar(market_config: Config) -> None:
    bars = _market_bars(market_config, "metals", _market_raw(METALS_WEEK_ROWS))
    week = _labelled_bar(bars, "1w", date(2024, 3, 25))
    assert (week["bar_start"], week["bar_end"], week["available_at"], week["quality"]) == (
        _utc(2024, 3, 24),
        _utc(2024, 3, 30),
        _utc(2024, 3, 30, 0, 30),
        "ok",
    )


# COMEX rows stamped at each session's 18:00 New York open, the evening before their trading date.
COMEX_OPEN_ROWS: list[DailyBar] = [
    (_utc(2024, 3, day, 22), 10 + day, 12 + day, 9 + day, 11 + day, day) for day in range(24, 29)
]


@pytest.mark.parametrize(
    ("market", "rows", "until_close"),
    [
        ("nyse", NYSE_ROWS, timedelta(hours=6, minutes=30)),
        ("metals", METALS_WEEK_ROWS, ONE_DAY),
        ("comex", COMEX_OPEN_ROWS, timedelta(hours=23)),
    ],
)
def test_no_lookahead_session_bars(
    market_config: Config, market: str, rows: list[DailyBar], until_close: timedelta
) -> None:
    full = _market_bars(market_config, market, _market_raw(rows))
    for stamp, *_ in rows:
        close = stamp + until_close
        for offset in (-1, 1, 29, 30):
            decision_time = close + timedelta(minutes=offset)
            fetched = [row for row in rows if row[0] <= decision_time]
            as_of = pl.col("available_at") <= decision_time
            truncated = _market_bars(market_config, market, _market_raw(fetched, decision_time))
            assert_frame_equal(full.filter(as_of), truncated.filter(as_of), check_exact=True)


def test_duplicate_session_label_in_payload_rejected(market_config: Config) -> None:
    rows = [NYSE_ROWS[0], (_utc(2024, 3, 25, 15), *NYSE_ROWS[0][1:])]
    with pytest.raises(ValueError, match="duplicate.*label_date"):
        _market_bars(market_config, "nyse", _market_raw(rows))


@pytest.mark.parametrize(
    ("field", "bound", "match"),
    [
        ("calendar_through", date(2024, 3, 31), "2024-04-01.*through"),
        ("calendar_from", date(2024, 3, 26), "2024-03-25.*from"),
    ],
)
def test_out_of_calendar_coverage_rejected(
    market_config: Config, field: str, bound: date, match: str
) -> None:
    config = replace(market_config, **{field: {"nyse": bound}})
    with pytest.raises(ValueError, match=match):
        _market_bars(config, "nyse", _market_raw(NYSE_ROWS))
