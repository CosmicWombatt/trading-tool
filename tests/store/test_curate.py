from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from tt.config import Instrument, load_config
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
    return curate_bars(instrument.series[SERIES_ID], instrument, holidays, DELAY_MINUTES, raw)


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
    [(_utc(2024, 3, 14, hour=12), 13, 13), (_utc(2024, 3, 15), 14, 14)],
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

    assert _bar(_timeframe(bars, "1w"), holiday)["quality"] == "ok"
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


@pytest.mark.parametrize(
    "overrides",
    [{"week_start": "sunday"}, {"timezone": "America/New_York"}, {"day_start": "01:00"}],
)
def test_unsupported_native_bars(btc: Instrument, overrides: dict[str, str]) -> None:
    instrument = replace(btc, native_bars=replace(btc.native_bars, **overrides))

    with pytest.raises(NotImplementedError):
        _curate(instrument)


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
