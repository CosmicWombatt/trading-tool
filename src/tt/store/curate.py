"""Curate native bars from parsed daily candles."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

import polars as pl

from tt.config import Instrument, NativeBars, Series
from tt.sources.base import DAILY_BARS_SCHEMA

BARS_SCHEMA = pl.Schema(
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


@dataclass(frozen=True)
class ParsedRaw:
    fetched_at: datetime
    name: str
    bars: pl.DataFrame


def _completed_daily(
    raw: Sequence[ParsedRaw], history_start: date | None, delay_minutes: int
) -> pl.DataFrame:
    completed = []
    for payload in sorted(raw, key=lambda item: (item.fetched_at, item.name)):
        daily = (
            payload.bars.select(DAILY_BARS_SCHEMA.names())
            .with_columns(bar_start=pl.col("bar_start").cast(pl.Datetime("us", "UTC")))
            .with_columns(bar_end=pl.col("bar_start") + pl.duration(days=1))
        )
        completed.append(daily.filter(pl.col("bar_end") <= payload.fetched_at))

    daily = (
        pl.concat(completed)
        .unique("bar_start", keep="last")
        .sort("bar_start")
        .with_columns(
            label_date=pl.col("bar_start").dt.date(),
            available_at=pl.col("bar_end") + pl.duration(minutes=delay_minutes),
            quality=pl.lit("ok"),
        )
    )
    if history_start is not None:
        daily = daily.filter(pl.col("label_date") >= history_start)
    return daily


def _aggregate(daily: pl.DataFrame, timeframe: str, holidays: frozenset[date]) -> pl.DataFrame:
    period = "1mo" if timeframe == "1M" else timeframe
    periods = (
        daily.group_by(pl.col("bar_start").dt.truncate(period))
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.col("label_date").alias("observed_dates"),
        )
        .with_columns(
            bar_end=pl.col("bar_start").dt.offset_by(period),
            label_date=pl.col("bar_start").dt.date(),
        )
        .sort("bar_end")
    )

    # The first daily close at or after the period boundary proves that it ended.
    evidence = daily.select(pl.col("bar_end").set_sorted(), "available_at")
    completed = periods.join_asof(evidence, on="bar_end", strategy="forward").filter(
        pl.col("available_at").is_not_null()
    )

    period_dates = pl.date_ranges("label_date", pl.col("bar_end").dt.date(), closed="left")
    holiday_dates = pl.lit(sorted(holidays), dtype=pl.List(pl.Date))
    expected_dates = period_dates.list.set_difference(holiday_dates)
    missing_dates = expected_dates.list.set_difference(pl.col("observed_dates"))
    return completed.with_columns(
        quality=pl.when(missing_dates.list.len() > 0).then(pl.lit("low")).otherwise(pl.lit("ok"))
    )


def curate_bars(
    series: Series,
    instrument: Instrument,
    holidays: frozenset[date],
    delay_minutes: int,
    raw: Sequence[ParsedRaw],
) -> pl.DataFrame:
    """Build completed native bars for one series without accessing the store."""
    if instrument.native_bars != NativeBars(timezone="UTC", day_start="00:00", week_start="monday"):
        raise NotImplementedError("Only UTC midnight bars with a Monday week start are supported")
    for payload in raw:
        if payload.fetched_at.utcoffset() is None:
            raise ValueError(f"{payload.name}: fetched_at must be timezone-aware")
        starts = payload.bars["bar_start"].dt.convert_time_zone("UTC")
        if (starts != starts.dt.truncate("1d")).any():
            raise ValueError(f"{payload.name}: bar_start must be at 00:00:00 UTC")
        if starts.is_duplicated().any():
            raise ValueError(f"{payload.name}: payload contains duplicate bar_start values")
    if not raw:
        return pl.DataFrame(schema=BARS_SCHEMA)

    daily = _completed_daily(raw, instrument.history_start, delay_minutes)
    bars = []
    for timeframe in ("1d", "1w", "1M"):
        if timeframe in instrument.timeframes:
            frame = daily if timeframe == "1d" else _aggregate(daily, timeframe, holidays)
            bars.append(
                frame.with_columns(series_id=pl.lit(series.id), timeframe=pl.lit(timeframe)).select(
                    BARS_SCHEMA.names()
                )
            )
    return pl.concat(bars) if bars else pl.DataFrame(schema=BARS_SCHEMA)
