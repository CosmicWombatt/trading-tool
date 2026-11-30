"""Curate native bars and observation vintages from parsed payloads."""

from calendar import monthrange
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import groupby
from operator import itemgetter

import polars as pl

from tt.calendar import cftc_available_at, fred_available_at
from tt.config import Config, Instrument, NativeBars, ObservationSeries, Releases, Series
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

OBSERVATIONS_SCHEMA = pl.Schema(
    {
        "series_id": pl.Utf8,
        "field": pl.Utf8,
        "period_date": pl.Date,
        "period_end": pl.Date,
        "vintage": pl.Date,
        "value": pl.Float64,
        "available_at": pl.Datetime("us", "UTC"),
        "estimated": pl.Boolean,
        "quality": pl.Utf8,
    }
)

_PRICE_TYPES = frozenset({"spot", "tradable", "benchmark", "futures"})

# Field, period date, period end, vintage, value, availability, estimated.
type _Observation = tuple[str, date, date, date, float | None, datetime, bool]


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


@dataclass(frozen=True)
class CuratedObservations:
    frame: pl.DataFrame
    notes: dict[str, object]


def _period_end(period: date, frequency: str) -> date:
    if frequency == "monthly":
        return period.replace(day=monthrange(period.year, period.month)[1])
    return period


def _fred_observations(
    series: ObservationSeries, releases: Releases, raw: Sequence[ParsedRaw]
) -> tuple[list[_Observation], dict[str, object]]:
    by_period: dict[tuple[str, date], dict[date, float | None]] = {}
    for payload in raw:
        for period, field, value, vintage in payload.bars.iter_rows():
            by_period.setdefault((field, period), {})[vintage] = value
    if not by_period:
        return [], {}

    first_seen = {key: min(vintages) for key, vintages in by_period.items()}
    first_vintage = min(first_seen.values())
    period_ends = {period: _period_end(period, series.frequency) for _, period in by_period}
    early_lag_days: int | None = 0
    if series.alfred:
        early_lag_days = max(
            (
                (seen - period_ends[period]).days
                for (field, period), seen in first_seen.items()
                if period >= first_vintage
                and (seen - first_vintage).days <= releases.fred_early_window_days
                and by_period[field, period][seen] is not None
            ),
            default=None,
        )

    rows: list[_Observation] = []
    for (field, period), vintages in by_period.items():
        end = period_ends[period]
        seen = first_seen[field, period]
        for value, repeats in groupby(sorted(vintages.items()), key=itemgetter(1)):
            vintage, _ = next(repeats)
            estimated = vintage == seen and (not series.alfred or period < first_vintage)
            release_date = vintage
            if estimated and early_lag_days is not None:
                release_date = min(seen, end + timedelta(days=early_lag_days))
            available_at = fred_available_at(series.id, release_date, releases)
            # ALFRED dates some rows before their own period ends (VIXCLS holiday rows carry the
            # previous Friday's vintage); nothing is knowable before the period is over.
            period_over = datetime.combine(end + timedelta(days=1), time(), releases.timezone)
            if available_at < period_over:
                available_at, estimated = period_over.astimezone(UTC), True
            rows.append((field, period, end, vintage, value, available_at, estimated))

    notes: dict[str, object] = {
        "first_vintage": first_vintage.isoformat(),
        "early_lag_days": early_lag_days,
    }
    if not series.alfred:
        notes["alfred"] = False
    return rows, notes


def _cftc_observations(
    series: ObservationSeries, config: Config, releases: Releases, raw: Sequence[ParsedRaw]
) -> tuple[list[_Observation], dict[str, object]]:
    dataset = series.dataset
    if dataset is None:
        raise ValueError("CFTC series requires a dataset")

    histories: dict[tuple[str, date], list[tuple[datetime, float]]] = {}
    release_times: dict[date, tuple[datetime, bool]] = {}
    for payload in raw:
        fetched_at = payload.fetched_at.astimezone(UTC)
        # The parser orders rows by position date and includes numeric columns outside our map.
        for period, report in groupby(payload.bars.iter_rows(), key=itemgetter(0)):
            fields = {field: value for _, field, value, _ in report}
            if period not in release_times:
                release_times[period] = cftc_available_at(period, dataset, config)
            for field, column in series.fields.items():
                if column in fields:
                    histories.setdefault((field, period), []).append((fetched_at, fields[column]))

    rows: list[_Observation] = []
    for (field, period), history in histories.items():
        end = _period_end(period, series.frequency)
        release_at, release_estimated = release_times[period]
        release_vintage = release_at.astimezone(releases.timezone).date()
        _, first_value = history[0]
        vintages = {release_vintage: (first_value, release_at, release_estimated)}
        corrections = {
            max(fetched_at.date(), release_vintage + timedelta(days=1)): (fetched_at, value)
            for fetched_at, value in history[1:]
        }
        for vintage, (fetched_at, value) in corrections.items():
            vintages[vintage] = (
                value,
                max(release_at, fetched_at),
                release_estimated and release_at >= fetched_at,
            )
        for value, repeats in groupby(sorted(vintages.items()), key=lambda item: item[1][0]):
            vintage, (_, available_at, estimated) = next(repeats)
            rows.append((field, period, end, vintage, value, available_at, estimated))

    notes: dict[str, object] = {}
    missing = [
        (period, field)
        for period in release_times
        for field in series.fields
        if (field, period) not in histories
    ]
    if missing:
        notes["missing_fields"] = [[period.isoformat(), field] for period, field in sorted(missing)]
    return rows, notes


def curate_observations(
    series: ObservationSeries, config: Config, raw: Sequence[ParsedRaw]
) -> CuratedObservations:
    """Build the point-in-time vintages for one observation series."""
    if series.source not in ("fred", "cftc"):
        raise ValueError(f"Unsupported observation source: {series.source!r}")
    if not raw:
        return CuratedObservations(pl.DataFrame(schema=OBSERVATIONS_SCHEMA), {})

    releases = config.curation.releases
    if releases is None:
        raise ValueError("Observation releases are not configured")
    for payload in raw:
        if payload.fetched_at.utcoffset() is None:
            raise ValueError(f"{payload.name}: fetched_at must be timezone-aware")
    ordered = sorted(raw, key=lambda payload: (payload.fetched_at.astimezone(UTC), payload.name))
    if series.source == "fred":
        rows, notes = _fred_observations(series, releases, ordered)
    else:
        rows, notes = _cftc_observations(series, config, releases, ordered)

    quality = "single_source" if series.type in _PRICE_TYPES else "ok"
    frame = pl.DataFrame(
        [(series.id, *row, quality) for row in rows], schema=OBSERVATIONS_SCHEMA, orient="row"
    ).sort("series_id", "field", "period_date", "vintage")
    return CuratedObservations(frame, notes)
