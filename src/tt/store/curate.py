"""Curate native bars and observation vintages from parsed payloads."""

from calendar import monthrange
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import groupby
from operator import itemgetter

import polars as pl

from tt.calendar import (
    ONE_DAY,
    cftc_available_at,
    check_coverage,
    check_session_stamp,
    fred_available_at,
    session_bounds,
    trading_date,
    worldbank_release,
)
from tt.config import BarCalendar, Config, Instrument, ObservationSeries, Releases, Series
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
    """Parsed rows whose source timestamps identify the local trading date."""

    fetched_at: datetime
    name: str
    bars: pl.DataFrame


def _ohlcv() -> tuple[pl.Expr, ...]:
    return (
        pl.col("open").first(),
        pl.col("high").max(),
        pl.col("low").min(),
        pl.col("close").last(),
        pl.col("volume").sum(),
    )


def _fold_non_sessions(daily: pl.DataFrame, calendar: BarCalendar) -> pl.DataFrame:
    receiving_date = pl.Series(
        "label_date",
        [day if calendar.expects(day) else None for day in daily["label_date"]],
        dtype=pl.Date,
    ).fill_null(strategy="backward")
    return (
        daily.with_columns(receiving_date)
        .filter(pl.col("label_date").is_not_null())
        .group_by("label_date", maintain_order=True)
        .agg(pl.col("bar_start").first(), pl.col("bar_end").last(), *_ohlcv())
    )


def _completed_daily(
    raw: Sequence[ParsedRaw],
    series: Series,
    calendar: BarCalendar,
    history_start: date | None,
    delay_minutes: int,
) -> pl.DataFrame:
    session = series.session
    midnight_to_midnight = session.open == time.min and session.close is None
    for payload in raw:
        if payload.fetched_at.utcoffset() is None:
            raise ValueError(f"{payload.name}: fetched_at must be timezone-aware")
    completed = []
    for payload in sorted(raw, key=lambda item: (item.fetched_at, item.name)):
        source_starts = payload.bars["bar_start"].dt.convert_time_zone("UTC")
        dates, opens, closes = [], [], []
        for stamp in source_starts:
            day = trading_date(stamp, session)
            check_coverage(day, calendar.first, calendar.through)
            try:
                start, end = check_session_stamp(stamp, day, session)
            except ValueError as error:
                raise ValueError(f"{payload.name}: {error}") from error
            dates.append(day)
            opens.append(start)
            closes.append(end)
        labels = pl.Series("label_date", dates, dtype=pl.Date)
        bar_starts = pl.Series("bar_start", opens, dtype=BARS_SCHEMA["bar_start"])
        # Python datetimes truncate nanoseconds, so check exact midnight at the source precision.
        if midnight_to_midnight and (source_starts != bar_starts.cast(source_starts.dtype)).any():
            raise ValueError(
                f"{payload.name}: bar_start must be at 00:00:00 {session.timezone.key}"
            )
        if labels.is_duplicated().any():
            detail = (
                "duplicate bar_start values" if midnight_to_midnight else "duplicate label_date"
            )
            raise ValueError(f"{payload.name}: payload contains {detail}")
        daily = payload.bars.select(DAILY_BARS_SCHEMA.names()).with_columns(
            bar_starts,
            labels,
            pl.Series("bar_end", closes, dtype=BARS_SCHEMA["bar_end"]),
        )
        # A bar counts only once its available_at has passed: until then the vendor's close may
        # still be provisional (ARCHITECTURE.md §4.5).
        delay = timedelta(minutes=delay_minutes)
        completed.append(daily.filter(pl.col("bar_end") + delay <= payload.fetched_at))

    daily = pl.concat(completed).unique("label_date", keep="last").sort("label_date")
    if series.weekend == "fold":
        daily = _fold_non_sessions(daily, calendar)
    if history_start is not None:
        daily = daily.filter(pl.col("label_date") >= history_start)
    return daily.with_columns(
        available_at=pl.col("bar_end") + pl.duration(minutes=delay_minutes),
        quality=pl.lit("ok"),
    )


def _aggregate(
    daily: pl.DataFrame, timeframe: str, series: Series, calendar: BarCalendar
) -> pl.DataFrame:
    period = "1mo" if timeframe == "1M" else timeframe
    periods = daily.group_by(period_start=pl.col("label_date").dt.truncate(period)).agg(
        *_ohlcv(),
        pl.col("bar_start").min(),
        pl.col("bar_end").max(),
        pl.col("available_at").max().alias("included_available_at"),
        pl.col("label_date").alias("observed_dates"),
    )

    session = series.session
    starts, ends, qualities = [], [], []
    for label, observed_start, observed_end, observed_dates in periods.select(
        "period_start", "bar_start", "bar_end", "observed_dates"
    ).iter_rows():
        days = monthrange(label.year, label.month)[1] if timeframe == "1M" else 7
        dates = [label + offset * ONE_DAY for offset in range(days)]
        expected = [day for day in dates if calendar.expects(day)]
        if expected:
            scheduled_start, _ = session_bounds(expected[0], session)
            _, scheduled_end = session_bounds(expected[-1], session)
            observed_start = min(scheduled_start, observed_start)
            observed_end = max(scheduled_end, observed_end)
        starts.append(observed_start)
        ends.append(observed_end)
        qualities.append("ok" if set(expected).issubset(observed_dates) else "low")

    periods = periods.with_columns(
        pl.Series("bar_start", starts, dtype=BARS_SCHEMA["bar_start"]),
        pl.Series("bar_end", ends, dtype=BARS_SCHEMA["bar_end"]),
        pl.Series("quality", qualities, dtype=pl.String),
        pl.col("period_start").alias("label_date"),
    ).sort("bar_end")

    # The first daily close at or after the period boundary proves that it ended.
    evidence = daily.select("bar_end", evidence_available_at="available_at").sort("bar_end")
    return (
        periods.join_asof(evidence, on="bar_end", strategy="forward")
        .filter(pl.col("evidence_available_at").is_not_null())
        .with_columns(
            available_at=pl.max_horizontal("evidence_available_at", "included_available_at")
        )
    )


def curate_bars(
    series: Series,
    instrument: Instrument,
    calendar: BarCalendar,
    delay_minutes: int,
    raw: Sequence[ParsedRaw],
) -> pl.DataFrame:
    """Build completed native bars for one series without accessing the store."""
    if not raw:
        return pl.DataFrame(schema=BARS_SCHEMA)

    daily = _completed_daily(raw, series, calendar, instrument.history_start, delay_minutes)
    bars = []
    for timeframe in ("1d", "1w", "1M"):
        if timeframe in instrument.timeframes:
            frame = daily if timeframe == "1d" else _aggregate(daily, timeframe, series, calendar)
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


def _release_observations(
    series: ObservationSeries, config: Config, releases: Releases, raw: Sequence[ParsedRaw]
) -> tuple[list[_Observation], dict[str, object]]:
    dataset = series.dataset
    delay = None
    fields_map = series.fields
    worldbank = series.source == "worldbank"
    if series.source == "coinmetrics":
        if releases.coinmetrics_delay_hours is None:
            raise ValueError("Coin Metrics release delay is not configured")
        delay = timedelta(hours=releases.coinmetrics_delay_hours)
    elif worldbank:
        fields_map = {"value": series.symbol}
    elif dataset is None:
        raise ValueError("CFTC series requires a dataset")

    histories: dict[tuple[str, date], list[tuple[datetime, float]]] = {}
    release_times: dict[date, tuple[date, datetime, bool]] = {}
    worldbank_payloads: list[tuple[datetime, set[date]]] = []
    for payload in raw:
        fetched_at = payload.fetched_at.astimezone(UTC)
        observations = payload.bars
        periods: set[date] = set()
        local_fetch_date = None
        if worldbank:
            observations = observations.filter(pl.col("field") == series.symbol)
            local_fetch_date = fetched_at.astimezone(releases.timezone).date()
            worldbank_payloads.append((fetched_at, periods))
        # Parsers order rows by period and can include numeric fields outside the configured map.
        for period, report in groupby(observations.iter_rows(), key=itemgetter(0)):
            end = _period_end(period, series.frequency)
            if local_fetch_date is not None:
                if end >= local_fetch_date:
                    continue
                periods.add(period)
            if delay is not None:
                period_over = datetime.combine(end + ONE_DAY, time.min, UTC)
                if period_over > fetched_at:
                    continue
                available_at = period_over + delay
                release_times[period] = available_at.date(), available_at, True
            elif period not in release_times:
                if worldbank:
                    vintage, available_at = worldbank_release(end, config)
                    release_times[period] = vintage, available_at, True
                else:
                    assert dataset is not None
                    available_at, estimated = cftc_available_at(period, dataset, config)
                    vintage = available_at.astimezone(releases.timezone).date()
                    release_times[period] = vintage, available_at, estimated
            fields = {field: value for _, field, value, _ in report}
            for field, column in fields_map.items():
                if column in fields:
                    histories.setdefault((field, period), []).append((fetched_at, fields[column]))

    rows: list[_Observation] = []
    for (field, period), history in histories.items():
        end = _period_end(period, series.frequency)
        release_vintage, release_at, release_estimated = release_times[period]
        first_fetch, first_value = history[0]
        if worldbank and any(
            release_at <= fetched_at < first_fetch and period not in periods
            for fetched_at, periods in worldbank_payloads
        ):
            release_vintage, release_at, release_estimated = first_fetch.date(), first_fetch, False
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
        for field in fields_map
        if (field, period) not in histories
    ]
    if missing:
        notes["missing_fields"] = [[period.isoformat(), field] for period, field in sorted(missing)]
    return rows, notes


def curate_observations(
    series: ObservationSeries, config: Config, raw: Sequence[ParsedRaw]
) -> CuratedObservations:
    """Build the point-in-time vintages for one observation series."""
    if series.source not in ("fred", "cftc", "coinmetrics", "worldbank"):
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
        rows, notes = _release_observations(series, config, releases, ordered)

    quality = "single_source" if series.type in _PRICE_TYPES else "ok"
    frame = pl.DataFrame(
        [(series.id, *row, quality) for row in rows], schema=OBSERVATIONS_SCHEMA, orient="row"
    ).sort("series_id", "field", "period_date", "vintage")
    return CuratedObservations(frame, notes)
