"""Check which inputs were due and present at a forward signal time."""

from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta
from functools import partial
from math import isfinite

import polars as pl

from tt.access import DataAccess
from tt.calendar import ONE_DAY, check_coverage, session_bounds
from tt.config import BarCalendar, Config, Series
from tt.signals import SignalSpec

type CompletenessCheck = Callable[[datetime], list[str]]


def _daily_gaps(
    signal_at: datetime,
    *,
    series: Series,
    calendar: BarCalendar,
    delay: timedelta,
    lookback: timedelta,
    published: dict[date, datetime],
) -> list[str]:
    first_due = signal_at - lookback
    zone = series.session.timezone
    # A midnight close can belong to the previous local trading date.
    first_label = (first_due - delay).astimezone(zone).date() - ONE_DAY
    last_label = (signal_at - delay).astimezone(zone).date()
    gaps = []
    for offset in range((last_label - first_label).days + 1):
        label = first_label + offset * ONE_DAY
        _, end = session_bounds(label, series.session)
        if not first_due < end + delay <= signal_at:
            continue
        check_coverage(label, calendar.first, calendar.through)
        if not calendar.expects(label):
            continue
        available_at = published.get(label)
        if available_at is None or available_at > signal_at:
            gaps.append(f"{series.id}: missing daily bar for {label}")
    return gaps


def _coinmetrics_gaps(
    signal_at: datetime,
    *,
    series_id: str,
    delay: timedelta,
    fields: Mapping[str, str],
    publications: dict[date, list[tuple[str, datetime, float | None]]],
) -> list[str]:
    # Curation counts the configured lag from UTC midnight at the end of the period.
    newest_day = (signal_at - delay).date() - ONE_DAY
    visible = {
        field: value
        for field, available_at, value in publications.get(newest_day, [])
        if available_at <= signal_at
    }
    missing = [
        field for field in fields if (value := visible.get(field)) is None or not isfinite(value)
    ]
    if missing:
        return [f"{series_id}: missing values for {newest_day} ({', '.join(missing)})"]
    return []


def input_checks(
    access: DataAccess, config: Config, spec: SignalSpec, visible: Mapping[str, pl.DataFrame]
) -> list[CompletenessCheck]:
    """Prepare checks for the declared inputs using data from the same pinned snapshot."""
    price_series = {
        name: series
        for instrument in config.instruments.values()
        for name, series in instrument.series.items()
    }
    checks = []
    for name in spec.inputs:
        if (series := price_series.get(name)) is not None:
            daily = visible[name] if spec.timeframe == "1d" else access.bars(name, "1d")
            checks.append(
                partial(
                    _daily_gaps,
                    series=series,
                    calendar=config.bar_calendar(series.calendar),
                    delay=timedelta(minutes=config.curation.bar_delay_minutes[series.source]),
                    lookback=timedelta(days=35 if spec.timeframe == "1M" else 7),
                    published=dict(daily.select("label_date", "available_at").iter_rows()),
                )
            )
            continue

        observation = config.observations[name]
        if observation.source != "coinmetrics":
            raise ValueError(f"{name}: {observation.source} has no completeness rule")
        releases = config.curation.releases
        if releases is None or releases.coinmetrics_delay_hours is None:
            raise ValueError(f"{name}: Coin Metrics release delay is not configured")
        publications: dict[date, list[tuple[str, datetime, float | None]]] = {}
        observations = visible[name].sort("available_at", "vintage")
        for day, field, available_at, value in observations.select(
            "period_date", "field", "available_at", "value"
        ).iter_rows():
            publications.setdefault(day, []).append((field, available_at, value))
        checks.append(
            partial(
                _coinmetrics_gaps,
                series_id=name,
                delay=timedelta(hours=releases.coinmetrics_delay_hours),
                fields=observation.fields,
                publications=publications,
            )
        )
    return checks
