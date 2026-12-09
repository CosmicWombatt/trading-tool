"""As-of validation and candle selection for chart replay."""

from datetime import UTC, date, datetime

import polars as pl


class HoldoutAsOfError(ValueError):
    """The chart's as-of time falls within the holdout."""


def _as_of_utc(as_of: datetime) -> datetime:
    if as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    return as_of.astimezone(UTC)


def check_as_of(as_of: datetime, holdout_start: date, holdout_end: date) -> None:
    """Validate the chart's as-of time against the inclusive UTC holdout dates."""
    as_of_date = _as_of_utc(as_of).date()
    if holdout_start <= as_of_date <= holdout_end:
        raise HoldoutAsOfError(f"as_of date {as_of_date} UTC is inside the holdout")


def default_as_of(bars: pl.DataFrame) -> datetime:
    """Return the most recent publication time in the chart's bars."""
    latest = None if bars.is_empty() else bars["available_at"].max()
    if not isinstance(latest, datetime):
        raise ValueError("default as_of requires a bar with an available_at datetime")
    return latest


def replay_window(bars: pl.DataFrame, as_of: datetime, step: int = 0) -> tuple[pl.DataFrame, int]:
    """Return the bars visible at the as-of time plus replay steps, and the hidden count."""
    cutoff = _as_of_utc(as_of)
    if step < 0:
        raise ValueError("step must be non-negative")
    if bars.is_empty():
        return bars, 0
    for column in ("series_id", "timeframe"):
        if bars[column].n_unique() > 1:
            raise ValueError(f"Replay requires a single {column}")

    ordered = bars.sort("bar_start", maintain_order=True)
    published = (ordered["available_at"] <= cutoff).fill_null(False)
    published_count = int(published.sum())
    if not published.head(published_count).all():
        raise ValueError("Bar publish order does not match bar_start order at as_of")
    if ordered["bar_start"].is_duplicated().any():
        raise ValueError("Replay bars contain a duplicate bar_start")
    if (ordered["available_at"] < ordered["bar_end"]).any():
        raise ValueError("A bar is published before it ends")

    visible_count = min(published_count + step, ordered.height)
    return ordered.head(visible_count), ordered.height - visible_count
