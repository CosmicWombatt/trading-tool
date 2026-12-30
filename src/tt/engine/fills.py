"""Map decisions to daily closes in a simulation window."""

from bisect import bisect_right
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from itertools import pairwise

from tt.config import Series

MAX_FILL_WAIT = timedelta(days=7)


class FillError(ValueError):
    """A fill could not be determined from the supplied series or timestamps."""


def is_synthetic(series: Series) -> bool:
    """Return whether a close represents a synthetic fill."""
    if series.type == "tradable":
        return False
    if series.type == "spot":
        return series.price != "last_trade"
    if series.type == "benchmark":
        return True
    raise FillError(f"{series.id}: {series.type} series cannot be used for fills")


def _as_utc(value: datetime, name: str) -> datetime:
    if value.utcoffset() is None:
        raise FillError(f"{name} must be timezone-aware: {value.isoformat()}")
    return value.astimezone(UTC)


def fill_indices(
    bar_ends: Sequence[datetime], decisions: Sequence[datetime], until: datetime, delay: timedelta
) -> list[int | None]:
    """Return the first close index strictly after each delayed decision, in input order."""
    until = _as_utc(until, "until")
    if delay < timedelta():
        raise FillError("delay must be nonnegative")
    closes = [_as_utc(close, "bar_ends") for close in bar_ends]
    if any(first >= second for first, second in pairwise(closes)):
        raise FillError("bar_ends must be sorted and unique")
    if closes and closes[-1] > until:
        raise FillError("bar_ends must be at or before until")

    indices: list[int | None] = []
    for decision in decisions:
        decision_utc = _as_utc(decision, "decisions")
        if until - decision_utc <= delay:
            indices.append(None)
            continue
        eligible = decision_utc + delay
        index = bisect_right(closes, eligible)
        close = closes[index] if index < len(closes) else None
        wait = (until if close is None else close) - eligible
        if wait > MAX_FILL_WAIT:
            raise FillError(f"decision {decision.isoformat()}: no eligible close within 7 days")
        indices.append(index if close is not None else None)
    return indices
