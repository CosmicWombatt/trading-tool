"""Daily price paths and case selection shared by the claim-type comparators."""

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from typing import Protocol

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tt.access import DataAccess
from tt.engine.fills import fill_indices

type _FloatVector = NDArray[np.float64]
type _BoolVector = Sequence[bool] | NDArray[np.bool_]


class OutcomeError(ValueError):
    """Invalid data or settings for measuring an outcome."""


@dataclass(frozen=True)
class Prices:
    """Daily paths and family-timeframe timestamps within the guarded outcome window."""

    series_id: str
    timeframe: str
    start: datetime
    until: datetime
    daily_end: list[datetime]
    high: _FloatVector
    low: _FloatVector
    close: _FloatVector
    bar_end: list[datetime]
    decided_at: list[datetime]


def _ordered_times(bars: pl.DataFrame, column: str) -> list[datetime]:
    times = bars[column].to_list()
    if any(time is None for time in times) or any(a >= b for a, b in pairwise(times)):
        raise OutcomeError(f"{column} must be strictly increasing")
    return times


def _price_column(bars: pl.DataFrame, column: str) -> _FloatVector:
    values = np.asarray(bars[column].to_numpy(), dtype=np.float64)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise OutcomeError(f"{column} must be finite and above 0")
    return values


def _ohlc(bars: pl.DataFrame) -> tuple[_FloatVector, _FloatVector, _FloatVector]:
    high = _price_column(bars, "high")
    low = _price_column(bars, "low")
    close = _price_column(bars, "close")
    if np.any((high < close) | (low > close)):
        raise OutcomeError("close must lie between low and high")
    return high, low, close


def load_prices(
    access: DataAccess,
    series_id: str,
    timeframe: str,
    start: datetime,
    until: datetime,
    *,
    allow_empty: bool = False,
) -> Prices:
    """Read and validate daily and horizon bars for (start, until]."""
    daily = access.outcome_bars(series_id, "1d", start, until)
    family = daily if timeframe == "1d" else access.outcome_bars(series_id, timeframe, start, until)
    if not allow_empty and (daily.is_empty() or family.is_empty()):
        raise OutcomeError(f"{series_id}: daily and {timeframe} outcome bars are required")
    daily_end = _ordered_times(daily, "bar_end")
    daily_available = _ordered_times(daily, "available_at")
    high, low, close = _ohlc(daily)
    bar_end, decided_at = daily_end, daily_available
    if timeframe != "1d":
        bar_end = _ordered_times(family, "bar_end")
        decided_at = _ordered_times(family, "available_at")
        _ohlc(family)
    return Prices(
        series_id=series_id,
        timeframe=timeframe,
        start=start.astimezone(UTC),
        until=until.astimezone(UTC),
        daily_end=daily_end,
        high=high,
        low=low,
        close=close,
        bar_end=bar_end,
        decided_at=decided_at,
    )


def entry_indices(
    prices: Prices, decisions: Sequence[datetime], delay: timedelta
) -> list[int | None]:
    """Return the daily fill close for each decision, in input order."""
    return fill_indices(prices.daily_end, decisions, prices.until, delay)


def pool_entries(prices: Prices, delay: timedelta) -> list[tuple[datetime, int]]:
    """Return pool decisions and fills in time order within one price segment."""
    if not prices.daily_end:
        return []
    cutoff = prices.daily_end[-1] - delay
    decisions = [time for time in prices.decided_at if prices.start < time < cutoff]
    return [
        (decision, entry)
        for decision, entry in zip(decisions, entry_indices(prices, decisions, delay), strict=True)
        if entry is not None
    ]


def deadline_index(prices: Prices, entry: int, max_bars: int) -> int | None:
    """Return the last daily index at or before the family-bar deadline."""
    if max_bars < 1:
        raise OutcomeError("max_bars must be at least 1")
    first = bisect_right(prices.bar_end, prices.daily_end[entry])
    deadline = first + max_bars - 1
    if deadline >= len(prices.bar_end):
        return None
    end = bisect_right(prices.daily_end, prices.bar_end[deadline]) - 1
    if end <= entry:
        raise OutcomeError("no daily close after entry by the deadline")
    return end


def forward_return(prices: Prices, entry: int, end: int) -> float:
    """Return the fractional change from the entry close to the end close."""
    return float(prices.close[end] / prices.close[entry] - 1)


def max_drawdown(prices: Prices, entry: int, end: int) -> float:
    """Return the largest fractional fall from a running closing peak."""
    closes = prices.close[entry : end + 1]
    peaks = np.maximum.accumulate(closes)
    return float(np.max((peaks - closes) / peaks))


def first_touch(target_hit: _BoolVector, stopped: _BoolVector) -> tuple[bool, int | None]:
    """Find the first touch, giving the stop priority on ties."""
    target = np.asarray(target_hit, dtype=bool)
    stop = np.asarray(stopped, dtype=bool)
    if target.ndim != 1 or target.shape != stop.shape:
        raise OutcomeError("target and stop must be 1-D arrays of equal length")
    touched = np.flatnonzero(target | stop)
    if not touched.size:
        return False, None
    first = int(touched[0])
    return not stop[first], first


def target_before_invalidation(
    prices: Prices, entry: int, end: int, target: float, invalidation: float
) -> tuple[bool, int]:
    """Return the hit and resolving daily index for a case entered at the close."""
    close = prices.close[entry]
    if not (invalidation < close < target or target < close < invalidation):
        raise OutcomeError("target and invalidation must straddle the entry close")
    return target_before_invalidation_ratios(
        prices, entry, end, target / close, invalidation / close, target > close
    )


def ratio_touches(
    prices: Prices, entry: int, end: int, ratio: float, up: bool
) -> NDArray[np.bool_]:
    """Test inclusive daily touches after entry at a distance expressed as a ratio."""
    path = prices.high if up else prices.low
    relative = path[entry + 1 : end + 1] / prices.close[entry]
    return relative >= ratio if up else relative <= ratio


def target_before_invalidation_ratios(
    prices: Prices, entry: int, end: int, target: float, invalidation: float, up: bool
) -> tuple[bool, int]:
    hit, touch = first_touch(
        ratio_touches(prices, entry, end, target, up),
        ratio_touches(prices, entry, end, invalidation, not up),
    )
    return hit, end if touch is None else entry + 1 + touch


class _Case(Protocol):
    @property
    def end(self) -> datetime: ...


def select_cases[T: _Case](
    decisions: Sequence[datetime], evaluate: Callable[[int], T | str], *, allow_ties: bool = False
) -> tuple[list[T], dict[str, int]]:
    """Keep cases greedily in time order and count the drops by reason."""
    if any(a > b or (a == b and not allow_ties) for a, b in pairwise(decisions)):
        raise OutcomeError("decisions must be strictly increasing")
    counts = dict(used=0, unfinished=0, overlapping=0, not_enterable=0, no_match=0)
    kept: list[T] = []
    for position, decision in enumerate(decisions):
        if kept and decision < kept[-1].end:
            counts["overlapping"] += 1
            continue
        case = evaluate(position)
        if isinstance(case, str):
            if case not in ("unfinished", "not_enterable", "no_match"):
                raise OutcomeError(f"unknown drop reason: {case!r}")
            counts[case] += 1
            continue
        kept.append(case)
        counts["used"] += 1
    return kept, counts
