"""Score the forward record of saved primary scenario branches."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cache
from math import isfinite
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tt.access import DataAccess
from tt.chartbook.scenarios import Anchor, Branch, Invalidation, Scenario, Target
from tt.config import Config
from tt.registry.families import Family
from tt.validate.event import MIN_POOL_DATES, Cell, MatchedCase, matched_comparison
from tt.validate.families import ComparatorError, draw_count, outcome_series
from tt.validate.matching import match_states
from tt.validate.outcomes import (
    Prices,
    _ohlc,
    _ordered_times,
    entry_indices,
    first_touch,
    load_prices,
    pool_entries,
    ratio_touches,
    select_cases,
)
from tt.validate.result import Comparison

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class _Levels:
    invalidation: Invalidation
    up: bool
    target_prices: tuple[float, ...]
    stop_price: float


@dataclass(frozen=True)
class _StopBars:
    starts: list[datetime]
    ends: list[datetime]
    values: dict[str, FloatArray]

    @classmethod
    def load(cls, access: DataAccess, prices: Prices, timeframe: str) -> "_StopBars":
        bars = access.outcome_bars(prices.series_id, timeframe, prices.start, prices.until)
        high, low, close = _ohlc(bars)
        return cls(
            _ordered_times(bars, "bar_start"),
            _ordered_times(bars, "bar_end"),
            {"high": high, "low": low, "close": close},
        )


@dataclass(frozen=True)
class _Segment:
    prices: Prices
    stops: dict[str, _StopBars]


@dataclass(frozen=True)
class _Candidate:
    end: datetime
    outcome: float
    cell: Cell
    horizon: int
    target: float
    stop: float
    levels: _Levels


def _anchor_price(
    reference: Target | Invalidation, anchors: dict[str, Anchor], lower_edge: bool
) -> float:
    if reference.anchor_id is None:
        price = reference.price
    else:
        anchor = anchors[reference.anchor_id]
        price = anchor.price_2 if anchor.type == "zone" and not lower_edge else anchor.price_1
    if price is None or not isfinite(price) or price <= 0:
        raise ComparatorError("scenario levels must be finite and above 0")
    return price


def _scenario_levels(scenario: Scenario, branch: Branch) -> _Levels | Literal["unsupported"]:
    anchors = {anchor.anchor_id: anchor for anchor in scenario.anchors}
    references = (*branch.targets, branch.invalidation)
    for reference in references:
        if reference.anchor_id is None:
            continue
        anchor = anchors.get(reference.anchor_id)
        if anchor is None:
            raise ComparatorError(f"scenario references unknown anchor {reference.anchor_id!r}")
        if anchor.type in ("trendline", "window"):
            return "unsupported"

    rule = branch.invalidation
    if rule.timeframe not in ("1d", "1w", "1M"):
        raise ComparatorError(f"unsupported invalidation timeframe {rule.timeframe!r}")
    up = rule.op == "below"
    return _Levels(
        rule,
        up,
        tuple(_anchor_price(target, anchors, up) for target in branch.targets),
        _anchor_price(rule, anchors, up),
    )


def _hit(
    segment: _Segment, entry: int, end: int, target: float, stop: float, levels: _Levels
) -> tuple[bool, datetime | None]:
    prices = segment.prices
    rule = levels.invalidation
    bars = segment.stops[rule.timeframe]
    entry_close = prices.daily_end[entry]
    first = bisect_right(bars.ends, entry_close)
    if rule.field != "close":
        first = max(first, bisect_left(bars.starts, entry_close))
    last = bisect_right(bars.ends, prices.daily_end[end])
    relative = bars.values[rule.field][first:last] / prices.close[entry]
    breaches = np.flatnonzero(relative < stop if levels.up else relative > stop)

    stopped = np.zeros(end - entry, dtype=bool)
    if breaches.size:
        effective = bisect_left(prices.daily_end, bars.ends[first + int(breaches[0])], entry + 1)
        stopped[effective - entry - 1] = True

    hit, day = first_touch(ratio_touches(prices, entry, end, target, levels.up), stopped)
    return hit, None if day is None else prices.daily_end[entry + 1 + day]


def compare_scenarios(
    access: DataAccess,
    open_snapshot: Callable[[str], DataAccess],
    config: Config,
    family: Family,
    scenarios: Sequence[Scenario],
    until: datetime,
    seed: int,
) -> Comparison:
    """Compare forward scenarios with matches whose paths stay outside the holdout."""
    if access.mode != "live":
        raise ComparatorError("scenario records require live access")
    series = outcome_series(config, family, "scenario_record")
    draws = draw_count(family)
    holdout_start, holdout_end = access.holdout
    ordered = sorted(scenarios, key=lambda scenario: scenario.created_at)
    for scenario in ordered:
        if (scenario.series_id, scenario.timeframe) != (series.id, family.timeframe):
            raise ComparatorError("scenario series and timeframe must match the family")
        if scenario.created_at < holdout_end:
            raise ComparatorError("scenario created_at must be at or after the holdout end")

    @cache
    def last_available(snapshot_id: str) -> datetime | None:
        snapshot = open_snapshot(snapshot_id)
        if snapshot.mode != "live" or snapshot.snapshot_id != snapshot_id:
            raise ComparatorError("scenario history requires live access to its own snapshot")
        latest = snapshot.bars(series.id, family.timeframe)["available_at"].max()
        return latest if isinstance(latest, datetime) else None

    excluded = dict(backdated=0, unsupported=0)
    eligible: list[tuple[Scenario, Branch, _Levels]] = []
    for scenario in ordered:
        latest = last_available(scenario.snapshot_id)
        if latest is not None and latest > scenario.as_of:
            excluded["backdated"] += 1
            continue
        branch = next(branch for branch in scenario.branches if branch.is_primary)
        levels = _scenario_levels(scenario, branch)
        if levels == "unsupported":
            excluded["unsupported"] += 1
            continue
        eligible.append((scenario, branch, levels))

    decisions = [scenario.created_at for scenario, _, _ in eligible]
    if not decisions:
        cases, counts = select_cases([], lambda _: "not_enterable")
        return matched_comparison(cases, {**counts, **excluded}, draws, seed)

    stop_frames = sorted({levels.invalidation.timeframe for _, _, levels in eligible})
    frames = sorted(set(stop_frames) | {"1d"})
    # Inspect timestamps to find the safe window before making any outcome read.
    metadata = access.bars(series.id).select("timeframe", "bar_start", "bar_end")
    first_forward = [
        metadata.filter((pl.col("timeframe") == frame) & (pl.col("bar_start") >= holdout_end))[
            "bar_start"
        ].min()
        for frame in frames
    ]
    forward_starts = [value for value in first_forward if isinstance(value, datetime)]
    forward_start = max(forward_starts) if len(forward_starts) == len(frames) else until
    daily = metadata.filter(
        (pl.col("timeframe") == "1d")
        & (pl.col("bar_start") >= holdout_end)
        & (pl.col("bar_end") <= until)
    )
    daily_ends: list[datetime] = daily["bar_end"].sort().to_list()

    def load_segment(start: datetime, end: datetime) -> _Segment:
        prices = load_prices(access, series.id, "1d", start, end, allow_empty=True)
        return _Segment(
            prices, {frame: _StopBars.load(access, prices, frame) for frame in stop_frames}
        )

    segments: list[_Segment] = []
    pre_start = metadata["bar_start"].min()
    pre_until = min(holdout_start, until)
    if isinstance(pre_start, datetime) and pre_start < pre_until:
        segments.append(load_segment(pre_start, pre_until))
    forward = load_segment(forward_start, until) if forward_start < until else None
    if forward is not None:
        segments.append(forward)

    delay = timedelta(minutes=config.settings.execution_delay_minutes)
    pool = [
        (decision, segment, entry)
        for segment in segments
        for decision, entry in pool_entries(segment.prices, delay)
    ]
    states = match_states(access, series.id, decisions + [decision for decision, _, _ in pool])
    pools: dict[Cell, list[tuple[_Segment, int]]] = defaultdict(list)
    for (_, segment, entry), cell in zip(pool, states[len(decisions) :], strict=True):
        if cell is not None:
            pools[cell].append((segment, entry))

    @cache
    def paths(cell: Cell, horizon: int) -> list[tuple[_Segment, int]]:
        return [
            (segment, entry)
            for segment, entry in pools[cell]
            if entry + horizon < len(segment.prices.daily_end)
        ]

    def evaluate(index: int) -> _Candidate | str:
        scenario, branch, levels = eligible[index]
        if not daily_ends or branch.expiry > daily_ends[-1]:
            return "unfinished"
        if forward is None:
            return "not_enterable"
        decision = scenario.created_at
        first = bisect_right(daily_ends, decision + delay)
        # A later fill would change the scenario's entry if its first close was excluded.
        if first < len(daily_ends) and daily_ends[first] <= forward_start:
            return "not_enterable"

        prices = forward.prices
        (entry,) = entry_indices(prices, [decision], delay)
        if entry is None:
            return "not_enterable"
        end = bisect_right(prices.daily_end, branch.expiry) - 1
        horizon = end - entry
        if horizon <= 0:
            return "not_enterable"

        close = prices.close[entry]
        target = min(levels.target_prices) if levels.up else max(levels.target_prices)
        stop = levels.stop_price
        if not (stop < close < target if levels.up else target < close < stop):
            return "not_enterable"
        cell = states[index]
        if cell is None or len(paths(cell, horizon)) < MIN_POOL_DATES:
            return "no_match"

        target_ratio, stop_ratio = target / close, stop / close
        hit, resolved = _hit(forward, entry, end, target_ratio, stop_ratio, levels)
        return _Candidate(
            resolved or branch.expiry, float(hit), cell, horizon, target_ratio, stop_ratio, levels
        )

    candidates, counts = select_cases(decisions, evaluate, allow_ties=True)

    # Within a cell the full-horizon pools are nested. Use the longest kept horizon to
    # get the common dates, then score each case with its own horizon at those dates.
    longest: dict[Cell, int] = defaultdict(int)
    for case in candidates:
        longest[case.cell] = max(longest[case.cell], case.horizon)

    matched = []
    for case in candidates:
        table = []
        for segment, entry in paths(case.cell, longest[case.cell]):
            end = entry + case.horizon
            hit, _ = _hit(segment, entry, end, case.target, case.stop, case.levels)
            table.append(float(hit))
        matched.append(MatchedCase(case.end, case.outcome, case.cell, table))

    return matched_comparison(matched, {**counts, **excluded}, draws, seed)
