"""Score the forward record of saved primary scenario branches."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cache
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tt.access import DataAccess
from tt.chartbook.replay import is_practice, latest_available_at
from tt.chartbook.scenarios import Branch, Invalidation, Scenario, anchor_price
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
    select_cases,
)
from tt.validate.result import Comparison

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ScenarioLevels:
    invalidation: Invalidation
    up: bool
    target_prices: tuple[float, ...]
    stop_price: float

    @property
    def nearest_target(self) -> float:
        return min(self.target_prices) if self.up else max(self.target_prices)


@dataclass(frozen=True)
class ScenarioBars:
    starts: list[datetime]
    ends: list[datetime]
    values: dict[str, FloatArray]

    @classmethod
    def load(cls, access: DataAccess, prices: Prices, timeframe: str) -> "ScenarioBars":
        bars = access.outcome_bars(prices.series_id, timeframe, prices.start, prices.until)
        return cls.from_frame(bars)

    @classmethod
    def from_frame(cls, bars: pl.DataFrame) -> "ScenarioBars":
        high, low, close = _ohlc(bars)
        return cls(
            _ordered_times(bars, "bar_start"),
            _ordered_times(bars, "bar_end"),
            {"high": high, "low": low, "close": close},
        )


@dataclass(frozen=True)
class DailyPath:
    ends: list[datetime]
    high: FloatArray
    low: FloatArray
    close: FloatArray


@dataclass(frozen=True)
class ScenarioTouch:
    hit: bool
    daily_index: int
    stop_index: int | None = None


@dataclass(frozen=True)
class _Segment:
    prices: Prices
    stops: dict[str, ScenarioBars]


@dataclass(frozen=True)
class _Candidate:
    end: datetime
    outcome: float
    cell: Cell
    horizon: int
    target: float
    stop: float
    levels: ScenarioLevels


def scenario_levels(scenario: Scenario, branch: Branch) -> ScenarioLevels | Literal["unsupported"]:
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
    try:
        return ScenarioLevels(
            rule,
            up,
            tuple(anchor_price(target, anchors, up) for target in branch.targets),
            anchor_price(rule, anchors, up),
        )
    except ValueError as error:
        raise ComparatorError(str(error)) from error


def _breaks(values: FloatArray, stop: float, up: bool) -> NDArray[np.bool_]:
    return values < stop if up else values > stop


def scenario_touch(
    daily: DailyPath,
    bars: ScenarioBars,
    entry: int,
    end: int,
    levels: ScenarioLevels,
    *,
    ratios: tuple[float, float] | None = None,
    created_at: datetime | None = None,
) -> ScenarioTouch | None:
    """Find the first touch and its bar using saved levels or the scorer's ratios.

    Resolution includes the save day's close. Scoring starts after its entry close.
    """
    first_day = entry if created_at is not None else entry + 1
    if end < first_day:
        return None
    target, stop = ratios if ratios is not None else (levels.nearest_target, levels.stop_price)
    scale = daily.close[entry] if ratios is not None else 1.0
    rule = levels.invalidation
    entry_close = daily.ends[entry]
    stop_after = created_at if created_at is not None and rule.field == "close" else entry_close
    first = bisect_right(bars.ends, stop_after)
    if rule.field != "close":
        first = max(first, bisect_left(bars.starts, entry_close))
    last = bisect_right(bars.ends, daily.ends[end])
    values = bars.values[rule.field][first:last] / scale
    breaches = np.flatnonzero(_breaks(values, stop, levels.up))

    stopped = np.zeros(end - first_day + 1, dtype=bool)
    stop_index = None
    if (
        created_at is not None
        and rule.field != "close"
        and _breaks(daily.close[entry : entry + 1], stop, levels.up)[0]
    ):
        stopped[0] = True
    elif breaches.size:
        stop_index = first + int(breaches[0])
        effective = bisect_left(daily.ends, bars.ends[stop_index], first_day)
        stopped[effective - first_day] = True

    path = daily.high if levels.up else daily.low
    target_values = path[first_day : end + 1] / scale
    if created_at is not None:
        target_values[0] = daily.close[entry]
    targets = target_values >= target if levels.up else target_values <= target
    hit, offset = first_touch(targets, stopped)
    if offset is None:
        return None
    return ScenarioTouch(hit, first_day + offset, None if hit else stop_index)


def _hit(
    segment: _Segment, entry: int, end: int, target: float, stop: float, levels: ScenarioLevels
) -> tuple[bool, datetime | None]:
    prices = segment.prices
    touch = scenario_touch(
        DailyPath(prices.daily_end, prices.high, prices.low, prices.close),
        segment.stops[levels.invalidation.timeframe],
        entry,
        end,
        levels,
        ratios=(target, stop),
    )
    return (False, None) if touch is None else (touch.hit, prices.daily_end[touch.daily_index])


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
        return latest_available_at(snapshot.bars(series.id, family.timeframe))

    excluded = dict(backdated=0, unsupported=0)
    eligible: list[tuple[Scenario, Branch, ScenarioLevels]] = []
    for scenario in ordered:
        if is_practice(scenario.as_of, last_available(scenario.snapshot_id)):
            excluded["backdated"] += 1
            continue
        branch = next(branch for branch in scenario.branches if branch.is_primary)
        levels = scenario_levels(scenario, branch)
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
            prices, {frame: ScenarioBars.load(access, prices, frame) for frame in stop_frames}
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
        target = levels.nearest_target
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
