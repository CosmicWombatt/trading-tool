"""Compare timing windows with the same windows issued across eligible dates."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
import polars as pl

from tt.access import DataAccess
from tt.config import Config
from tt.registry.families import Family
from tt.validate.families import ComparatorError, draw_count, outcome_series
from tt.validate.outcomes import select_cases
from tt.validate.result import Comparison, no_cases
from tt.validate.stats import mean_interval, poisson_binomial_tail


@dataclass(frozen=True)
class _WindowCase:
    end: datetime
    hit: bool
    baseline: float
    turn_found: bool


def compare_windows(
    access: DataAccess,
    config: Config,
    family: Family,
    windows: pl.DataFrame,
    turns: pl.DataFrame,
    start: datetime,
    until: datetime,
    seed: int,
) -> Comparison:
    """Score true windows against a pool of issue dates with complete horizons."""
    series = outcome_series(config, family, "timing_window")
    draws = draw_count(family)
    span = family.outcome.get("span")
    confirmation = family.outcome.get("confirm_within_bars")
    if not isinstance(span, dict) or type(confirmation) is not int or confirmation < 1:
        raise ComparatorError(f"{family.id}: invalid timing span or confirmation horizon")
    first, last = span.get("from_bars"), span.get("to_bars")
    if type(first) is not int or type(last) is not int or not 1 <= first < last:
        raise ComparatorError(f"{family.id}: invalid timing span")

    bars = access.outcome_bars(series.id, family.timeframe, start, until).sort("bar_end")
    bar_ends: list[datetime] = bars["bar_end"].to_list()
    decided_at: list[datetime] = bars["available_at"].to_list()

    if windows.schema.get("value") not in (pl.Boolean, pl.Null):
        raise ComparatorError("window value must be boolean")
    selected = windows.filter(
        pl.col("value").cast(pl.Boolean)
        & (pl.col("available_at") > start)
        & (pl.col("available_at") < until)
    ).sort("available_at", maintain_order=True)
    decisions: list[datetime] = selected["available_at"].to_list()
    bounds: list[tuple[int, int]] = []
    for left, right in selected.select("window_from", "window_to").iter_rows():
        if type(left) is not int or type(right) is not int or not first <= left <= right <= last:
            raise ComparatorError(
                "window must be inside the timing span with window_from <= window_to"
            )
        bounds.append((left, right))

    indices = {end: index for index, end in enumerate(bar_ends)}
    confirmed: dict[int, datetime] = {}
    for end, known in turns.select("bar_end", "confirmed_at").iter_rows():
        if end is None or known is None or known < end:
            raise ComparatorError(
                "turn bar_end and confirmed_at must be set, with confirmed_at >= bar_end"
            )
        if not start < end <= until:
            continue
        index = indices.get(end)
        if index is None:
            raise ComparatorError(f"turn bar_end {end} does not identify a {family.timeframe} bar")
        limit = index + confirmation
        if limit < len(bars) and known <= min(decided_at[limit], until):
            confirmed[index] = min(known, confirmed.get(index, until))
    turn_indices = sorted(confirmed)

    def horizon_at(issue: datetime) -> int | None:
        # Subtract one from the first eligible index so bar positions start at one.
        origin = bisect_right(bar_ends, issue) - 1
        horizon = origin + last + confirmation
        if horizon >= len(bars) or decided_at[horizon] > until:
            return None
        return horizon

    def deciding_turn(origin: int) -> int | None:
        turn = bisect_left(turn_indices, origin + first)
        if turn < len(turn_indices) and turn_indices[turn] <= origin + last:
            return turn_indices[turn]
        return None

    # A bar ending before the window can have an issue time inside it. Its
    # timestamp alone is used; eligible future bars come from outcome_bars.
    carry_in: list[datetime] = (
        access.bars(series.id, family.timeframe)
        .filter(
            (pl.col("bar_end") <= start)
            & (pl.col("available_at") > start)
            & (pl.col("available_at") < until)
        )["available_at"]
        .to_list()
    )
    pool_dates = 0
    pool_positions = []
    for issue in (*carry_in, *decided_at):
        if not start < issue < until or (horizon := horizon_at(issue)) is None:
            continue
        pool_dates += 1
        origin = horizon - last - confirmation
        if (turn := deciding_turn(origin)) is not None:
            pool_positions.append(turn - origin)
    pool_positions.sort()

    def evaluate(position: int) -> _WindowCase | str:
        horizon = horizon_at(decisions[position])
        if horizon is None:
            return "unfinished"
        if pool_dates < 20:
            return "no_match"

        origin = horizon - last - confirmation
        turn = deciding_turn(origin)
        left, right = bounds[position]
        pool_hits = bisect_right(pool_positions, right) - bisect_left(pool_positions, left)
        baseline = pool_hits / pool_dates
        if turn is None:
            return _WindowCase(decided_at[horizon], False, baseline, False)
        return _WindowCase(confirmed[turn], left <= turn - origin <= right, baseline, True)

    cases, counts = select_cases(decisions, evaluate, allow_ties=True)
    details = {"pool_dates": float(pool_dates)}
    if not cases:
        return replace(no_cases(counts), details=details)

    hits = sum(case.hit for case in cases)
    baselines = [case.baseline for case in cases]
    observed = hits / len(cases)
    baseline = float(np.mean(baselines))
    differences = [case.hit - case.baseline for case in cases]
    low, high = mean_interval(differences, draws, np.random.default_rng(seed))
    return Comparison(
        observed - baseline,
        low,
        high,
        poisson_binomial_tail(baselines, hits),
        len(cases),
        counts,
        {
            **details,
            "observed": observed,
            "baseline": baseline,
            "turns_found": float(sum(c.turn_found for c in cases)),
        },
    )
