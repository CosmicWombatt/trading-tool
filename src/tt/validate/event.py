"""Compare event outcomes with outcomes at matched random decisions."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from math import isfinite

import numpy as np
import polars as pl
from numpy.random import Generator
from numpy.typing import NDArray

from tt.access import DataAccess
from tt.config import Config
from tt.registry.families import Family
from tt.validate.families import ComparatorError, draw_count, outcome_series
from tt.validate.matching import match_states
from tt.validate.outcomes import (
    deadline_index,
    entry_indices,
    forward_return,
    load_prices,
    pool_entries,
    select_cases,
    target_before_invalidation_ratios,
)
from tt.validate.result import Comparison, no_cases
from tt.validate.stats import Estimate, draw_p_value, mean_interval

type Cell = tuple[str, str]
type Values = Sequence[float] | NDArray[np.float64]
MIN_POOL_DATES = 20


def score_matched(
    outcomes: Values,
    tables: Sequence[Values],
    cells: Sequence[Cell],
    draws: int,
    rng: Generator,
) -> Estimate:
    """Bootstrap case differences, then draw distinct pool dates in each cell."""
    if not len(outcomes) or not len(outcomes) == len(tables) == len(cells):
        raise ComparatorError("expected an outcome, pool table and cell for every case")

    positions: dict[Cell, list[int]] = defaultdict(list)
    for index, cell in enumerate(cells):
        positions[cell].append(index)

    groups = []
    for cell in sorted(positions):
        indices = positions[cell]
        n_dates = len(tables[indices[0]])
        if len(indices) > n_dates:
            raise ComparatorError(f"match cell {cell} has more cases than pool dates")
        if any(len(tables[index]) != n_dates for index in indices):
            raise ComparatorError(f"match cell {cell} needs aligned pool tables")
        rows = np.asarray([tables[index] for index in indices], dtype=np.float64)
        groups.append((rows, np.arange(len(indices)), n_dates))

    differences = np.asarray(outcomes) - np.array([np.mean(table) for table in tables])
    low, high = mean_interval(differences, draws, rng)
    drawn = np.empty(draws)
    for draw in range(draws):
        total = 0.0
        for rows, cases, n_dates in groups:
            dates = rng.choice(n_dates, size=len(cases), replace=False)
            total += float(rows[cases, dates].sum())
        drawn[draw] = total / len(outcomes)
    return Estimate(
        float(differences.mean()), low, high, draw_p_value(float(np.mean(outcomes)), drawn)
    )


@dataclass(frozen=True)
class MatchedCase:
    end: datetime
    outcome: float
    cell: Cell
    table: list[float]


def matched_comparison(
    cases: Sequence[MatchedCase], counts: dict[str, int], draws: int, seed: int
) -> Comparison:
    if not cases:
        return no_cases(counts)
    observed = [case.outcome for case in cases]
    tables = [case.table for case in cases]
    estimate = score_matched(
        observed, tables, [case.cell for case in cases], draws, np.random.default_rng(seed)
    )
    return Comparison(
        estimate.effect,
        estimate.ci_low,
        estimate.ci_high,
        estimate.p_value,
        len(cases),
        counts,
        {
            "observed": float(np.mean(observed)),
            "baseline": float(np.mean([np.mean(t) for t in tables])),
        },
    )


def _level(value: object, column: str) -> float:
    if not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ComparatorError(f"event level {column!r} must be finite and above 0")
    return float(value)


def compare_event(
    access: DataAccess,
    config: Config,
    family: Family,
    events: pl.DataFrame,
    start: datetime,
    until: datetime,
    seed: int,
) -> Comparison:
    """Compare true events in the outcome window against their match cells."""
    series = outcome_series(config, family, "event")
    draws = draw_count(family)
    horizon = family.outcome.get("max_bars")
    direction = family.outcome.get("direction")
    kind = family.outcome.get("kind")
    if type(horizon) is not int or horizon < 1 or direction not in ("up", "down"):
        raise ComparatorError(f"{family.id}: invalid event horizon or direction")
    if kind not in ("target_before_invalidation", "forward_return"):
        raise ComparatorError(f"{family.id}: unsupported event outcome kind {kind!r}")
    up = direction == "up"

    prices = load_prices(access, series.id, family.timeframe, start, until, allow_empty=True)
    delay = timedelta(minutes=config.settings.execution_delay_minutes)
    if events.schema.get("value") not in (pl.Boolean, pl.Null):
        raise ComparatorError("event value must be boolean")
    selected = events.filter(
        pl.col("value").cast(pl.Boolean)
        & (pl.col("available_at") > start)
        & (pl.col("available_at") < until)
    ).sort("available_at", maintain_order=True)
    decisions: list[datetime] = selected["available_at"].to_list()
    levels: list[tuple[float, float]] = []
    if kind == "target_before_invalidation":
        target = family.outcome.get("target")
        stop = family.outcome.get("invalidation")
        if not isinstance(target, str) or not isinstance(stop, str):
            raise ComparatorError(f"{family.id}: expected target and invalidation column names")
        if target not in events.columns or stop not in events.columns:
            raise ComparatorError(f"event rows require level columns {target!r} and {stop!r}")
        levels = [
            (_level(a, target), _level(b, stop))
            for a, b in selected.select(target, stop).iter_rows()
        ]

    pool = [
        (decision, entry, end)
        for decision, entry in pool_entries(prices, delay)
        if (end := deadline_index(prices, entry, horizon)) is not None
    ]
    states = match_states(access, series.id, decisions + [decision for decision, _, _ in pool])
    pools: dict[Cell, list[tuple[int, int]]] = defaultdict(list)
    for (_, entry, end), cell in zip(pool, states[len(decisions) :], strict=True):
        if cell is not None:
            pools[cell].append((entry, end))

    entries = entry_indices(prices, decisions, delay)

    def evaluate(position: int) -> MatchedCase | str:
        entry = entries[position]
        if entry is None:
            return "unfinished"
        end = deadline_index(prices, entry, horizon)
        if end is None:
            return "unfinished"
        ratios = None
        if levels:
            close = prices.close[entry]
            target, stop = levels[position]
            if not (stop < close < target if up else target < close < stop):
                return "not_enterable"
            ratios = target / close, stop / close

        cell = states[position]
        if cell is None or len(pools[cell]) < MIN_POOL_DATES:
            return "no_match"

        if ratios is None:
            sign = 1 if up else -1
            observed = sign * forward_return(prices, entry, end)
            table = [
                sign * forward_return(prices, fill, deadline) for fill, deadline in pools[cell]
            ]
            return MatchedCase(prices.daily_end[end], observed, cell, table)

        target_ratio, stop_ratio = ratios
        hit, resolved = target_before_invalidation_ratios(
            prices, entry, end, target_ratio, stop_ratio, up
        )
        table = [
            float(
                target_before_invalidation_ratios(
                    prices, fill, deadline, target_ratio, stop_ratio, up
                )[0]
            )
            for fill, deadline in pools[cell]
        ]
        return MatchedCase(prices.daily_end[resolved], float(hit), cell, table)

    cases, counts = select_cases(decisions, evaluate, allow_ties=True)
    result = matched_comparison(cases, counts, draws, seed)
    return replace(
        result, details={**result.details, "pool_dates": float(sum(map(len, pools.values())))}
    )
