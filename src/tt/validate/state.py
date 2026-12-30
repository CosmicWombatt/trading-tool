"""Compare forward outcomes while a signal's state is on and off."""

from bisect import bisect_right
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import chain, pairwise

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tt.access import DataAccess
from tt.config import Config
from tt.registry.families import Family
from tt.validate.families import ComparatorError, draw_count, outcome_series
from tt.validate.outcomes import (
    deadline_index,
    entry_indices,
    forward_return,
    load_prices,
    max_drawdown,
)
from tt.validate.result import Comparison, no_cases
from tt.validate.stats import StatsError, block_length, newey_west_difference, stationary_bootstrap

type _Values = NDArray[np.float64]


def _difference(indicator: _Values, values: _Values) -> float:
    on = indicator == 1
    if on.all() or not on.any():
        return float("nan")
    return float(values[on].mean() - values[~on].mean())


def compare_states(
    access: DataAccess,
    config: Config,
    family: Family,
    states: pl.DataFrame,
    start: datetime,
    until: datetime,
    seed: int,
) -> Comparison:
    """Score every defined state with a complete forward outcome."""
    series = outcome_series(config, family, "state_filter")
    draws = draw_count(family)
    horizon = family.outcome.get("max_bars")
    direction = family.outcome.get("direction")
    kind = family.outcome.get("kind")
    if type(horizon) is not int or horizon < 1 or direction not in ("higher", "lower"):
        raise ComparatorError(f"{family.id}: invalid state horizon or direction")
    if kind not in ("forward_return", "max_drawdown"):
        raise ComparatorError(f"{family.id}: unsupported state outcome kind {kind!r}")
    score = forward_return if kind == "forward_return" else max_drawdown
    sign = -1 if direction == "lower" else 1

    prices = load_prices(access, series.id, family.timeframe, start, until, allow_empty=True)
    if states.schema.get("value") not in (pl.Boolean, pl.Null):
        raise ComparatorError("state value must be boolean")
    ordered = states.sort("available_at")
    timestamps: list[datetime] = ordered["available_at"].to_list()
    if ordered["available_at"].null_count() or any(a == b for a, b in pairwise(timestamps)):
        raise ComparatorError("state available_at must be non-null and unique")
    values: list[bool | None] = ordered["value"].to_list()

    # A bar can finish before the window opens and become available within it.
    # Only its decision timestamp is used here; fills and paths use guarded outcome prices.
    if access.mode == "live":
        prior_bars = access.bars(series.id, family.timeframe)
    else:
        prior_bars = access.outcome_bars(
            series.id, family.timeframe, datetime.min.replace(tzinfo=UTC), start
        )
    carry_in: list[datetime] = prior_bars.filter(
        (pl.col("bar_end") <= start)
        & (pl.col("available_at") > start)
        & (pl.col("available_at") <= until)
    )["available_at"].to_list()
    decisions = []
    flags = []
    for decision in sorted(chain(carry_in, prices.decided_at)):
        if not start < decision <= until:
            continue
        index = bisect_right(timestamps, decision) - 1
        if index >= 0 and (state := values[index]) is not None:
            decisions.append(decision)
            flags.append(state)

    delay = timedelta(minutes=config.settings.execution_delay_minutes)
    entries = entry_indices(prices, decisions, delay)
    counts = dict(used=0, unfinished=0, overlapping=0, not_enterable=0, no_match=0)
    observed = []
    outcomes = []
    last_end = {False: prices.start, True: prices.start}
    independent = {False: 0, True: 0}
    for decision, state, entry in zip(decisions, flags, entries, strict=True):
        end = None if entry is None else deadline_index(prices, entry, horizon)
        if entry is None or end is None:
            counts["unfinished"] += 1
            continue
        observed.append(state)
        outcomes.append(score(prices, entry, end))
        if decision >= last_end[state]:
            independent[state] += 1
            last_end[state] = prices.daily_end[end]
    counts["used"] = len(observed)
    if not observed:
        return no_cases(counts)

    on = np.asarray(observed, dtype=bool)
    unsigned = np.asarray(outcomes, dtype=np.float64)
    details = {
        "on_periods": float(
            sum(
                current and not previous
                for previous, current in pairwise(chain((False,), observed))
            )
        ),
    }
    if on.any():
        details["on_mean"] = float(unsigned[on].mean())
        details["effect_vs_all"] = sign * (details["on_mean"] - float(unsigned.mean()))
    if not on.all():
        details["off_mean"] = float(unsigned[~on].mean())
    if not all(independent.values()):
        return replace(no_cases(counts), details=details)

    signed = unsigned * sign
    estimate = stationary_bootstrap(
        [on, signed], _difference, draws, block_length(signed, horizon), np.random.default_rng(seed)
    )
    try:
        _, se, p_value = newey_west_difference(on, signed, horizon - 1)
    except StatsError:
        pass
    else:
        details.update(newey_west_se=se, newey_west_p_value=p_value)
    return Comparison(
        estimate.effect,
        estimate.ci_low,
        estimate.ci_high,
        estimate.p_value,
        min(independent.values()),
        counts,
        details,
    )
