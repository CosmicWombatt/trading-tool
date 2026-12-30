"""Compare forward outcomes while a signal's state is on and off."""

from collections.abc import Callable, Iterator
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
from tt.validate.resample import DailyResampler, FamilyResampler
from tt.validate.result import Comparison, no_cases
from tt.validate.stats import (
    StatsError,
    block_length,
    draw_p_value,
    newey_west_difference,
    stationary_bootstrap,
)

type _Values = NDArray[np.float64]
type _Times = NDArray[np.datetime64]
type _States = NDArray[np.int8]
type _Indices = NDArray[np.intp]


def _difference(indicator: _Values, values: _Values) -> float:
    on = indicator == 1
    if on.all() or not on.any():
        return float("nan")
    return float(values[on].mean() - values[~on].mean())


def _state_data(states: pl.DataFrame) -> tuple[_Times, _States]:
    """Sort timestamps and encode undefined, off and on as -1, 0 and 1."""
    if not isinstance(states, pl.DataFrame) or states.schema.get("value") not in (
        pl.Boolean,
        pl.Null,
    ):
        raise ComparatorError("state value must be boolean")
    stamp = states.schema.get("available_at")
    if not isinstance(stamp, pl.Datetime) or stamp.time_zone is None:
        raise ComparatorError("state available_at must be a timezone-aware datetime")
    stamp_column = states["available_at"]
    timestamps = stamp_column.to_numpy()
    column = states["value"]
    raw = column.to_numpy()
    values = (
        raw.astype(np.int8)
        if not column.null_count()
        else np.select(
            [np.equal(raw, True), np.equal(raw, False)],
            [np.int8(1), np.int8(0)],
            default=np.int8(-1),
        )
    )
    if np.any(timestamps[1:] < timestamps[:-1]):
        order = np.argsort(timestamps)
        timestamps, values = timestamps[order], values[order]
    if stamp_column.null_count() or np.any(timestamps[1:] == timestamps[:-1]):
        raise ComparatorError("state available_at must be non-null and unique")
    return timestamps, values


def _align_states(timestamps: _Times, values: _States, decisions: _Times) -> _States:
    indices = np.searchsorted(timestamps, decisions, side="right") - 1
    known = indices >= 0
    aligned = np.full(len(decisions), -1, dtype=np.int8)
    aligned[known] = values[indices[known]]
    return aligned


def _mean_block(kind: str) -> float:
    """Return the mean block in days for states that stay fixed (ARCHITECTURE.md §7.3)."""
    # Drawdowns depend on volatility, whose slow swings only long blocks preserve.
    return 5.0 if kind == "forward_return" else 120.0


def _null_effects(
    daily: DailyResampler,
    entries: _Indices,
    ends: _Indices,
    states: _States,
    draw_states: Callable[[_Values], _States] | None,
    kind: str,
    sign: int,
    draws: int,
    seed: int,
) -> list[float]:
    if kind == "max_drawdown":
        # Pad short paths with their own final close, which cannot increase the drawdown.
        paths = np.minimum(entries[:, None] + np.arange((ends - entries).max() + 1), ends[:, None])
    else:
        paths = None
    effects = []
    rng = np.random.default_rng([seed, 1])
    paths_and_states: Iterator[tuple[_Values, _States]]
    if draw_states is None:
        paths_and_states = (
            (daily.closes(indices), states)
            for indices in daily.indices(draws, rng, _mean_block(kind))
        )
    else:
        prices = map(daily.flipped, daily.flips(draws, rng))
        paths_and_states = ((path[:, 3], draw_states(path)) for path in prices)
    for closes, flags in paths_and_states:
        on, off = flags == 1, flags == 0
        if not on.any() or not off.any():
            continue
        if paths is None:
            scores = closes[ends] / closes[entries] - 1
        else:
            windows = closes[paths]
            peaks = np.maximum.accumulate(windows, axis=1)
            scores = ((peaks - windows) / peaks).max(axis=1)
        effects.append(sign * float(scores[on].mean() - scores[off].mean()))
    return effects


def compare_states(
    access: DataAccess,
    config: Config,
    family: Family,
    states: pl.DataFrame,
    start: datetime,
    until: datetime,
    seed: int,
    *,
    price_link: str = "linked",
    recompute: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> Comparison:
    """Score every defined state with a complete forward outcome."""
    if price_link not in ("linked", "none", "recompute"):
        raise ComparatorError(f"unknown price_link {price_link!r}")
    if (price_link == "recompute") != (recompute is not None):
        raise ComparatorError("a recompute callback is required only for price_link 'recompute'")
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
    timestamps, values = _state_data(states)
    daily = access.outcome_bars(series.id, "1d", start, until)
    history = access.bars(series.id, "1d").filter(pl.col("bar_end") <= start).sort("bar_end")
    family_bars = None
    if recompute is not None:
        bars = access.bars(series.id, family.timeframe).filter(pl.col("bar_end") <= until)
        family_bars = FamilyResampler(bars, history, daily)
        real_times, real_values = _state_data(recompute(family_bars.real_bars.clone()))
        if not np.array_equal(timestamps, real_times) or not np.array_equal(values, real_values):
            raise ComparatorError("recompute on the real bars must reproduce the supplied states")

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
    decisions = sorted(
        decision for decision in chain(carry_in, prices.decided_at) if start < decision <= until
    )
    decision_times = pl.Series(decisions, dtype=pl.Datetime("us", "UTC")).to_numpy()
    flags = _align_states(timestamps, values, decision_times)
    # A draw may define a state at a time when the real signal was undefined.
    candidates = np.arange(len(flags)) if recompute is not None else np.flatnonzero(flags >= 0)

    delay = timedelta(minutes=config.settings.execution_delay_minutes)
    entries = entry_indices(prices, [decisions[i] for i in candidates], delay)
    counts = dict(used=0, unfinished=0, overlapping=0, not_enterable=0, no_match=0)
    observed = []
    outcomes = []
    used_positions, used_entries, used_ends = [], [], []
    last_end = {False: prices.start, True: prices.start}
    independent = {False: 0, True: 0}
    for position, entry in zip(candidates, entries, strict=True):
        defined = flags[position] >= 0
        end = None if entry is None else deadline_index(prices, entry, horizon)
        if entry is None or end is None:
            counts["unfinished"] += int(defined)
            continue
        used_positions.append(position)
        used_entries.append(entry)
        used_ends.append(end)
        if not defined:
            continue
        decision = decisions[position]
        state = bool(flags[position])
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
    if seed < 0:
        seed %= 2**64
    estimate = stationary_bootstrap(
        [on, signed], _difference, draws, block_length(signed, horizon), np.random.default_rng(seed)
    )
    try:
        _, se, p_value = newey_west_difference(on, signed, horizon - 1)
    except StatsError:
        pass
    else:
        details.update(newey_west_se=se, newey_west_p_value=p_value)

    draw_states: Callable[[_Values], _States] | None = None
    if recompute is not None and family_bars is not None:
        complete_times = decision_times[used_positions]

        def align_draw(window: _Values) -> _States:
            times, values = _state_data(recompute(family_bars.bars(window)))
            return _align_states(times, values, complete_times)

        draw_states = align_draw

    prior_close = None if history.is_empty() else history["close"][-1]
    null = _null_effects(
        DailyResampler(daily, prior_close),
        np.asarray(used_entries, dtype=np.intp),
        np.asarray(used_ends, dtype=np.intp),
        flags[used_positions],
        draw_states,
        kind,
        sign,
        draws,
        seed,
    )
    undefined = draws - len(null)
    factor = 2 if price_link == "linked" else 1
    # No interval means the state was too rare to resample, so there is no evidence either way.
    if 20 * undefined > draws or estimate.ci_low is None:
        p_value = 1.0
    else:
        p_value = draw_p_value(estimate.effect, null, undefined)
    details["price_link_factor"] = float(factor)
    if null:
        details["null_mean"] = float(np.mean(null))
    return Comparison(
        estimate.effect,
        estimate.ci_low,
        estimate.ci_high,
        min(1.0, factor * p_value),
        min(independent.values()),
        counts,
        details,
    )
