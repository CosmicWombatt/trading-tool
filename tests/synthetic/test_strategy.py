"""Weekly random and trend weights, plus a deliberately noncausal oracle control."""

from dataclasses import replace
from datetime import timedelta
from functools import cache
from pathlib import Path

import polars as pl
import pytest

from tt.access import DataAccess
from tt.engine.fills import fill_indices
from tt.validate.result import Comparison
from tt.validate.strategy import compare_strategy

from .market import (
    DEV_UNTIL,
    SERIES,
    START,
    above_mean,
    check_prefixes,
    config,
    family,
    garch,
    market_snapshot,
    rng,
)
from .suite import Case, Compare, RunSuite

pytestmark = pytest.mark.synthetic

STRATEGIES = (
    (18, "weekly random 0/1, zero costs, driftless"),
    (19, "weekly random quarter weights, zero costs, driftless"),
    (20, "29w trend, zero costs, driftless"),
    (21, "weekly random 0/1, configured costs"),
    (22, "20d foresight, configured costs"),
)
ORACLE_DAYS = 20


def strategy_case(index: int, description: str, kind: str) -> Case:
    name = f"{index}. {description}, {kind}"
    return Case(
        index,
        name,
        family(index, name, "strategy", "1d" if index == 22 else "1w", "buy_and_hold", kind=kind),
        planted=index == 22,
    )


CASES = tuple(
    strategy_case(index, description, kind)
    for index, description in STRATEGIES
    for kind in ("sharpe_difference", "drawdown_difference")
)


def weekly_weights(weekly: pl.DataFrame, index: int, simulation: int) -> pl.DataFrame:
    if index == 20:
        return above_mean(weekly, 29).with_columns(
            value=pl.col("value").fill_null(False).cast(pl.Float64)
        )
    maximum = 4 if index == 19 else 1
    # Pair cases 18 and 21 on the same random weekly decisions.
    schedule = 19 if index == 19 else 18
    values = rng(schedule, simulation).integers(0, maximum + 1, weekly.height) / maximum
    return weekly.select("available_at").with_columns(value=pl.Series(values))


def oracle_weights(access: DataAccess) -> pl.DataFrame:
    # Only the planted positive control uses future prices. Use the same execution
    # rule as the engine so the oracle's 20 days start at its actual fill.
    known = access.bars(SERIES, "1d")
    closes = access.outcome_bars(SERIES, "1d", START, DEV_UNTIL)
    issued = known[::ORACLE_DAYS]["available_at"]
    fills = fill_indices(
        closes["bar_end"].to_list(),
        issued.to_list(),
        DEV_UNTIL,
        timedelta(minutes=config().settings.execution_delay_minutes),
    )
    prices = closes["close"]
    indices, values = [], []
    for row, entry in enumerate(fills):
        if entry is not None and entry + ORACLE_DAYS < len(prices):
            indices.append(row)
            values.append(float(prices[entry + ORACLE_DAYS] > prices[entry]))
    return pl.DataFrame({"available_at": issued.gather(indices), "value": values})


def prepare(root: Path, simulation: int) -> Compare:
    @cache
    def history(driftless: bool) -> DataAccess:
        returns = garch(18, simulation, (DEV_UNTIL - START).days, driftless=driftless)
        return market_snapshot(
            root, "driftless" if driftless else "with-drift", returns, 18, simulation, "1w"
        )

    @cache
    def weights(index: int) -> pl.DataFrame:
        access = history(index in (18, 19, 20))
        if index == 22:
            return oracle_weights(access)
        return weekly_weights(access.bars(SERIES, "1w"), index, simulation)

    def compare(case: Case, seed: int) -> Comparison:
        driftless = case.index in (18, 19, 20)
        settings = config()
        if driftless:
            costs = {**settings.settings.costs_bps, SERIES: 0.0}
            settings = replace(settings, settings=replace(settings.settings, costs_bps=costs))
        result, _ = compare_strategy(
            history(driftless), settings, case.family, weights(case.index), START, DEV_UNTIL, seed
        )
        return result

    return compare


def test_strategy(synthetic_suite: RunSuite) -> None:
    synthetic_suite(CASES, prepare)


def test_strategy_lookahead(causal_market: DataAccess) -> None:
    inputs = {"weekly": causal_market.bars(SERIES, "1w")}
    for index in (18, 19, 20, 21):
        check_prefixes(
            lambda frames, index=index: weekly_weights(frames["weekly"], index, 0), inputs
        )
