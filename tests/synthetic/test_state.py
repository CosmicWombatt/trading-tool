"""State-filter calibration across price linkage, outcomes and horizons."""

from collections.abc import Callable
from functools import cache, partial
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tt.access import DataAccess
from tt.validate.result import Comparison
from tt.validate.state import compare_states

from .market import (
    DEV_UNTIL,
    INITIAL_CLOSE,
    SERIES,
    START,
    Prices,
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

WEEKLY = (
    (12, "29w mean", "higher"),
    (13, "29w mean", "lower"),
    (14, "independent state", "higher"),
    (15, "linked cost basis", "higher"),
    (16, "linked cost basis", "lower"),
)
STATE_NAMES = {17: "17", 171: "17b", 172: "17c", 173: "17d", 174: "17e", 175: "17f", 176: "17g"}


def state_case(
    index: int, description: str, direction: str, kind: str, horizon: int, timeframe: str
) -> Case:
    unit = timeframe[-1]
    name = (
        f"{STATE_NAMES.get(index, str(index))}. {description}, {direction}, {kind} {horizon}{unit}"
    )
    return Case(
        index,
        name,
        family(
            index,
            name,
            "state_filter",
            timeframe,
            "complement_state",
            kind=kind,
            direction=direction,
            max_bars=horizon,
        ),
        planted=index in (17, 171, 173, 174, 175),
    )


CASES = (
    *(
        state_case(index, description, direction, kind, horizon, "1w")
        for index, description, direction in WEEKLY
        for kind in ("forward_return", "max_drawdown")
        for horizon in (4, 26)
    ),
    state_case(17, "independent state ±0.25%/day", "higher", "forward_return", 4, "1w"),
    state_case(171, "50d mean ±0.3%/day", "higher", "forward_return", 20, "1d"),
    state_case(173, "independent state ±0.25%/day", "lower", "max_drawdown", 4, "1w"),
    state_case(174, "50d mean ±0.3%/day", "lower", "max_drawdown", 20, "1d"),
    state_case(175, "linked state ±0.25%/day", "higher", "forward_return", 4, "1w"),
    state_case(176, "29w mean, falls raise volatility", "higher", "forward_return", 4, "1w"),
    state_case(176, "29w mean, falls raise volatility", "lower", "forward_return", 4, "1w"),
    state_case(172, "50d mean", "higher", "forward_return", 20, "1d"),
    state_case(172, "50d mean", "lower", "forward_return", 20, "1d"),
)


def linked_state(daily: pl.DataFrame, weekly: pl.DataFrame, noise: Prices) -> pl.DataFrame:
    log_close = pl.col("close").log()
    basis = daily.select(
        "available_at",
        value=log_close
        > log_close.ewm_mean(span=155, adjust=False) + pl.Series(noise[: daily.height]),
    )
    return weekly.select("available_at").join(basis, on="available_at", how="left")


def independent_drift(returns: Prices, independent: pl.DataFrame) -> Prices:
    drift = np.zeros(len(returns))
    decisions = independent.drop_nulls("value")
    begins = [(stamp - START).days for stamp in decisions["available_at"]]
    for left, right, on in zip(
        begins, [*begins[1:], len(returns)], decisions["value"], strict=True
    ):
        drift[left:right] = 0.0025 if on else -0.0025
    return returns + drift


def feedback_drift(returns: Prices) -> Prices:
    planted = returns.copy()
    closes = np.empty(len(returns))
    log_close = np.log(INITIAL_CLOSE)
    for day, change in enumerate(returns):
        if day >= 50:
            on = closes[day - 1] > closes[day - 50 : day].mean()
            change += 0.003 if on else -0.003
        planted[day] = change
        log_close += change
        closes[day] = np.exp(log_close)
    return planted


def prepare(root: Path, simulation: int) -> Compare:
    @cache
    def returns() -> Prices:
        return garch(12, simulation, (DEV_UNTIL - START).days)

    @cache
    def independent_states() -> pl.DataFrame:
        independent = garch(14, simulation, len(returns()))
        access = market_snapshot(root, "independent", independent, 14, simulation, "1w")
        return above_mean(access.bars(SERIES, "1w"), 29)

    @cache
    def history(variant: str):
        changes = returns()
        if variant == "falls-raise":
            changes = garch(176, simulation, len(changes), driftless=True, falls_raise=True)
        if variant == "independent-plant":
            changes = independent_drift(changes, independent_states())
        if variant == "feedback-plant":
            changes = feedback_drift(changes)
        access = market_snapshot(root, variant, changes, 12, simulation, "1w")
        return access, access.bars(SERIES, "1d"), access.bars(SERIES, "1w")

    @cache
    def observed(
        index: int,
    ) -> tuple[DataAccess, pl.DataFrame, str, Callable[[pl.DataFrame], pl.DataFrame] | None]:
        variant = {
            17: "independent-plant",
            171: "feedback-plant",
            173: "independent-plant",
            175: "independent-plant",
            176: "falls-raise",
            174: "feedback-plant",
        }.get(index, "baseline")
        access, daily, weekly = history(variant)
        if index in (14, 17, 173):
            return access, independent_states(), "none", None
        if index == 175:
            return access, independent_states(), "linked", None
        if index in (15, 16):
            noise = rng(15, simulation).normal(0, 0.004, daily.height).cumsum()
            return access, linked_state(daily, weekly, noise), "linked", None
        bars, periods = (daily, 50) if index in (171, 172, 174) else (weekly, 29)
        recompute = partial(above_mean, periods=periods)
        return access, recompute(bars), "recompute", recompute

    def compare(case: Case, seed: int) -> Comparison:
        access, states, link, recompute = observed(case.index)
        return compare_states(
            access,
            config(),
            case.family,
            states,
            START,
            DEV_UNTIL,
            seed,
            price_link=link,
            recompute=recompute,
        )

    return compare


def test_state(synthetic_suite: RunSuite) -> None:
    synthetic_suite(CASES, prepare)


def test_state_lookahead(causal_market: DataAccess) -> None:
    daily, weekly = causal_market.bars(SERIES, "1d"), causal_market.bars(SERIES, "1w")
    check_prefixes(lambda frames: above_mean(frames["daily"], 50), {"daily": daily})
    check_prefixes(lambda frames: above_mean(frames["weekly"], 29), {"weekly": weekly})
    noise = rng(15, 0).normal(0, 0.004, daily.height).cumsum()
    check_prefixes(
        lambda frames: linked_state(frames["daily"], frames["weekly"], noise),
        {"daily": daily, "weekly": weekly},
    )
