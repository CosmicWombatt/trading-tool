"""Weekly event calibration on random schedules and a moving-average cross."""

from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tt.access import DataAccess
from tt.validate.event import compare_event
from tt.validate.result import Comparison

from .market import (
    DEV_UNTIL,
    SERIES,
    START,
    above_mean,
    add_after,
    check_prefixes,
    config,
    family,
    garch,
    market_snapshot,
    rng,
)
from .suite import Case, Compare, RunSuite

pytestmark = pytest.mark.synthetic


def event_case(
    index: int,
    description: str,
    direction: str,
    horizon: int,
    *,
    target: bool = False,
    planted: bool = False,
) -> Case:
    name = f"{index}. {description}"
    return Case(
        index,
        name,
        family(
            index,
            name,
            "event",
            "1w",
            "matched_random_events",
            kind="target_before_invalidation" if target else "forward_return",
            direction=direction,
            max_bars=horizon,
            **({"target": "target", "invalidation": "invalidation"} if target else {}),
        ),
        planted,
    )


CASES = (
    event_case(1, "random weeks, up 4w", "up", 4),
    event_case(2, "random weeks, down 8w", "down", 8),
    event_case(3, "random weeks, +20% / -15%, 26w", "up", 26, target=True),
    event_case(4, "20w cross, +10% / -10%, 8w", "up", 8, target=True),
    event_case(5, "random weeks +0.6%/day, up 4w", "up", 4, planted=True),
)


def cross_above_mean(bars: pl.DataFrame) -> pl.DataFrame:
    return above_mean(bars, 20).with_columns(value=pl.col("value") & ~pl.col("value").shift())


def event_rows(weekly: pl.DataFrame, case: Case, simulation: int) -> pl.DataFrame:
    if case.index == 4:
        events = cross_above_mean(weekly)
    else:
        schedule = 1 if case.index in (1, 2) else case.index
        chance = 0.08 if case.planted else 0.10
        values = rng(schedule, simulation).random(weekly.height) < chance
        events = weekly.select("available_at").with_columns(value=pl.Series(values))
    if case.index in (3, 4):
        target, stop = (1.20, 0.85) if case.index == 3 else (1.10, 0.90)
        events = events.with_columns(
            target=weekly["close"] * target, invalidation=weekly["close"] * stop
        )
    return events


def prepare(root: Path, simulation: int) -> Compare:
    @cache
    def baseline():
        returns = garch(1, simulation, (DEV_UNTIL - START).days)
        access = market_snapshot(root, "baseline", returns, 1, simulation, "1w")
        return returns, access, access.bars(SERIES, "1w")

    def compare(case: Case, seed: int) -> Comparison:
        returns, access, weekly = baseline()
        events = event_rows(weekly, case, simulation)
        if case.planted:
            begins = np.array(
                [(stamp - START).days for stamp in events.filter("value")["available_at"]],
                dtype=np.intp,
            )
            planted = add_after(returns, begins, 0.006, 28)
            access = market_snapshot(root, "planted", planted, 1, simulation, "1w")
        return compare_event(access, config(), case.family, events, START, DEV_UNTIL, seed)

    return compare


def test_event(synthetic_suite: RunSuite) -> None:
    synthetic_suite(CASES, prepare)


def test_event_lookahead(causal_market: DataAccess) -> None:
    inputs = {"weekly": causal_market.bars(SERIES, "1w")}
    for case in CASES:
        check_prefixes(lambda frames, case=case: event_rows(frames["weekly"], case, 0), inputs)
