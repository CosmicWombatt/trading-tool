"""Daily windows keyed to simulated low turns."""

from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tt.access import DataAccess
from tt.validate.result import Comparison
from tt.validate.timing import compare_windows

from .market import (
    DEV_UNTIL,
    SERIES,
    START,
    check_prefixes,
    config,
    family,
    garch,
    market_snapshot,
    rng,
)
from .suite import Case, Compare, RunSuite

pytestmark = pytest.mark.synthetic

CYCLE_DAYS = 60
CYCLE_AMPLITUDE = 0.50  # log price, measured from the midpoint to a peak
CYCLE_LOW = CYCLE_DAYS // 2


def timing_case(index: int, description: str, span: tuple[int, int] = (5, 60)) -> Case:
    name = f"{index}. {description}"
    return Case(
        index,
        name,
        family(
            index,
            name,
            "timing_window",
            "1d",
            "same_window_other_dates",
            kind="turn_in_window",
            direction="low",
            detector="synthetic_low@1",
            span={"from_bars": span[0], "to_bars": span[1]},
            confirm_within_bars=10,
        ),
        planted=index == 11,
    )


CASES = (
    timing_case(6, "early 5–15"),
    timing_case(7, "middle 27–37"),
    timing_case(8, "late 50–60"),
    timing_case(9, "random 10-bar placement"),
    timing_case(10, "short span 1–20, window 1–6", (1, 20)),
    timing_case(11, "60d cycle, expected low ±5d"),
)


def detect_lows(bars: pl.DataFrame) -> pl.DataFrame:
    # Express the comparison at confirmation time so every input is already known.
    close = pl.col("close")
    candidate = close.shift(5)
    return (
        bars.select(
            bar_end=pl.col("bar_end").shift(5),
            confirmed_at=pl.col("available_at"),
            low=pl.all_horizontal(
                candidate < close.shift(offset) for offset in range(11) if offset != 5
            ),
        )
        .filter("low")
        .drop("low")
    )


def issue_windows(bars: pl.DataFrame, case: Case, simulation: int) -> pl.DataFrame:
    issued = np.arange(0, bars.height, 40)
    if case.index == 9:
        begins = rng(case.index, simulation).integers(5, 51, len(issued))
        ends = begins + 10
    elif case.planted:
        offsets = (CYCLE_LOW - issued) % CYCLE_DAYS
        begins, ends = offsets - 5, offsets + 5
    else:
        first, last = {6: (5, 15), 7: (27, 37), 8: (50, 60), 10: (1, 6)}[case.index]
        begins, ends = np.full(len(issued), first), np.full(len(issued), last)
    return (
        bars[issued]
        .select("available_at")
        .with_columns(
            value=pl.lit(True),
            window_from=pl.Series(begins),
            window_to=pl.Series(ends),
        )
    )


def prepare(root: Path, simulation: int) -> Compare:
    @cache
    def history(planted: bool):
        days = (DEV_UNTIL - START).days
        returns = garch(6, simulation, days)
        if planted:
            cycle = CYCLE_AMPLITUDE * np.cos(2 * np.pi * np.arange(-1, days) / CYCLE_DAYS)
            returns += np.diff(cycle)
        access = market_snapshot(root, "planted" if planted else "baseline", returns, 6, simulation)
        bars = access.bars(SERIES, "1d")
        return access, bars, detect_lows(bars)

    def compare(case: Case, seed: int) -> Comparison:
        access, bars, turns = history(case.planted)
        windows = issue_windows(bars, case, simulation)
        return compare_windows(
            access, config(), case.family, windows, turns, START, DEV_UNTIL, seed
        )

    return compare


def test_timing(synthetic_suite: RunSuite) -> None:
    synthetic_suite(CASES, prepare)


def test_timing_lookahead(causal_market: DataAccess) -> None:
    inputs = {"daily": causal_market.bars(SERIES, "1d")}
    for case in CASES:
        check_prefixes(lambda frames, case=case: issue_windows(frames["daily"], case, 0), inputs)
    check_prefixes(lambda frames: detect_lows(frames["daily"]), inputs, "confirmed_at")
