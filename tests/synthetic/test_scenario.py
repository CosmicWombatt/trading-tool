"""Forward scenarios with as-of snapshots and daily or monthly stops."""

from datetime import datetime
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import polars as pl
import pytest

from tt.access import DataAccess
from tt.chartbook.scenarios import Branch, Invalidation, Scenario, Target
from tt.validate.result import Comparison
from tt.validate.scenario import compare_scenarios

from .market import (
    DAY,
    FORWARD_END,
    FORWARD_START,
    LAG,
    SERIES,
    START,
    add_after,
    config,
    family,
    garch,
    market_snapshot,
    publish,
    rng,
)
from .suite import Case, Compare, RunSuite

pytestmark = pytest.mark.synthetic

EXPIRY_DAYS = 120
SCENARIOS = (
    (23, "daily close stop"),
    (24, "daily low stop"),
    (25, "post-month-end dates, monthly close stop"),
    (26, "down, daily close stop"),
    (27, "+0.5%/day, daily close stop"),
)


def scenario_case(index: int, description: str) -> Case:
    name = f"{index}. {description}"
    return Case(
        index,
        name,
        family(
            index,
            name,
            "scenario_record",
            "1d",
            "matched_random_starts",
            kind="target_before_invalidation",
        ),
        planted=index == 27,
    )


CASES = tuple(scenario_case(index, description) for index, description in SCENARIOS)


def dates(simulation: int, month_end: bool) -> list[datetime]:
    last = FORWARD_END - EXPIRY_DAYS * DAY
    candidates = [
        FORWARD_START + day * DAY + LAG
        for day in range((last - FORWARD_START).days)
        if not month_end or (FORWARD_START + day * DAY).day <= 3
    ]
    chosen = rng(25 if month_end else 23, simulation).choice(len(candidates), 30, replace=False)
    return [candidates[i] for i in sorted(chosen)]


def scenario(decision: datetime, close: float, index: int, snapshot_id: str) -> Scenario:
    down = index == 26
    stop_field: Literal["low", "close"] = "low" if index == 24 else "close"
    invalidation = Invalidation(
        stop_field,
        "above" if down else "below",
        "1M" if index == 25 else "1d",
        price=close * (1.12 if down else 0.88),
    )
    target = Target(price=close * (0.85 if down else 1.15))
    return Scenario(
        decision,
        "owner",
        "BTC",
        SERIES,
        "1d",
        snapshot_id,
        decision,
        "synthetic",
        "Simulated scenario",
        (),
        (Branch("primary", True, invalidation, (target,), decision + EXPIRY_DAYS * DAY),),
    )


def as_of_snapshot(root: Path, snapshot_id: str, bars: pl.DataFrame) -> DataAccess:
    _, stamp = snapshot_id.split("-")
    cutoff = datetime.strptime(stamp, "%Y%m%d").replace(tzinfo=START.tzinfo) + LAG
    return publish(root, snapshot_id, bars.filter(pl.col("available_at") <= cutoff), mode="live")


def prepare(root: Path, simulation: int) -> Compare:
    @cache
    def history(planted: bool):
        returns = garch(23, simulation, (FORWARD_END - START).days)
        if planted:
            begins = np.array([(decision - START).days for decision in dates(simulation, False)])
            returns = add_after(returns, begins, 0.005, 40)
        prefix = "planted" if planted else "baseline"
        access = market_snapshot(root, prefix, returns, 23, simulation, "1w", "1M", mode="live")
        bars = access.bars(SERIES)
        closes = dict(
            bars.filter(pl.col("timeframe") == "1d").select("available_at", "close").iter_rows()
        )
        return access, bars, closes

    @cache
    def own_snapshot(snapshot_id: str) -> DataAccess:
        variant, _ = snapshot_id.split("-")
        _, bars, _ = history(variant == "planted")
        return as_of_snapshot(root, snapshot_id, bars)

    def compare(case: Case, seed: int) -> Comparison:
        access, _, closes = history(case.planted)
        prefix = "planted" if case.planted else "baseline"
        records = [
            scenario(decision, closes[decision], case.index, f"{prefix}-{decision:%Y%m%d}")
            for decision in dates(simulation, case.index == 25)
        ]
        return compare_scenarios(
            access, own_snapshot, config(), case.family, records, FORWARD_END, seed
        )

    return compare


def test_scenario(synthetic_suite: RunSuite) -> None:
    synthetic_suite(CASES, prepare)


def test_scenario_as_of_snapshot(tmp_path: Path) -> None:
    with TemporaryDirectory(dir=tmp_path) as scratch:
        root = Path(scratch)
        returns = garch(23, 0, (FORWARD_END - START).days)
        access = market_snapshot(root, "baseline", returns, 23, 0, "1w", "1M", mode="live")
        decision = dates(0, month_end=True)[0]
        own = as_of_snapshot(root, f"baseline-{decision:%Y%m%d}", access.bars(SERIES))
        assert own.bars(SERIES, "1d")["available_at"].max() == decision
        monthly = own.bars(SERIES, "1M")["available_at"].max()
        assert isinstance(monthly, datetime) and monthly <= decision
