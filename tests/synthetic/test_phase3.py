"""Calibration with the registered Phase 3 signals and detector."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numpy.random import SeedSequence
from polars.testing import assert_frame_equal

from tt.access import DataAccess
from tt.registry.families import Variant
from tt.signals import compute_signal, load_inputs, signal_for
from tt.store.curate import OBSERVATIONS_SCHEMA
from tt.validate.result import Comparison
from tt.validate.runners import run_comparison

from .market import (
    DAY,
    DEV_UNTIL,
    SERIES,
    START,
    Prices,
    above_mean,
    config,
    daily_bars,
    family,
    fold,
    garch,
    market_snapshot,
    publish,
)
from .suite import SEED, Case, Compare, RunSuite
from .test_state import independent_drift
from .test_timing import CYCLE_AMPLITUDE, CYCLE_DAYS

pytestmark = pytest.mark.synthetic

DAYS = (DEV_UNTIL - START).days
MARKET_INDEX = {"event": 301, "timing_window": 311, "state_filter": 321}
MARKET_B_CASES = {303, 304, 313, 314, 322}

RECLAIM = replace(
    family(
        3,
        "Weekly range reclaim",
        "event",
        "1w",
        "matched_random_events",
        kind="target_before_invalidation",
        direction="up",
        target="range_high",
        invalidation="reclaim_bar_low",
        max_bars=13,
    ),
    signal="donalt.range_reclaim@1",
    minimum_worthwhile_effect=0.10,
)
CYCLE = replace(
    family(
        2,
        "Cycle-low window",
        "timing_window",
        "1d",
        "same_window_other_dates",
        kind="turn_in_window",
        direction="low",
        detector="cycle.low_15d@1",
        span={"from_bars": 1, "to_bars": 90},
        confirm_within_bars=15,
    ),
    signal="camel.cycle_low_window@1",
    minimum_worthwhile_effect=0.10,
    evidence_required={"q_value_max": 0.10, "effect_ci_excludes": 0, "min_independent_events": 20},
)
COST_BASIS = replace(
    family(
        1,
        "Weekly cost-basis filter",
        "state_filter",
        "1w",
        "complement_state",
        kind="forward_return",
        direction="higher",
        max_bars=4,
    ),
    signal="check.realised_price_filter@1",
    minimum_worthwhile_effect=0.05,
    evidence_required={"q_value_max": 0.10, "effect_ci_excludes": 0, "min_independent_events": 15},
)

RECLAIM_6 = Variant("6w", {"range_weeks": 6, "reclaim_within_weeks": 8})
RECLAIM_8 = Variant("8w", {"range_weeks": 8, "reclaim_within_weeks": 8})
CYCLE_25_75 = Variant(
    "25-75",
    {"lower_percentile": 25, "upper_percentile": 75, "min_past_cycles": 10, "max_window_bar": 90},
)
CYCLE_15_85 = Variant(
    "15-85",
    {"lower_percentile": 15, "upper_percentile": 85, "min_past_cycles": 10, "max_window_bar": 90},
)
COST_BASIS_DEFAULT = Variant("default", {})

CASES = tuple(
    Case(index, f"{index}. {name}", replace(method, variants=(variant,)), planted=index >= 331)
    for index, name, method, variant in (
        (301, "reclaim 6w, market A", RECLAIM, RECLAIM_6),
        (302, "reclaim 8w, market A", RECLAIM, RECLAIM_8),
        (303, "reclaim 6w, market B", RECLAIM, RECLAIM_6),
        (304, "reclaim 8w, market B", RECLAIM, RECLAIM_8),
        (311, "cycle 25/75, market A", CYCLE, CYCLE_25_75),
        (312, "cycle 15/85, market A", CYCLE, CYCLE_15_85),
        (313, "cycle 25/75, market B", CYCLE, CYCLE_25_75),
        (314, "cycle 15/85, market B", CYCLE, CYCLE_15_85),
        (321, "cost basis, market A", COST_BASIS, COST_BASIS_DEFAULT),
        (322, "cost basis, market B", COST_BASIS, COST_BASIS_DEFAULT),
        (331, "reclaim 6w, +1.5%/day", RECLAIM, RECLAIM_6),
        (332, "cycle 25/75, 60d cycle", CYCLE, CYCLE_25_75),
        (333, "cost basis, independent ±0.25%/day", COST_BASIS, COST_BASIS_DEFAULT),
    )
)


def plant_reclaims(returns: Prices, index: int, simulation: int, case: Case) -> Prices:
    signal = signal_for(case.family, case.family.variants[0], config())
    planted = returns.copy()
    last_decision = START
    while True:
        weekly = fold(daily_bars(planted, index, simulation), "1w")
        next_event = (
            compute_signal(signal, {SERIES: weekly})
            .filter(pl.col("value") & (pl.col("available_at") > last_decision))
            .head(1)
        )
        if next_event.is_empty():
            return planted
        last_decision = next_event["available_at"].item()
        # The decision day's close is the first close after this weekly decision.
        first = (last_decision - START).days
        stretch = slice(first, first + 28)
        planted[stretch] = returns[stretch] + 0.015


def independent_states(root: Path, simulation: int) -> pl.DataFrame:
    independent = garch(333, simulation, DAYS)
    access = market_snapshot(root, "independent", independent, 333, simulation, "1w")
    return above_mean(access.bars(SERIES, "1w"), 29)


def cost_basis_observations(
    daily: pl.DataFrame, weekly: pl.DataFrame, states: pl.DataFrame | None
) -> pl.DataFrame:
    if states is None:
        observations = daily.select(
            period_date="label_date",
            available_at=pl.col("bar_start") + 2 * DAY,
            value=pl.col("close").log().ewm_mean(alpha=0.005, adjust=False).exp(),
        )
    else:
        # The weekly close and its independent state are both known at the decision.
        observations = weekly.join(states.drop_nulls("value"), on="available_at").select(
            period_date=(pl.col("bar_end") - DAY).dt.date(),
            available_at="available_at",
            value=pl.col("close") * pl.when("value").then(0.7).otherwise(1.3),
        )
    return (
        observations.with_columns(
            series_id=pl.lit("BTC.onchain.coinmetrics"),
            field=pl.lit("realised_price_derived"),
            period_end=pl.col("period_date"),
            vintage=pl.col("available_at").dt.date(),
            estimated=pl.lit(states is None),
            quality=pl.lit("ok"),
        )
        .select(OBSERVATIONS_SCHEMA.names())
        .cast(OBSERVATIONS_SCHEMA)
    )


def build_snapshot(root: Path, simulation: int, case: Case) -> DataAccess:
    claim = case.family.claim_type
    index = MARKET_INDEX[claim]
    market_b = case.index in MARKET_B_CASES
    returns = garch(index, simulation, DAYS, driftless=market_b, falls_raise=market_b)
    states = None
    if case.planted:
        if claim == "event":
            returns = plant_reclaims(returns, index, simulation, case)
        elif claim == "timing_window":
            cycle = CYCLE_AMPLITUDE * np.cos(2 * np.pi * np.arange(-1, DAYS) / CYCLE_DAYS)
            returns += np.diff(cycle)
        else:
            states = independent_states(root, simulation)
            returns = independent_drift(returns, states)

    daily = daily_bars(returns, index, simulation)
    snapshot_id = f"{index}-{'planted' if case.planted else 'B' if market_b else 'A'}"
    if case.family.timeframe == "1d":
        return publish(root, snapshot_id, daily)
    weekly = fold(daily, "1w")
    observations = (
        cost_basis_observations(daily, weekly, states) if claim == "state_filter" else None
    )
    return publish(root, snapshot_id, pl.concat([daily, weekly]), observations=observations)


def signal_decisions(access: DataAccess, case: Case) -> pl.DataFrame:
    signal = signal_for(case.family, case.family.variants[0], config())
    return compute_signal(signal, load_inputs(access, config(), signal.spec))


def prepare(root: Path, simulation: int) -> Compare:
    snapshots: dict[tuple[str, bool, bool], DataAccess] = {}

    def compare(case: Case, seed: int) -> Comparison:
        key = (case.family.claim_type, case.index in MARKET_B_CASES, case.planted)
        if key not in snapshots:
            snapshots[key] = build_snapshot(root, simulation, case)
        result = run_comparison(
            snapshots[key],
            case.family,
            case.family.variants[0],
            config(),
            date(2013, 1, 1),
            date(2021, 12, 31),
            seed,
        )
        metrics = {metric.metric: metric for metric in result.metrics}
        effect = metrics.pop("effect", None)
        p_value = metrics.pop("p_value").value
        n_independent = int(metrics.pop("n_independent").value)
        return Comparison(
            effect.value if effect is not None else None,
            effect.ci_low if effect is not None else None,
            effect.ci_high if effect is not None else None,
            p_value,
            n_independent,
            {
                name.removeprefix("cases_"): int(metric.value)
                for name, metric in metrics.items()
                if name.startswith("cases_")
            },
            {
                name: metric.value
                for name, metric in metrics.items()
                if not name.startswith("cases_")
            },
        )

    return compare


def test_phase3(synthetic_suite: RunSuite) -> None:
    synthetic_suite(CASES, prepare)


@pytest.mark.parametrize(("index", "comparator"), [(331, "event"), (332, "timing"), (333, "state")])
def test_planted_comparison_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: int, comparator: str
) -> None:
    monkeypatch.setattr(
        f"tt.validate.{comparator}.draw_count", lambda family: family.comparator["draws"]
    )
    case = next(case for case in CASES if case.index == index)
    seed = int(SeedSequence([SEED, index, 0]).generate_state(1, dtype="uint64")[0])
    first = prepare(tmp_path / "first", 0)(case, seed)
    second = prepare(tmp_path / "repeat", 0)(case, seed)
    assert first.counts["used"] > 0
    assert first == second


def test_reclaims_receive_drift_on_the_final_path(tmp_path: Path) -> None:
    case = next(case for case in CASES if case.index == 331)
    access = build_snapshot(tmp_path, 0, case)
    daily = access.bars(SERIES, "1d").sort("bar_end")
    events = signal_decisions(access, case).filter("value")
    assert events.height > 0

    expected = garch(301, 0, daily.height)
    planted_days = np.zeros(daily.height, dtype=bool)
    for stamp in events["available_at"]:
        first = (stamp - START).days
        planted_days[first : first + 28] = True
    assert planted_days.any()
    expected[planted_days] += 0.015
    actual = (daily["close"] / daily["open"]).log().to_numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_cost_basis_reproduces_the_independent_states(tmp_path: Path) -> None:
    case = next(case for case in CASES if case.index == 333)
    access = build_snapshot(tmp_path / "comparison", 0, case)
    expected = independent_states(tmp_path / "states", 0).drop_nulls("value")
    assert set(expected["value"]) == {False, True}
    actual = signal_decisions(access, case).join(
        expected.select("available_at"), on="available_at", how="semi"
    )
    assert_frame_equal(actual.sort("available_at"), expected.sort("available_at"))


def test_simulated_realised_price_is_published_two_days_after_its_date(tmp_path: Path) -> None:
    case = next(case for case in CASES if case.index == 321)
    prices = build_snapshot(tmp_path, 0, case).observations("BTC.onchain.coinmetrics")
    delay = pl.col("available_at") - pl.col("period_date").cast(pl.Datetime("us", "UTC"))
    assert prices.select(delay.unique()).to_series().to_list() == [2 * DAY]
