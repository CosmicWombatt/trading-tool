from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import accumulate
from pathlib import Path
from statistics import mean

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from tt.access import DataAccess, HoldoutError
from tt.config import Config, load_config
from tt.registry.families import Family
from tt.validate.state import compare_states
from tt.validate.stats import block_length, newey_west_difference, stationary_bootstrap

type Row = tuple[date, float, float, float]
type Publish = Callable[[Sequence[Row], str], DataAccess]
type StateRow = tuple[datetime, bool | None]

SERIES = "BTC.spot.bitstamp"
START = datetime(2020, 6, 29, tzinfo=UTC)  # Monday
DAY = timedelta(days=1)
LAG = timedelta(minutes=5)
TICK = timedelta(microseconds=1)
COUNTS = dict(used=0, unfinished=0, overlapping=0, not_enterable=0, no_match=0)


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(Path(__file__).parents[2])


def _family(
    max_bars: int = 1,
    timeframe: str = "1d",
    kind: str = "forward_return",
    direction: str = "higher",
) -> Family:
    return Family(
        "F0001",
        "Test state filter",
        "state_filter",
        "BTC",
        timeframe,
        "state@1",
        (),
        {"kind": kind, "series": SERIES, "direction": direction, "max_bars": max_bars},
        {"kind": "complement_state", "draws": 1000},
        0.1,
        dict(min_independent_events=1),
        START.date(),
    )


def _prices(publish: Publish, closes: Sequence[float]) -> DataAccess:
    return publish(
        [((START + day * DAY).date(), close, close, close) for day, close in enumerate(closes)],
        SERIES,
    )


def _states(rows: Sequence[StateRow]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"available_at": pl.Datetime("us", "UTC"), "value": pl.Boolean},
        orient="row",
    )


def _decision(day: int) -> datetime:
    return START + (day + 1) * DAY + LAG


def _closes(returns: Sequence[float]) -> list[float]:
    # The first decision fills at the second close and first earns the third close's return.
    return [100.0, *accumulate((1 + value for value in returns), float.__mul__, initial=100.0)]


@pytest.mark.parametrize(("direction", "sign"), [("higher", 1), ("lower", -1)])
def test_state_by_hand(publish: Publish, config: Config, direction: str, sign: int) -> None:
    access = _prices(publish, _closes([0.04, 0.06, 0.02, 0.01, -0.01]))
    states = _states([(_decision(0), True), (_decision(3), False)])

    result = compare_states(
        access, config, _family(direction=direction), states, START, _decision(6), 42
    )

    assert result.effect == pytest.approx(sign * 0.04)
    assert result.details["on_mean"] == pytest.approx(0.04)
    assert result.details["off_mean"] == pytest.approx(0.0)
    assert result.details["effect_vs_all"] == pytest.approx(sign * 0.016)
    assert result.details["on_periods"] == 1
    assert result.details["newey_west_se"] == pytest.approx(0.011785113)
    assert (result.details["newey_west_p_value"] < 0.5) == (sign == 1)
    assert result.n_independent == 1
    assert result.counts == {**COUNTS, "used": 5, "unfinished": 2}


def test_state_alignment_and_nulls(publish: Publish, config: Config) -> None:
    access = _prices(publish, _closes([0.04, 0.06, 0.02, 0.01, -0.01, 0.50]))
    states = _states(
        [
            (_decision(5), None),
            (_decision(4) + TICK, True),
            (_decision(3) + TICK, False),
            (_decision(2) + TICK, None),
            (START - DAY, True),
            (_decision(2), False),
        ]
    )

    result = compare_states(access, config, _family(), states, START, _decision(7), 42)

    # On at days 0-1, off at days 2 and 4, and undefined at days 3 and 5 onward.
    assert result.counts == {**COUNTS, "used": 4}
    assert result.details["on_mean"] == pytest.approx(0.05)
    assert result.details["off_mean"] == pytest.approx(0.005)
    assert result.details["on_periods"] == 1


def test_state_observes_bar_available_after_start(publish: Publish, config: Config) -> None:
    access = _prices(publish, _closes([0.04, 0.01]))
    states = _states([(START, True), (_decision(1), False)])

    result = compare_states(access, config, _family(), states, START + DAY, _decision(3), 42)

    assert result.counts == {**COUNTS, "used": 2, "unfinished": 2}
    assert result.effect == pytest.approx(0.03)


def test_state_independent_counts(publish: Publish, config: Config) -> None:
    access = _prices(publish, [100.0] * 46)
    states = _states([(_decision(0), True), (_decision(20), False)])

    result = compare_states(access, config, _family(5), states, START, _decision(45), 42)

    # With one day to enter and five more to finish, kept days are 0, 6, 12, 18
    # while on and 20, 26, 32, 38 while off.
    assert result.n_independent == 4
    assert result.counts == {**COUNTS, "used": 40, "unfinished": 6}
    assert result.details["on_periods"] == 1
    assert "newey_west_se" not in result.details
    assert "newey_west_p_value" not in result.details


def _reference(
    closes: list[float],
    changes: list[StateRow],
    start: datetime,
    until: datetime,
    step: int,
    max_bars: int,
    kind: str,
    delay: timedelta,
) -> tuple[list[bool], list[float], int, int]:
    daily = [START + n * DAY for n in range(1, len(closes) + 1) if START + n * DAY <= until]
    bars = daily[step - 1 :: step]
    flags = []
    outcomes = []
    unfinished = 0
    independent = {False: 0, True: 0}
    last_end = {False: start, True: start}
    for bar in bars:
        decision = bar + LAG
        if not start < decision <= until:
            continue
        known = [state for timestamp, state in sorted(changes) if timestamp <= decision]
        if not known or known[-1] is None:
            continue
        state = known[-1]
        fill = next((i for i, end in enumerate(daily) if end > decision + delay), None)
        future = [] if fill is None else [end for end in bars if end > daily[fill]]
        if fill is None or len(future) < max_bars:
            unfinished += 1
            continue
        deadline = future[max_bars - 1]
        last = daily.index(deadline)
        path = closes[fill : last + 1]
        score = path[-1] / path[0] - 1
        if kind == "max_drawdown":
            score = max(1 - close / max(path[: i + 1]) for i, close in enumerate(path))
        flags.append(state)
        outcomes.append(score)
        if decision >= last_end[state]:
            independent[state] += 1
            last_end[state] = deadline
    return flags, outcomes, unfinished, min(independent.values())


@pytest.mark.parametrize(("timeframe", "step"), [("1d", 1), ("1w", 7)])
@pytest.mark.parametrize("kind", ["forward_return", "max_drawdown"])
def test_state_matches_plain_reference(
    publish: Publish, config: Config, timeframe: str, step: int, kind: str
) -> None:
    seed, max_bars = 71, 3
    rng = np.random.default_rng(seed)
    closes = _closes(rng.normal(0.0, 0.05, 209).tolist())
    changes: list[StateRow] = [(START - DAY, True)]
    choices = [True, False, None]
    changes.extend(
        (_decision(day) + TICK, choices[int(rng.integers(len(choices)))])
        for day in range(2, 210, 5)
    )
    access = _prices(publish, closes)
    states = _states(changes[::-1])
    family = _family(max_bars, timeframe, kind, "lower")
    start, until = START + 11 * DAY, _decision(209)
    flags, outcomes, unfinished, n_independent = _reference(
        closes,
        changes,
        start,
        until,
        step,
        max_bars,
        kind,
        timedelta(minutes=config.settings.execution_delay_minutes),
    )

    def difference(indicator: NDArray[np.float64], values: NDArray[np.float64]) -> float:
        on = [value for flag, value in zip(indicator, values, strict=True) if flag]
        off = [value for flag, value in zip(indicator, values, strict=True) if not flag]
        return mean(on) - mean(off) if on and off else float("nan")

    signed = [-value for value in outcomes]
    expected = stationary_bootstrap(
        [flags, signed],
        difference,
        1000,
        block_length(signed, max_bars),
        np.random.default_rng(seed),
    )
    _, se, p_value = newey_west_difference(flags, signed, max_bars - 1)
    on_mean = mean(value for state, value in zip(flags, outcomes, strict=True) if state)
    off_mean = mean(value for state, value in zip(flags, outcomes, strict=True) if not state)
    on_periods = sum(
        on and not previous for previous, on in zip([False, *flags[:-1]], flags, strict=True)
    )

    result = compare_states(access, config, family, states, start, until, seed)

    assert result == compare_states(access, config, family, states, start, until, seed)
    assert result.effect == pytest.approx(expected.effect)
    assert (result.ci_low, result.ci_high) == pytest.approx((expected.ci_low, expected.ci_high))
    assert result.p_value == expected.p_value
    assert result.n_independent == n_independent
    assert result.counts == {**COUNTS, "used": len(outcomes), "unfinished": unfinished}
    assert result.details == pytest.approx(
        dict(
            on_mean=on_mean,
            off_mean=off_mean,
            effect_vs_all=mean(outcomes) - on_mean,
            on_periods=on_periods,
            newey_west_se=se,
            newey_west_p_value=p_value,
        )
    )


@pytest.mark.parametrize("state", [True, False, None])
def test_only_one_state_has_no_effect(publish: Publish, config: Config, state: bool | None) -> None:
    access = _prices(publish, [100.0] * 20)

    result = compare_states(
        access, config, _family(), _states([(START, state)]), START, _decision(19), 42
    )

    assert (result.effect, result.ci_low, result.ci_high) == (None, None, None)
    assert (result.p_value, result.n_independent) == (1, 0)
    assert result.counts == (COUNTS if state is None else {**COUNTS, "used": 18, "unfinished": 2})
    assert "newey_west_se" not in result.details
    assert "newey_west_p_value" not in result.details


def test_state_respects_dev_holdout(publish: Publish, config: Config) -> None:
    access = _prices(publish, [100.0] * 20)
    with pytest.raises(HoldoutError):
        compare_states(access, config, _family(), _states([]), START, access.holdout[0] + TICK, 42)


def test_state_finds_a_planted_effect(publish: Publish, config: Config) -> None:
    flags = [(day // 4) % 2 == 0 for day in range(120)]
    closes = _closes([0.08 if on else -0.02 for on in flags])
    access = _prices(publish, closes)
    states = _states([(_decision(day), on) for day, on in enumerate(flags)])

    result = compare_states(
        access, config, _family(), states, START, _decision(len(closes) - 1), 42
    )

    assert result.counts == {**COUNTS, "used": 120, "unfinished": 2}
    assert result.effect == pytest.approx(0.10)
    assert result.p_value < 0.01


def test_state_block_uses_horizon_floor(publish: Publish, config: Config) -> None:
    rng = np.random.default_rng(277)
    closes = rng.normal(100.0, 3.0, 160).tolist()
    flags = rng.integers(0, 2, len(closes)).astype(bool).tolist()
    changes = [(_decision(day), flag) for day, flag in enumerate(flags)]
    horizon = 12
    until = _decision(len(closes) - 1)
    observed, outcomes, _, _ = _reference(
        closes, changes, START, until, 1, horizon, "forward_return", timedelta()
    )
    assert block_length(outcomes, 1) < horizon < len(outcomes) / 5

    def difference(mask: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
        on = mask.astype(bool)
        return float(scores[on].mean() - scores[~on].mean())

    expected = stationary_bootstrap(
        [observed, outcomes], difference, 1000, horizon, np.random.default_rng(42)
    )
    result = compare_states(
        _prices(publish, closes), config, _family(horizon), _states(changes), START, until, 42
    )
    assert (result.ci_low, result.ci_high) == pytest.approx((expected.ci_low, expected.ci_high))
    assert result.p_value == expected.p_value


def test_state_live_forward_carry_in_and_straddling_bar(
    publish: Publish, config: Config, tmp_path: Path
) -> None:
    first = datetime(2026, 1, 5, tzinfo=UTC)
    closes = [100.0, 100.0, 104.0, 102.96, 110.0, 120.0]
    publish(
        [((first + day * DAY).date(), close, close, close) for day, close in enumerate(closes)],
        SERIES,
    )
    access = DataAccess("live", tmp_path / "0")
    start = first + DAY + 2 * TICK
    states = _states(
        [
            (first, True),
            (first + 2 * DAY + LAG, False),
            (first + 3 * DAY + LAG, None),
        ]
    )
    # The first bar closes before start. The next bar straddles start and
    # only uses the off state when it becomes available, after its close.
    result = compare_states(access, config, _family(), states, start, first + 6 * DAY + LAG, 42)
    assert result.counts == {**COUNTS, "used": 2}
    assert result.details["on_mean"] == pytest.approx(0.04)
    assert result.details["off_mean"] == pytest.approx(-0.01)
    assert result.effect == pytest.approx(0.05)


def test_state_execution_delay_moves_entry(publish: Publish, config: Config) -> None:
    delayed = replace(config, settings=replace(config.settings, execution_delay_minutes=1440))
    access = _prices(publish, _closes([0.04, 0.01, -0.05, 0.02]))
    states = _states([(_decision(0), True), (_decision(1), False), (_decision(2), None)])
    result = compare_states(access, delayed, _family(), states, START, _decision(5), 42)
    assert result.counts == {**COUNTS, "used": 2}
    assert result.details["on_mean"] == pytest.approx(0.01)
    assert result.details["off_mean"] == pytest.approx(-0.05)
    assert result.effect == pytest.approx(0.06)
