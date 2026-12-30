from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import accumulate
from pathlib import Path
from statistics import mean

import numpy as np
import polars as pl
import pytest
from arch.bootstrap import StationaryBootstrap
from numpy.typing import NDArray

from tt.access import DataAccess, HoldoutError
from tt.config import Config, load_config
from tt.registry.families import Family
from tt.validate import state as state_module
from tt.validate.families import ComparatorError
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


def _null_reference(
    closes: list[float],
    changes: list[StateRow],
    start: datetime,
    until: datetime,
    step: int,
    horizon: int,
    kind: str,
    sign: int,
    seed: int,
    *,
    recompute: Callable[[list[float], int], list[StateRow]] | None = None,
) -> tuple[float, float]:
    # All fixtures using this reference have a complete calendar and zero execution delay.
    closes = closes[: (until - START) // DAY]
    cases = []
    for day in range(step - 1, len(closes), step):
        decision = _decision(day)
        entry = day + 1
        end = ((entry + 1) // step + horizon) * step - 1
        if decision > start and end < len(closes):
            cases.append((decision, entry, end))

    def effect(path: list[float], rows: list[StateRow]) -> float | None:
        position = 0
        flag = None
        scores: dict[bool, list[float]] = {True: [], False: []}
        for decision, entry, end in cases:
            while position < len(rows) and rows[position][0] <= decision:
                flag = rows[position][1]
                position += 1
            if flag is None:
                continue
            if kind == "forward_return":
                score = path[end] / path[entry] - 1
            else:
                peak, score = path[entry], 0.0
                for close in path[entry : end + 1]:
                    peak = max(peak, close)
                    score = max(score, (peak - close) / peak)
            scores[flag].append(score)
        if not scores[True] or not scores[False]:
            return None
        return sign * (mean(scores[True]) - mean(scores[False]))

    changes = sorted(changes)
    observed = effect(closes, changes)
    assert observed is not None
    anchor = max(1, (start - START) // DAY)
    ratios = [closes[i] / closes[i - 1] for i in range(anchor, len(closes))]
    mean_block = 5.0 if kind == "forward_return" else 120.0
    block = max(1.0, min(mean_block, len(ratios) / 5))
    bootstrap = StationaryBootstrap(
        block,  # pyright: ignore[reportArgumentType]
        np.arange(len(ratios)),
        seed=np.random.default_rng([seed, 1]),
    )
    drawn = []
    undefined = 0
    shuffles = ([ratios[i] for i in indices] for (indices,), _ in bootstrap.bootstrap(1000))
    if recompute is not None:
        flip_rng = np.random.default_rng([seed, 1])
        square = np.exp(2 * mean(np.log(ratios).tolist()))
        shuffles = (
            [
                square / ratio if u < 0.5 else ratio
                for ratio, u in zip(ratios, flip_rng.random(len(ratios)), strict=True)
            ]
            for _ in range(1000)
        )
    for drawn_ratios in shuffles:
        path = closes[:anchor]
        for ratio in drawn_ratios:
            path.append(path[-1] * ratio)
        value = effect(path, changes if recompute is None else recompute(path, step))
        if value is None:
            undefined += 1
        else:
            drawn.append(value)
    extreme = sum(observed - value <= 1e-12 * max(1.0, abs(observed)) for value in drawn)
    return (1.0 if undefined > 50 else (1 + undefined + extreme) / 1001), mean(drawn)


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
    null_p, null_mean = _null_reference(
        closes, changes, start, until, step, max_bars, kind, -1, seed
    )

    assert result == compare_states(access, config, family, states, start, until, seed)
    assert result.effect == pytest.approx(expected.effect)
    assert (result.ci_low, result.ci_high) == pytest.approx((expected.ci_low, expected.ci_high))
    assert result.p_value == min(1, 2 * null_p)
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
            null_mean=null_mean,
            price_link_factor=2,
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
    unlinked = compare_states(
        access, config, _family(), states, START, _decision(len(closes) - 1), 42, price_link="none"
    )
    assert unlinked.p_value < 0.02
    assert result.p_value == 2 * unlinked.p_value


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
    null_p, _ = _null_reference(closes, changes, START, until, 1, horizon, "forward_return", 1, 42)
    assert result.p_value == min(1, 2 * null_p)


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


def _price_state_rows(closes: list[float], step: int) -> list[StateRow]:
    rows: list[StateRow] = []
    previous = None
    for day in range(step - 1, len(closes), step):
        close = closes[day]
        value = None if previous is None or 0.99 < close / previous < 1.01 else close > previous
        # Some changes are posted just after the decision instead of at it.
        timestamp = _decision(day) + (TICK if len(rows) % 3 == 0 else timedelta())
        rows.append((timestamp, value))
        previous = close
    return rows


@pytest.mark.parametrize("kind", ["forward_return", "max_drawdown"])
def test_state_null_matches_resampled_price_reference(
    publish: Publish, config: Config, kind: str
) -> None:
    seed, horizon, step = 22, 2, 7
    closes = _closes(np.random.default_rng(71).normal(0, 0.04, 181).tolist())
    access = _prices(publish, closes)
    start, until = START + 10 * DAY, _decision(len(closes) - 1)

    def recompute(bars: pl.DataFrame) -> pl.DataFrame:
        assert bars["volume"].null_count() == bars.height
        assert bars["available_at"].to_list() == [_decision(day) for day in range(6, 182, 7)]
        close = pl.col("close")
        previous = close.shift()
        ratio = close / previous
        return bars.select(
            available_at=pl.col("available_at")
            + (pl.int_range(pl.len()) % 3 == 0).cast(pl.Duration("us")),
            value=pl.when((ratio <= 0.99) | (ratio >= 1.01)).then(close > previous),
        )

    changes = _price_state_rows(closes, step)
    states = _states(changes)
    family = _family(horizon, "1w", kind, "lower")
    fixed_p, fixed_mean = _null_reference(
        closes, changes, start, until, step, horizon, kind, -1, seed
    )
    recomputed_p, recomputed_mean = _null_reference(
        closes, changes, start, until, step, horizon, kind, -1, seed, recompute=_price_state_rows
    )
    assert (recomputed_p, recomputed_mean) != (fixed_p, fixed_mean)
    for price_link, p, null_mean, factor in (
        ("none", fixed_p, fixed_mean, 1),
        ("linked", min(1, 2 * fixed_p), fixed_mean, 2),
        ("recompute", recomputed_p, recomputed_mean, 1),
    ):
        result = compare_states(
            access,
            config,
            family,
            states,
            start,
            until,
            seed,
            price_link=price_link,
            recompute=recompute if price_link == "recompute" else None,
        )
        assert result.p_value == p
        assert result.details["null_mean"] == pytest.approx(null_mean)
        assert result.details["price_link_factor"] == factor


@pytest.mark.parametrize("price_link", ["none", "linked", "recompute"])
def test_state_rejects_missing_or_unexpected_recompute(
    publish: Publish, config: Config, price_link: str
) -> None:
    access = _prices(publish, [100.0] * 20)
    states = _states([(_decision(0), True), (_decision(1), False)])

    with pytest.raises(ComparatorError, match="recompute"):
        compare_states(
            access,
            config,
            _family(),
            states,
            START,
            _decision(19),
            42,
            price_link=price_link,
            recompute=None if price_link == "recompute" else lambda _: states,
        )


def test_state_recompute_must_match_real_states(publish: Publish, config: Config) -> None:
    access = _prices(publish, [100.0] * 20)
    states = _states([(_decision(0), True), (_decision(1), False)])

    def recompute(bars: pl.DataFrame) -> pl.DataFrame:
        assert bars["volume"].null_count() == bars.height
        return states.with_columns(value=~pl.col("value"))

    with pytest.raises(ComparatorError, match="recompute"):
        compare_states(
            access,
            config,
            _family(),
            states,
            START,
            _decision(19),
            42,
            price_link="recompute",
            recompute=recompute,
        )


def test_state_undefined_null_draws_do_not_remove_observed_interval(
    publish: Publish, config: Config
) -> None:
    flags = [(day // 4) % 2 == 0 for day in range(120)]
    closes = _closes([0.08 if on else -0.02 for on in flags])
    access = _prices(publish, closes)
    states = _states([(_decision(day), on) for day, on in enumerate(flags)])
    undefined = 0

    def recompute(bars: pl.DataFrame) -> pl.DataFrame:
        nonlocal undefined
        if bars["close"][2] < bars["close"][1]:
            undefined += 1
            return states.with_columns(value=pl.lit(True))
        return states

    args = (access, config, _family(), states, START, _decision(120), 42)
    result = compare_states(*args, price_link="recompute", recompute=recompute)
    fixed = compare_states(*args, price_link="none")
    assert 50 < undefined < 1000
    assert result.p_value == 1
    assert result.effect == fixed.effect
    assert (result.ci_low, result.ci_high) == (fixed.ci_low, fixed.ci_high)
    assert result.ci_low is not None


def test_state_null_seed_is_repeatable_and_changes_draws(publish: Publish, config: Config) -> None:
    closes = _closes(np.random.default_rng(277).normal(0, 0.03, 100).tolist())
    access = _prices(publish, closes)
    states = _states([(_decision(i), i % 3 == 0) for i in range(len(closes))])
    args = (access, config, _family(), states, START, _decision(len(closes) - 1))

    negative_seed = compare_states(*args, -42, price_link="none")
    assert negative_seed == compare_states(*args, -42, price_link="none")
    other_seed = compare_states(*args, 43, price_link="none")
    assert negative_seed.details["null_mean"] != other_seed.details["null_mean"]


def test_state_recompute_draws_respect_dev_cutoff_and_until(
    publish: Publish, config: Config
) -> None:
    first = datetime(2021, 11, 1, tzinfo=UTC)
    closes = _closes(np.random.default_rng(7).normal(0, 0.02, 69).tolist())
    access = publish(
        [((first + day * DAY).date(), close, close, close) for day, close in enumerate(closes)],
        SERIES,
    )
    cutoff = access.holdout[0]
    until = cutoff - 3 * DAY
    start = first + 14 * DAY
    expected_ends = [first + (day + 1) * DAY for day in range((until - first) // DAY)]
    states = _states([(end + LAG, i % 2 == 0) for i, end in enumerate(expected_ends)])
    calls = 0

    def recompute(bars: pl.DataFrame) -> pl.DataFrame:
        nonlocal calls
        calls += 1
        assert bars["bar_end"].to_list() == expected_ends
        assert bars["close"].head(14).to_list() == closes[:14]
        assert bars["volume"].null_count() == bars.height
        return states

    result = compare_states(
        access,
        config,
        _family(),
        states,
        start,
        until,
        42,
        price_link="recompute",
        recompute=recompute,
    )
    assert result.effect is not None
    assert calls == 1001
    with pytest.raises(HoldoutError):
        compare_states(
            access,
            config,
            _family(),
            states,
            start,
            cutoff + TICK,
            42,
            price_link="recompute",
            recompute=recompute,
        )
    assert calls == 1001


def test_state_price_signal_null_rate(
    publish: Publish, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Use 99 draws for the smoke test while retaining the production minimum for family runs.
    monkeypatch.setattr(state_module, "draw_count", lambda _: 99)
    first = datetime(2018, 12, 31, tzinfo=UTC)
    days = 365 * 3 + 1
    horizon = 10
    rng = np.random.default_rng(42)
    family = _family(horizon, direction="lower")
    new_hits, old_hits = 0, 0

    def recompute(bars: pl.DataFrame) -> pl.DataFrame:
        close = pl.col("close")
        return bars.select("available_at", value=close > close.rolling_mean(20))

    def difference(indicator: NDArray[np.float64], values: NDArray[np.float64]) -> float:
        on = indicator.astype(bool)
        return float(values[on].mean() - values[~on].mean())

    for seed in range(200):
        closes = 100 * np.exp(np.r_[0.0, rng.normal(0, 0.02, days - 1)].cumsum())
        access = publish(
            [
                ((first + day * DAY).date(), close, close, close)
                for day, close in enumerate(closes.tolist())
            ],
            SERIES,
        )
        states = recompute(access.bars(SERIES, "1d"))
        result = compare_states(
            access,
            config,
            family,
            states,
            first,
            first + days * DAY + LAG,
            seed,
            price_link="recompute",
            recompute=recompute,
        )
        flags = states["value"].slice(19, days - 19 - horizon - 1).to_numpy()
        outcomes = 1 - closes[20 + horizon :] / closes[20:-horizon]
        old = stationary_bootstrap(
            [flags, outcomes],
            difference,
            99,
            block_length(outcomes, horizon),
            np.random.default_rng(seed),
        )
        assert result.effect == pytest.approx(old.effect)
        new_hits += result.p_value <= 0.05
        old_hits += old.p_value <= 0.05

    print(
        f"State null rate at 5%: resampled prices {new_hits / 200:.1%}, "
        f"old centred bootstrap {old_hits / 200:.1%}"
    )
    assert new_hits / 200 <= 0.10


def test_state_without_interval_has_p_value_one(publish: Publish, config: Config) -> None:
    # On for one day before a jump: most interval resamples never draw that day.
    closes = [100.0] * 150 + [115.0] * 150
    states = _states([(_decision(day), day == 148) for day in range(300)])
    result = compare_states(
        _prices(publish, closes), config, _family(), states, START, START + 300 * DAY, 7
    )
    assert result.effect is not None and result.effect > 0.1
    assert result.ci_low is None and result.ci_high is None
    assert result.p_value == 1.0
