from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from math import log
from statistics import stdev

import numpy as np
import pytest

from tt.access import DataAccess
from tt.validate.matching import match_states

type Publish = Callable[
    [Sequence[tuple[date, float | None, float | None, float | None]], str], DataAccess
]

SERIES = "BTC.spot.test"
START = datetime(2020, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
DELAY = timedelta(minutes=5)
MICROSECOND = timedelta(microseconds=1)


def _rows(closes: Sequence[float]) -> list[tuple[date, float, float, float]]:
    return [((START + i * DAY).date(), close, close, close) for i, close in enumerate(closes)]


def _available(closes_seen: int) -> datetime:
    return START + closes_seen * DAY + DELAY


def _seeded_closes() -> list[float]:
    rng = np.random.default_rng(27)
    return (100 * np.exp(rng.normal(0, 0.025, 465).cumsum())).tolist()


def _reference(closes: list[float]) -> list[tuple[str, str] | None]:
    states = []
    history = []
    for end in range(len(closes)):
        if end >= 60:
            returns = [log(closes[i]) - log(closes[i - 1]) for i in range(end - 59, end + 1)]
            history.append(stdev(returns))
        if len(history) < 250:
            states.append(None)
            continue
        trend = "up" if closes[end] > sum(closes[end - 199 : end + 1]) / 200 else "down"
        share = sum(value <= history[-1] for value in history) / len(history)
        if share <= 1 / 3:
            volatility = "low"
        elif share > 2 / 3:
            volatility = "high"
        else:
            volatility = "mid"
        states.append((trend, volatility))
    return states


@pytest.mark.parametrize("constant", [100.0, 0.7])
def test_matching_history_boundary_and_constant_prices(publish: Publish, constant: float) -> None:
    access = publish(_rows([constant] * 310), SERIES)
    first_state = _available(310)
    decisions = [START, _available(309), first_state - MICROSECOND, first_state]
    assert match_states(access, SERIES, decisions) == [None, None, None, ("down", "high")]


def test_matching_rising_prices_after_volatile_history(publish: Publish) -> None:
    volatile = [80.0 if index % 2 else 120.0 for index in range(340)]
    steady_rise = [120.0 + index for index in range(1, 76)]
    closes = volatile + steady_rise
    access = publish(_rows(closes), SERIES)
    assert match_states(access, SERIES, [_available(len(closes))]) == [("up", "low")]


def test_matching_one_third_is_low(publish: Publish) -> None:
    # The first 168 volatility windows are positive. The next 84 are tied at zero.
    closes = [100.0, 200.0] * 84 + [100.0] * 145
    access = publish(_rows(closes), SERIES)
    assert match_states(access, SERIES, [_available(312), _available(313)]) == [
        ("down", "low"),
        ("down", "mid"),
    ]


def test_matching_two_thirds_is_mid(publish: Publish) -> None:
    # The first 84 volatility windows are positive. The next 168 are tied at zero.
    closes = [100.0, 200.0] * 42 + [100.0] * 229
    access = publish(_rows(closes), SERIES)
    assert match_states(access, SERIES, [_available(312), _available(313)]) == [
        ("down", "mid"),
        ("down", "high"),
    ]


def test_matching_close_equal_to_its_average_is_down(publish: Publish) -> None:
    rng = np.random.default_rng(31)
    for _ in range(10):
        steps = rng.integers(1, 40, size=100)
        window = np.concatenate([100.0 + steps, 100.0 - steps])
        rng.shuffle(window[:-1])
        # Swap in the average itself, keeping the sum of the 200 closes at 200 * 100.
        last = window[-1]
        window[0] += last - 100.0
        window[-1] = 100.0
        assert window.sum() == 200 * 100.0
        closes = [100.0] * 120 + window.tolist()
        state = match_states(publish(_rows(closes), SERIES), SERIES, [_available(len(closes))])[0]
        assert state is not None and state[0] == "down"


def test_matching_agrees_with_slow_reference(publish: Publish) -> None:
    closes = _seeded_closes()
    access = publish(_rows(closes), SERIES)
    decisions = [_available(n) for n in range(1, len(closes) + 1)]
    assert match_states(access, SERIES, decisions) == _reference(closes)


def test_matching_has_no_look_ahead(publish: Publish) -> None:
    closes = _seeded_closes()
    rows = _rows(closes)
    access = publish(rows, SERIES)
    rng = np.random.default_rng(24)
    sample = rng.choice(np.arange(310, len(closes)), size=15, replace=False)
    cutoffs = [310, *map(int, sample), 311]
    decisions = [
        _available(cutoff + 1) - MICROSECOND if i % 2 else _available(cutoff)
        for i, cutoff in enumerate(cutoffs)
    ]
    actual = match_states(access, SERIES, decisions)
    for cutoff, decision, state in zip(cutoffs, decisions, actual, strict=True):
        truncated = publish(rows[:cutoff], SERIES)
        assert match_states(truncated, SERIES, [decision]) == [state]


def test_matching_rejects_unordered_or_duplicate_times(publish: Publish) -> None:
    rows = _rows([100.0, 101.0])
    for unordered in (rows[::-1], [rows[0], rows[0]]):
        with pytest.raises(ValueError):
            match_states(publish(unordered, SERIES), SERIES, [_available(2)])


@pytest.mark.parametrize("close", [None, float("nan"), float("inf"), 0.0, -1.0])
def test_matching_rejects_invalid_close(publish: Publish, close: float | None) -> None:
    access = publish([(START.date(), 101.0, 99.0, close)], SERIES)
    with pytest.raises(ValueError):
        match_states(access, SERIES, [_available(1)])


def test_matching_without_bars_is_undefined(publish: Publish) -> None:
    access = publish([], SERIES)
    assert match_states(access, SERIES, [_available(1)]) == [None]
