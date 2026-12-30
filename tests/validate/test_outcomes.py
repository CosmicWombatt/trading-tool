from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from tt.access import DataAccess, HoldoutError
from tt.engine.fills import FillError
from tt.validate.outcomes import (
    OutcomeError,
    deadline_index,
    entry_indices,
    first_touch,
    forward_return,
    load_prices,
    max_drawdown,
    select_cases,
    target_before_invalidation,
)

type Publish = Callable[
    [Sequence[tuple[date, float | None, float | None, float | None]], str], DataAccess
]

SERIES = "BTC.spot.test"
MONDAY = datetime(2021, 1, 4, tzinfo=UTC)
DAY = timedelta(days=1)
FIVE_MINUTES = timedelta(minutes=5)


def _close_rows(
    closes: Sequence[float], start: datetime = MONDAY
) -> list[tuple[date, float, float, float]]:
    return [
        ((start + index * DAY).date(), close, close, close) for index, close in enumerate(closes)
    ]


def test_entry_indices_use_strictly_later_closes(publish: Publish) -> None:
    access = publish(_close_rows([100, 101, 102]), SERIES)
    prices = load_prices(access, SERIES, "1d", MONDAY, MONDAY + 4 * DAY)

    assert prices.daily_end == [MONDAY + day * DAY for day in (1, 2, 3)]
    assert prices.bar_end == prices.daily_end
    assert prices.decided_at == [end + FIVE_MINUTES for end in prices.bar_end]
    assert (prices.series_id, prices.timeframe, prices.start, prices.until) == (
        SERIES,
        "1d",
        MONDAY,
        MONDAY + 4 * DAY,
    )
    decisions = [prices.decided_at[0], prices.daily_end[1], prices.decided_at[-1]]
    assert entry_indices(prices, decisions, timedelta()) == [1, 2, None]
    assert entry_indices(prices, [prices.daily_end[0] - FIVE_MINUTES], FIVE_MINUTES) == [1]


def test_entry_keeps_fill_wait_limit(publish: Publish) -> None:
    rows = _close_rows([100]) + _close_rows([101], MONDAY + 9 * DAY)
    prices = load_prices(publish(rows, SERIES), SERIES, "1d", MONDAY, MONDAY + 10 * DAY)
    with pytest.raises(FillError, match="within 7 days"):
        entry_indices(prices, [prices.daily_end[0]], timedelta())


def test_deadline_counts_family_bars_after_entry(publish: Publish) -> None:
    access = publish(_close_rows([100] * 20), SERIES)
    until = MONDAY + 20 * DAY
    daily = load_prices(access, SERIES, "1d", MONDAY, until)
    weekly = load_prices(access, SERIES, "1w", MONDAY, until)

    assert weekly.decided_at == [end + FIVE_MINUTES for end in weekly.bar_end]
    assert deadline_index(daily, entry=0, max_bars=3) == 3
    assert deadline_index(weekly, entry=1, max_bars=1) == 6
    assert deadline_index(weekly, entry=1, max_bars=2) == 13
    assert weekly.daily_end[-1] > weekly.bar_end[-1]
    assert deadline_index(weekly, entry=1, max_bars=3) is None
    with pytest.raises(OutcomeError):
        deadline_index(daily, entry=0, max_bars=0)

    with pytest.raises(OutcomeError):
        deadline_index(replace(weekly, daily_end=weekly.daily_end[:2]), entry=1, max_bars=1)


def test_forward_return_and_drawdown(publish: Publish) -> None:
    access = publish(_close_rows([100, 110, 99, 120]), SERIES)
    prices = load_prices(access, SERIES, "1d", MONDAY, MONDAY + 4 * DAY)
    assert forward_return(prices, 0, 3) == pytest.approx(0.2)
    assert max_drawdown(prices, 0, 3) == pytest.approx(0.1)
    assert max_drawdown(prices, 0, 1) == 0.0

    access = publish(_close_rows([100, 90, 80]), SERIES)
    prices = load_prices(access, SERIES, "1d", MONDAY, MONDAY + 3 * DAY)
    assert max_drawdown(prices, 0, 2) == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("up_ranges", "expected"),
    [
        ([(105, 95), (111, 96)], (True, 2)),
        ([(105, 95), (110, 96)], (True, 2)),
        ([(111, 89), (111, 96)], (False, 1)),
        ([(105, 95), (104, 90)], (False, 2)),
        ([(105, 90), (111, 96)], (False, 1)),
        ([(105, 95), (104, 96)], (False, 2)),
    ],
)
@pytest.mark.parametrize("down", [False, True])
def test_target_before_invalidation(
    publish: Publish,
    up_ranges: list[tuple[float, float]],
    expected: tuple[bool, int],
    down: bool,
) -> None:
    ranges = [(115, 95), *up_ranges]
    if down:
        ranges = [(200 - low, 200 - high) for high, low in ranges]
    rows = [
        ((MONDAY + day * DAY).date(), high, low, 100.0) for day, (high, low) in enumerate(ranges)
    ]
    prices = load_prices(publish(rows, SERIES), SERIES, "1d", MONDAY, MONDAY + 3 * DAY)

    target, stop = (90, 110) if down else (110, 90)
    assert target_before_invalidation(prices, 0, 2, target, stop) == expected
    with pytest.raises(OutcomeError):
        target_before_invalidation(prices, 0, 2, 100, stop)
    with pytest.raises(OutcomeError):
        target_before_invalidation(prices, 0, 2, target, 100)


def test_first_touch() -> None:
    target = np.array([False, True, True])
    no_touch = np.zeros(3, dtype=bool)
    assert first_touch(target, np.array([False, False, True])) == (True, 1)
    assert first_touch(target, np.array([True, False, False])) == (False, 0)
    assert first_touch(target, target) == (False, 1)
    assert first_touch(no_touch, no_touch) == (False, None)
    assert first_touch(no_touch[:0], no_touch[:0]) == (False, None)
    with pytest.raises(OutcomeError):
        first_touch(target, no_touch[:2])


@dataclass(frozen=True)
class Case:
    start: datetime
    end: datetime


def test_select_cases_allows_boundary_and_does_not_evaluate_overlaps() -> None:
    decisions = [MONDAY + day * DAY for day in (0, 2, 4, 5)]
    evaluated = []

    def evaluate(position: int) -> Case:
        evaluated.append(position)
        decision = decisions[position]
        return Case(decision, decision + 4 * DAY)

    kept, counts = select_cases(decisions, evaluate)
    assert [case.start for case in kept] == [decisions[0], decisions[2]]
    assert evaluated == [0, 2]
    assert counts == dict(used=2, unfinished=0, overlapping=2, not_enterable=0, no_match=0)

    for unordered in ([decisions[0], decisions[0]], decisions[::-1]):
        with pytest.raises(OutcomeError):
            select_cases(unordered, evaluate)
    assert evaluated == [0, 2]


@pytest.mark.parametrize("reason", ["unfinished", "not_enterable", "no_match"])
def test_select_cases_dropped_decisions_do_not_block(reason: str) -> None:
    decisions = [MONDAY + day * DAY for day in (0, 2, 4, 5)]

    def evaluate(position: int) -> Case | str:
        if position == 0:
            return reason
        decision = decisions[position]
        return Case(decision, decision + 4 * DAY)

    kept, counts = select_cases(decisions, evaluate)
    assert kept == [Case(decisions[1], decisions[1] + 4 * DAY)]
    expected = dict(used=1, unfinished=0, overlapping=2, not_enterable=0, no_match=0)
    expected[reason] = 1
    assert counts == expected


def test_load_prices_respects_dev_holdout(publish: Publish) -> None:
    start = datetime(2021, 12, 20, tzinfo=UTC)
    access = publish(_close_rows([100] * 14, start), SERIES)
    holdout_start, _ = access.holdout

    assert holdout_start == datetime(2022, 1, 1, tzinfo=UTC)
    with pytest.raises(HoldoutError):
        load_prices(access, SERIES, "1w", start, holdout_start + timedelta(microseconds=1))
    prices = load_prices(access, SERIES, "1w", start, holdout_start)
    assert prices.daily_end[-1] == holdout_start
    assert prices.bar_end == [datetime(2021, 12, 27, tzinfo=UTC)]


@pytest.mark.parametrize(
    "ohlc",
    [
        (None, 99, 100),
        (101, None, 100),
        (101, 99, None),
        (float("inf"), 99, 100),
        (101, 99, float("nan")),
        (101, 0, 100),
        (101, 99, -1),
        (99, 98, 100),
        (102, 101, 100),
    ],
)
def test_load_prices_rejects_invalid_ohlc(
    publish: Publish, ohlc: tuple[float | None, float | None, float | None]
) -> None:
    access = publish([(MONDAY.date(), *ohlc)], SERIES)
    with pytest.raises(OutcomeError):
        load_prices(access, SERIES, "1d", MONDAY, MONDAY + DAY)


def test_load_prices_rejects_invalid_weekly_bars(
    publish: Publish, monkeypatch: pytest.MonkeyPatch
) -> None:
    access = publish(_close_rows([100] * 7), SERIES)
    original = DataAccess.outcome_bars

    def broken_weeks(
        self: DataAccess, series: str, frame: str, after: datetime, until: datetime
    ) -> pl.DataFrame:
        bars = original(self, series, frame, after, until)
        return bars.with_columns(high=pl.lit(99.0)) if frame == "1w" else bars

    monkeypatch.setattr(DataAccess, "outcome_bars", broken_weeks)
    with pytest.raises(OutcomeError, match="between low and high"):
        load_prices(access, SERIES, "1w", MONDAY, MONDAY + 7 * DAY)


def test_load_prices_rejects_empty_windows_and_duplicate_times(publish: Publish) -> None:
    rows = _close_rows([100])
    access = publish(rows, SERIES)
    with pytest.raises(OutcomeError):
        load_prices(access, SERIES, "1d", MONDAY + DAY, MONDAY + 2 * DAY)
    with pytest.raises(OutcomeError):
        load_prices(access, SERIES, "1w", MONDAY, MONDAY + DAY)
    access = publish(rows * 2, SERIES)
    with pytest.raises(OutcomeError):
        load_prices(access, SERIES, "1d", MONDAY, MONDAY + DAY)
