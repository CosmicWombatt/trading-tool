from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from math import log
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import polars as pl
import pytest

from tt.access import DataAccess, HoldoutError
from tt.config import Config, load_config
from tt.registry.families import Family
from tt.validate.event import compare_event, score_matched
from tt.validate.families import ComparatorError, outcome_series

type Row = tuple[date, float, float, float]
type Publish = Callable[[Sequence[Row], str], DataAccess]

SERIES = "BTC.spot.bitstamp"
START = datetime(2020, 7, 1, tzinfo=UTC)
DAY = timedelta(days=1)
LAG = timedelta(minutes=5)
COUNTS = dict(used=0, unfinished=0, overlapping=0, not_enterable=0, no_match=0)


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(Path(__file__).parents[2])


def _family(kind: str = "target_before_invalidation", direction: str = "up") -> Family:
    outcome: dict[object, object] = {
        "kind": kind,
        "series": SERIES,
        "direction": direction,
        "max_bars": 5,
    }
    if kind == "target_before_invalidation":
        outcome.update(target="target", invalidation="stop")
    return Family(
        "F0001",
        "Test event",
        "event",
        "BTC",
        "1d",
        "event@1",
        (),
        outcome,
        {
            "kind": "matched_random_events",
            "draws": 1000,
            "match_on": ["trend_state", "vol_tercile"],
        },
        0.1,
        dict(min_independent_events=1),
        START.date(),
    )


def _flat_rows(n: int, high_days: Sequence[int] = ()) -> list[Row]:
    return [
        ((START + index * DAY).date(), 111.0 if index in high_days else 100.0, 100.0, 100.0)
        for index in range(n)
    ]


def _signal(rows: Sequence[tuple[datetime, bool, float | None, float | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "available_at": pl.Datetime("us", "UTC"),
            "value": pl.Boolean,
            "target": pl.Float64,
            "stop": pl.Float64,
        },
        orient="row",
    )


def _decision(day: int) -> datetime:
    return START + (day + 1) * DAY + LAG


def test_outcome_series(config: Config) -> None:
    family = _family()
    assert outcome_series(config, family, "event") == config.instruments["BTC"].series[SERIES]
    for wrong_family in (
        replace(family, claim_type="strategy"),
        replace(family, instrument="XAU"),
        replace(family, outcome={**family.outcome, "series": "BTC.spot.missing"}),
    ):
        with pytest.raises(ComparatorError):
            outcome_series(config, wrong_family, "event")
    for kind in ("futures", "monthly_context"):
        btc = config.instruments["BTC"]
        changed = replace(btc.series[SERIES], type=kind)
        instruments = {**config.instruments, "BTC": replace(btc, series={SERIES: changed})}
        with pytest.raises(ComparatorError):
            outcome_series(replace(config, instruments=instruments), family, "event")


def test_score_matched_by_hand() -> None:
    a, b = ("down", "low"), ("up", "high")
    draws = 1000
    estimate = score_matched(
        [1, 1, 1, 0],
        [[1, 0], [1, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
        [a, a, b, b],
        draws,
        np.random.default_rng(42),
    )
    assert estimate.effect == 0.375

    estimate = score_matched([1, 1], [[1, 1], [1, 1]], [a, a], draws, np.random.default_rng(42))
    assert (estimate.effect, estimate.p_value) == (0, 1)
    with pytest.raises(ValueError):
        score_matched([1, 1, 1], [[1, 1]] * 3, [a] * 3, draws, np.random.default_rng(42))


def test_score_matched_samples_without_replacement() -> None:
    cell = ("up", "low")
    table = [1, 0, 0, 0]
    draws = 20_000
    single = score_matched([1], [table], [cell], draws, np.random.default_rng(42))
    assert single.p_value == pytest.approx(0.25, abs=0.01)
    pair = score_matched([1, 1], [table, table], [cell, cell], draws, np.random.default_rng(42))
    assert pair.p_value == 1 / (draws + 1)


def _reference(
    rows: list[Row],
    events: Sequence[tuple[datetime, bool, float | None, float | None]],
    kind: str,
    direction: str,
    until: datetime,
    delay: timedelta,
) -> tuple[dict[str, int], int, list[float], list[float]]:
    ends = [datetime.combine(row[0] + DAY, datetime.min.time(), tzinfo=UTC) for row in rows]
    closes = [row[3] for row in rows]
    returns = [log(second) - log(first) for first, second in pairwise(closes)]
    vols = [stdev(returns[index - 60 : index]) for index in range(60, len(rows))]

    def state(decision: datetime) -> tuple[str, str] | None:
        known = [index for index, end in enumerate(ends) if end + LAG <= decision]
        if len(known) < 310:
            return None
        last = known[-1]
        rank = sum(vol <= vols[last - 60] for vol in vols[: last - 59]) / (last - 59)
        tercile = "low" if rank <= 1 / 3 else "mid" if rank <= 2 / 3 else "high"
        trend = "up" if closes[last] > mean(closes[last - 199 : last + 1]) else "down"
        return trend, tercile

    def entry(decision: datetime) -> int | None:
        return next((i for i, end in enumerate(ends) if decision + delay < end <= until), None)

    def score(fill: int, target: float, stop: float) -> tuple[float, int]:
        deadline = fill + 5
        if kind == "forward_return":
            sign = 1 if direction == "up" else -1
            return sign * (closes[deadline] / closes[fill] - 1), deadline
        for index in range(fill + 1, deadline + 1):
            _, high, low, _ = rows[index]
            high /= closes[fill]
            low /= closes[fill]
            if low <= stop if direction == "up" else high >= stop:
                return 0.0, index
            if high >= target if direction == "up" else low <= target:
                return 1.0, index
        return 0.0, deadline

    pool: dict[tuple[str, str], list[int]] = defaultdict(list)
    for end in ends:
        decision = end + LAG
        fill = entry(decision)
        cell = state(decision)
        if cell is not None and fill is not None and fill + 5 < len(rows):
            if ends[fill + 5] <= until:
                pool[cell].append(fill)

    counts: Counter[str] = Counter(COUNTS)
    last_end = START
    outcomes, baselines = [], []
    for decision, value, target, stop in sorted(events):
        if not value or not START < decision < until:
            continue
        if decision < last_end:
            counts["overlapping"] += 1
            continue
        fill = entry(decision)
        if fill is None:
            counts["unfinished"] += 1
            continue
        if fill + 5 >= len(rows) or ends[fill + 5] > until:
            counts["unfinished"] += 1
            continue
        close = closes[fill]
        if kind == "target_before_invalidation":
            assert target is not None and stop is not None
            straddles = stop < close < target if direction == "up" else target < close < stop
            if not straddles:
                counts["not_enterable"] += 1
                continue
        cell = state(decision)
        if cell is None or len(pool[cell]) < 20:
            counts["no_match"] += 1
            continue
        target, stop = target or 0, stop or 0
        outcome, resolved = score(fill, target / close, stop / close)
        last_end = ends[resolved]
        outcomes.append(outcome)
        baselines.append(
            mean(score(random_fill, target / close, stop / close)[0] for random_fill in pool[cell])
        )
        counts["used"] += 1
    return dict(counts), sum(map(len, pool.values())), outcomes, baselines


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("kind", ["target_before_invalidation", "forward_return"])
def test_event_matches_slow_reference(
    publish: Publish, config: Config, direction: str, kind: str
) -> None:
    rng = np.random.default_rng(451)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0008, 0.017, 540)))
    rows = [
        (
            (START + index * DAY).date(),
            float(close * rng.uniform(1, 1.025)),
            float(close * rng.uniform(0.975, 1)),
            float(close),
        )
        for index, close in enumerate(closes)
    ]
    sign = 1 if direction == "up" else -1
    events = [
        (
            _decision(index),
            index % 5 != 0,
            float(closes[index + 2] * (1 + sign * rng.uniform(0.005, 0.07))),
            float(closes[index + 2] * (1 - sign * rng.uniform(0.005, 0.07))),
        )
        for index in range(300, 539, 3)
    ]
    # This delay moves the fill from the next daily close to the one after it.
    config = replace(config, settings=replace(config.settings, execution_delay_minutes=1440))
    until = START + 538 * DAY
    counts, pool_size, observed, baseline = _reference(rows, events, kind, direction, until, DAY)
    result = compare_event(
        publish(rows, SERIES),
        config,
        _family(kind, direction),
        _signal(events[::-1]),
        START,
        until,
        15,
    )
    assert len(observed) >= 10
    assert result.counts == counts
    assert result.n_independent == len(observed)
    assert result.details == pytest.approx(
        dict(observed=mean(observed), baseline=mean(baseline), pool_dates=pool_size)
    )
    assert result.effect == pytest.approx(
        mean(a - b for a, b in zip(observed, baseline, strict=True))
    )


def test_event_censors_full_horizon_and_uses_resolution_for_overlap(
    publish: Publish, config: Config
) -> None:
    rows = _flat_rows(420, [362, 365, 418])
    events = _signal([(_decision(day), True, 110, 90) for day in (360, 361, 363, 416)])
    result = compare_event(
        publish(rows, SERIES), config, _family(), events, START, START + 420 * DAY, 1
    )
    assert result.counts == dict(COUNTS, used=2, overlapping=1, unfinished=1)
    assert result.details["observed"] == 1.0


def test_event_exact_touch_is_the_same_in_the_case_and_pool(
    publish: Publish, config: Config
) -> None:
    rows = _flat_rows(400)
    rows[362] = (rows[362][0], 110, 100, 100)
    result = compare_event(
        publish(rows, SERIES),
        config,
        _family(),
        _signal([(_decision(360), True, 110, 90)]),
        START,
        START + 400 * DAY,
        1,
    )
    assert result.details == pytest.approx(dict(observed=1, baseline=5 / 85, pool_dates=85))


def test_event_window_guards_prices_and_decisions(publish: Publish, config: Config) -> None:
    rows = _flat_rows(440, [362])
    deadline_day = 367
    until = START + deadline_day * DAY
    events = _signal(
        [(START, True, None, None), (_decision(360), True, 110, 90), (until, True, None, None)]
    )
    access = publish(rows, SERIES)
    result = compare_event(access, config, _family(), events, START, until, 1)
    changed_rows = rows[:deadline_day] + [(day, 499, 1, 200) for day, *_ in rows[deadline_day:]]
    assert result == compare_event(
        publish(changed_rows, SERIES), config, _family(), events, START, until, 1
    )
    assert result.counts == dict(COUNTS, used=1)
    with pytest.raises(HoldoutError):
        compare_event(access, config, _family(), events, START, access.holdout[0] + DAY, 1)


@pytest.mark.parametrize("bad_level", [None, float("nan"), float("inf"), 0, -1])
@pytest.mark.parametrize("column", ["target", "stop"])
def test_event_rejects_invalid_levels(
    publish: Publish, config: Config, bad_level: float | None, column: str
) -> None:
    target, stop = (bad_level, 90) if column == "target" else (110, bad_level)
    events = _signal([(_decision(350), True, target, stop)])
    with pytest.raises(ValueError, match=column):
        compare_event(
            publish(_flat_rows(400), SERIES), config, _family(), events, START, START + 400 * DAY, 1
        )


def test_event_no_cases_and_drop_counts(publish: Publish, config: Config) -> None:
    access = publish(_flat_rows(399), SERIES)
    until = START + 400 * DAY
    events = _signal(
        [
            (_decision(300), True, 110, 90),  # matching history too short
            (_decision(350), False, None, None),
            (_decision(360), True, 90, 110),  # valid levels for down, but not up
            (_decision(398), True, 110, 90),  # no entry
        ]
    )
    for signal, expected in (
        (events.head(0), COUNTS),
        (events, dict(COUNTS, no_match=1, not_enterable=1, unfinished=1)),
    ):
        result = compare_event(access, config, _family(), signal, START, until, 1)
        assert result.counts == expected
        assert (
            result.effect,
            result.ci_low,
            result.ci_high,
            result.p_value,
            result.n_independent,
        ) == (None, None, None, 1.0, 0)

    too_small = compare_event(
        access,
        config,
        _family(),
        _signal([(_decision(315), True, 110, 90)]),
        START,
        START + 330 * DAY,
        1,
    )
    assert too_small.counts == dict(COUNTS, no_match=1)


def test_event_seed_controls_interval_and_detects_planted_effect(
    publish: Publish, config: Config
) -> None:
    days = list(range(321, 505, 17))
    # All real cases hit, with heterogeneous baseline rates from their own target distances.
    rows = _flat_rows(530, [day + 2 for day in days])
    rows = [
        (day, high if high > 100 else 100 + index % 10 / 2, low, close)
        for index, (day, high, low, close) in enumerate(rows)
    ]
    events = _signal(
        [(_decision(day), True, 101 + index * 0.87, 90) for index, day in enumerate(days)]
    )
    access = publish(rows, SERIES)
    first = compare_event(access, config, _family(), events, START, START + 530 * DAY, 8)
    second = compare_event(access, config, _family(), events, START, START + 530 * DAY, 9)
    assert first == compare_event(access, config, _family(), events, START, START + 530 * DAY, 8)
    assert (first.ci_low, first.ci_high) != (second.ci_low, second.ci_high)
    assert first.n_independent == len(days)
    assert first.details["observed"] == 1
    assert first.p_value < 0.01
    assert first.ci_low is not None and first.ci_low > 0
