from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tt.access import DataAccess, HoldoutError
from tt.config import Config, load_config
from tt.registry.families import Family
from tt.validate.families import ComparatorError
from tt.validate.stats import mean_interval, poisson_binomial_tail
from tt.validate.timing import compare_windows

type Row = tuple[date, float, float, float]
type Publish = Callable[[Sequence[Row], str], DataAccess]
type Window = tuple[datetime, bool, int, int]
type Turn = tuple[datetime | None, datetime | None]

SERIES = "BTC.spot.bitstamp"
START = datetime(2017, 6, 26, tzinfo=UTC)  # Monday
DAY = timedelta(days=1)
LAG = timedelta(minutes=5)
TICK = timedelta(microseconds=1)
COUNTS = dict(used=0, unfinished=0, overlapping=0, not_enterable=0, no_match=0)


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(Path(__file__).parents[2])


def _family() -> Family:
    return Family(
        "F0001",
        "Test timing window",
        "timing_window",
        "BTC",
        "1d",
        "window@1",
        (),
        {
            "kind": "turn_in_window",
            "series": SERIES,
            "direction": "low",
            "detector": "turn@1",
            "span": {"from_bars": 11, "to_bars": 34},
            "confirm_within_bars": 2,
        },
        {"kind": "same_window_other_dates", "draws": 1000},
        0.1,
        dict(min_independent_events=1),
        START.date(),
    )


def _prices(publish: Publish, closes: Sequence[float]) -> DataAccess:
    return publish(
        [((START + day * DAY).date(), close, close, close) for day, close in enumerate(closes)],
        SERIES,
    )


def _windows(rows: Sequence[Window]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "available_at": pl.Datetime("us", "UTC"),
            "value": pl.Boolean,
            "window_from": pl.Int64,
            "window_to": pl.Int64,
        },
        orient="row",
    )


def _turns(rows: Sequence[Turn]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"bar_end": pl.Datetime("us", "UTC"), "confirmed_at": pl.Datetime("us", "UTC")},
        orient="row",
    )


def _turn(issue_day: int, position: int, delay: int = 2) -> tuple[datetime, datetime]:
    end = START + (issue_day + position) * DAY
    return end, end + delay * DAY + LAG


def test_timing_by_hand(publish: Publish, config: Config) -> None:
    access = _prices(publish, [100.0] * 132)
    until = START + 132 * DAY + LAG
    windows = _windows(
        [
            (START + 49 * DAY + LAG, True, 25, 30),
            (START + 25 * DAY + LAG, True, 15, 20),
            (START + DAY + LAG, True, 18, 23),
            (START + 2 * DAY, False, 0, 0),
            (START, True, 0, 0),
            (until, True, 0, 0),
        ]
    )
    turns = _turns([_turn(day, 20) for day in (97, 73, 49, 25, 1)])

    # Days 1 through 96 are eligible. Each turn position occurs four times.
    result = compare_windows(access, config, _family(), windows, turns, START, until, 42)

    assert result.effect == pytest.approx(2 / 3 - 0.25)
    assert result.p_value == 0.15625
    assert result.n_independent == 3
    assert result.counts == {**COUNTS, "used": 3}
    assert result.details == pytest.approx(
        dict(observed=2 / 3, baseline=0.25, turns_found=3, pool_dates=96)
    )
    assert (result.ci_low, result.ci_high) == pytest.approx((-0.25, 0.75))
    assert result == compare_windows(access, config, _family(), windows, turns, START, until, 42)


@pytest.mark.parametrize(
    ("positions_and_delays", "hit", "found"),
    [
        ([(11, 2)], 1, 1),
        ([(34, 2)], 0, 1),
        ([(13, 2)], 1, 1),
        ([(10, 2)], 0, 0),
        ([(10, 2), (20, 2)], 0, 1),
        ([(11, 3), (20, 2)], 0, 1),
        ([(14, 0), (13, 2)], 1, 1),
    ],
)
def test_timing_qualifying_turn(
    publish: Publish,
    config: Config,
    positions_and_delays: list[tuple[int, int]],
    hit: int,
    found: int,
) -> None:
    result = compare_windows(
        _prices(publish, [100.0] * 70),
        config,
        _family(),
        _windows([(START + DAY, True, 11, 13)]),
        _turns([_turn(1, position, delay) for position, delay in positions_and_delays]),
        START,
        START + 70 * DAY,
        42,
    )

    assert result.details["observed"] == hit
    assert result.details["turns_found"] == found


def test_full_span(publish: Publish, config: Config) -> None:
    result = compare_windows(
        _prices(publish, [100.0] * 132),
        config,
        _family(),
        _windows([(START + day * DAY, True, 11, 34) for day in (1, 25)]),
        _turns([_turn(day, 20) for day in (1, 25, 49, 73, 97)]),
        START,
        START + 132 * DAY + LAG,
        42,
    )

    assert result.details == dict(observed=1, baseline=1, turns_found=2, pool_dates=96)
    assert (result.effect, result.ci_low, result.ci_high, result.p_value) == (0, 0, 0, 1)


@pytest.mark.parametrize(("pool_dates", "reason"), [(19, "no_match"), (20, "used")])
def test_minimum_pool_size(publish: Publish, config: Config, pool_dates: int, reason: str) -> None:
    days = 36 + pool_dates
    result = compare_windows(
        _prices(publish, [100.0] * days),
        config,
        _family(),
        _windows([(START + DAY + LAG, True, 11, 34)]),
        _turns([]),
        START,
        START + days * DAY + LAG,
        42,
    )

    assert result.details["pool_dates"] == pool_dates
    assert result.counts == {**COUNTS, reason: 1}


@pytest.mark.parametrize(("first", "last"), [(10, 20), (30, 35), (23, 22)])
def test_invalid_window_raises(publish: Publish, config: Config, first: int, last: int) -> None:
    with pytest.raises(ValueError, match="window"):
        compare_windows(
            _prices(publish, [100.0] * 70),
            config,
            _family(),
            _windows([(START + DAY, True, first, last)]),
            _turns([]),
            START,
            START + 70 * DAY,
            42,
        )


def test_turn_must_name_a_timeframe_bar_inside_the_comparison(
    publish: Publish, config: Config
) -> None:
    access = _prices(publish, [100.0] * 70)
    start, until = START, START + 70 * DAY
    windows = _windows([(START + DAY, True, 18, 22)])
    outside = [(start, start + LAG), (until + TICK, until + LAG)]
    result = compare_windows(access, config, _family(), windows, _turns(outside), start, until, 42)
    assert result.details["turns_found"] == 0
    with pytest.raises(ComparatorError, match="bar_end"):
        compare_windows(
            access, config, _family(), windows, _turns([(start + TICK, until)]), start, until, 42
        )


@pytest.mark.parametrize(
    "turn",
    [(START + 20 * DAY, START + 20 * DAY - TICK), (START + 20 * DAY, None), (None, START)],
)
def test_turn_requires_valid_confirmation(publish: Publish, config: Config, turn: Turn) -> None:
    with pytest.raises(ComparatorError, match="confirmed_at|bar_end"):
        compare_windows(
            _prices(publish, [100.0] * 70),
            config,
            _family(),
            _windows([(START + DAY, True, 18, 22)]),
            _turns([turn]),
            START,
            START + 70 * DAY,
            42,
        )


def test_timing_horizon_must_be_available_even_when_the_turn_is_known(
    publish: Publish, config: Config
) -> None:
    access = _prices(publish, [100.0] * 75)
    horizon = START + 67 * DAY + LAG
    windows = _windows([(START + 31 * DAY, True, 18, 22)])
    turns = _turns([_turn(31, 20)])
    result = compare_windows(access, config, _family(), windows, turns, START, horizon - TICK, 42)

    assert result.counts == {**COUNTS, "unfinished": 1}
    assert (result.effect, result.ci_low, result.ci_high, result.p_value) == (None, None, None, 1)
    result = compare_windows(access, config, _family(), windows, turns, START, horizon, 42)
    assert result.counts == {**COUNTS, "used": 1}


def test_timing_overlap_ends_at_confirmation(publish: Publish, config: Config) -> None:
    first_turn = _turn(1, 20)
    _, confirmed = first_turn
    result = compare_windows(
        _prices(publish, [100.0] * 65),
        config,
        _family(),
        _windows(
            [
                (START + DAY, True, 18, 22),
                (confirmed - TICK, True, 18, 22),
                (confirmed, True, 18, 22),
            ]
        ),
        _turns([first_turn, _turn(23, 18)]),
        START,
        START + 65 * DAY,
        42,
    )

    assert result.counts == {**COUNTS, "used": 2, "overlapping": 1}
    assert result.details["turns_found"] == 2


@pytest.mark.parametrize(("offset", "used"), [(-TICK, 1), (timedelta(), 2)])
def test_timing_no_turn_overlaps_until_horizon_available(
    publish: Publish, config: Config, offset: timedelta, used: int
) -> None:
    horizon = START + 37 * DAY + LAG
    result = compare_windows(
        _prices(publish, [100.0] * 80),
        config,
        _family(),
        _windows(
            [
                (START + DAY, True, 18, 22),
                (horizon + offset, True, 18, 22),
            ]
        ),
        _turns([]),
        START,
        START + 80 * DAY,
        42,
    )
    assert result.counts == {**COUNTS, "used": used, "overlapping": 2 - used}
    assert result.details["turns_found"] == 0


def test_timing_respects_dev_holdout(publish: Publish, config: Config) -> None:
    access = _prices(publish, [100.0] * 70)
    with pytest.raises(HoldoutError):
        compare_windows(
            access, config, _family(), _windows([]), _turns([]), START, access.holdout[0] + TICK, 42
        )


def test_timing_finds_a_planted_effect(publish: Publish, config: Config) -> None:
    days = list(range(1, 600, 60))
    result = compare_windows(
        _prices(publish, [100.0] * 610),
        config,
        _family(),
        _windows([(START + day * DAY, True, 18, 22) for day in days]),
        _turns([_turn(day, 20) for day in days]),
        START,
        START + 610 * DAY,
        42,
    )

    assert result.n_independent == len(days)
    assert result.effect is not None and result.effect > 0.9
    assert result.p_value < 0.01


def _reference(
    ends: list[datetime],
    windows: list[Window],
    turns: list[tuple[datetime, datetime]],
    start: datetime,
    until: datetime,
) -> tuple[list[int], list[float], dict[str, int], int, int]:
    def resolve(issue: datetime) -> tuple[int, datetime] | None:
        future = [end for end in ends if end > issue]
        if len(future) < 36 or future[35] + LAG > until:
            return None
        for position in range(11, 35):
            for end, confirmation in sorted(turns):
                if end == future[position - 1] and confirmation <= future[position + 1] + LAG:
                    return position, confirmation
        return 0, future[35] + LAG

    pool = [
        resolved[0]
        for end in ends
        if start < end + LAG < until and (resolved := resolve(end + LAG)) is not None
    ]
    counts = COUNTS.copy()
    hits = []
    baselines = []
    found = 0
    last_end = start
    for issue, value, left, right in sorted(windows):
        if not value or not start < issue < until:
            continue
        if issue < last_end:
            counts["overlapping"] += 1
        elif (resolved := resolve(issue)) is None:
            counts["unfinished"] += 1
        else:
            position, last_end = resolved
            found += int(position != 0)
            counts["used"] += 1
            hits.append(int(left <= position <= right))
            baselines.append(sum(left <= pool_turn <= right for pool_turn in pool) / len(pool))
    return hits, baselines, counts, found, len(pool)


@pytest.mark.parametrize(("timeframe", "step"), [("1d", 1), ("1w", 7)])
def test_timing_matches_plain_reference(
    publish: Publish, config: Config, timeframe: str, step: int
) -> None:
    rng = np.random.default_rng(72)
    closes = (100 * np.exp(rng.normal(0, 0.02, size=210 * step).cumsum())).tolist()
    ends = [START + n * step * DAY for n in range(1, 211)]
    turns = [
        (end, end + int(rng.integers(0, 5)) * step * DAY + LAG)
        for end in ends
        if rng.random() < 0.1
    ]
    windows: list[Window] = []
    for end in ends[::5]:
        left = int(rng.integers(11, 27))
        right = int(rng.integers(left, 35))
        windows.append((end + LAG, bool(rng.random() < 0.85), left, right))
    # The first bar ended before start but its decision time is in the pool.
    start, until = ends[0] + TICK, ends[-1] + LAG
    hits, baselines, counts, found, pool_size = _reference(ends, windows, turns, start, until)
    result = compare_windows(
        _prices(publish, closes),
        config,
        replace(_family(), timeframe=timeframe),
        _windows(windows[::-1]),
        _turns(turns[::-1]),
        start,
        until,
        42,
    )

    assert result.counts == counts
    assert result.n_independent == len(hits)
    assert result.details == pytest.approx(
        dict(
            observed=np.mean(hits),
            baseline=np.mean(baselines),
            turns_found=found,
            pool_dates=pool_size,
        )
    )
    assert result.effect == pytest.approx(np.mean(hits) - np.mean(baselines))
    assert result.p_value == pytest.approx(poisson_binomial_tail(baselines, sum(hits)))
    differences = [hit - baseline for hit, baseline in zip(hits, baselines, strict=True)]
    assert (result.ci_low, result.ci_high) == pytest.approx(
        mean_interval(differences, 1000, np.random.default_rng(42))
    )


def test_early_window_on_random_walks(publish: Publish, config: Config) -> None:
    rng = np.random.default_rng(83)
    runs, days = 60, 600
    windows = _windows([(START + day * DAY + LAG, True, 11, 16) for day in range(1, days, 40)])
    passed = 0
    for seed in range(runs):
        closes = (100 * np.exp(rng.normal(0, 0.02, days).cumsum())).tolist()
        # A swing low is strictly lower than the two closes on each side.
        turns = [
            _turn(0, index + 1)
            for index in range(2, days - 2)
            if closes[index] < min(*closes[index - 2 : index], *closes[index + 1 : index + 3])
        ]
        result = compare_windows(
            _prices(publish, closes),
            config,
            _family(),
            windows,
            _turns(turns),
            START,
            START + days * DAY + LAG,
            seed,
        )
        passed += result.p_value <= 0.05
    assert passed <= runs * 0.1
