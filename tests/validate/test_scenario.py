from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from itertools import count
from pathlib import Path
from statistics import mean
from typing import Literal

import numpy as np
import pytest

from tt.access import DataAccess
from tt.chartbook.scenarios import Anchor, Branch, Invalidation, Scenario, Target
from tt.config import Config, load_config
from tt.registry.families import Family
from tt.validate import scenario as comparator
from tt.validate.families import ComparatorError
from tt.validate.matching import match_states

type Row = tuple[date, float, float, float]
type Publish = Callable[[Sequence[Row], str], DataAccess]

SERIES = "BTC.spot.bitstamp"
DAY = timedelta(days=1)
LAG = timedelta(minutes=5)
DAILY_STOP = Invalidation("low", "below", "1d", price=90)
COUNTS = dict(
    used=0, unfinished=0, overlapping=0, not_enterable=0, no_match=0, backdated=0, unsupported=0
)


def _day(iso: str) -> datetime:
    return datetime.fromisoformat(iso).replace(tzinfo=UTC)


@pytest.fixture
def config() -> Config:
    return load_config(Path(__file__).parents[2])


@pytest.fixture
def live_publish(publish: Publish, tmp_path: Path) -> Callable[[Sequence[Row]], DataAccess]:
    roots = count()

    def live(rows: Sequence[Row]) -> DataAccess:
        publish(rows, SERIES)
        return DataAccess("live", tmp_path / str(next(roots)))

    return live


@pytest.fixture
def fixed_states(monkeypatch: pytest.MonkeyPatch) -> None:
    def states(
        access: DataAccess, series_id: str, decisions: Sequence[datetime]
    ) -> list[tuple[str, str]]:
        assert access.mode == "live"
        assert series_id == SERIES
        return [("up", "low")] * len(decisions)

    monkeypatch.setattr(comparator, "match_states", states)


def _family(timeframe: str = "1d") -> Family:
    return Family(
        "F0002",
        "Test scenario",
        "scenario_record",
        "BTC",
        timeframe,
        "scenario@1",
        (),
        {"kind": "target_before_invalidation", "series": SERIES},
        {
            "kind": "matched_random_starts",
            "draws": 1000,
            "match_on": ["trend_state", "vol_tercile"],
        },
        0.1,
        dict(min_independent_events=1),
        _day("2026-01-01").date(),
    )


def _rows(changes: dict[str, tuple[float, float, float]], end: str = "2026-12-01") -> list[Row]:
    start = _day("2020-01-01")
    by_date = {_day(day).date(): ohlc for day, ohlc in changes.items()}
    rows = []
    for index in range((_day(end) - start).days):
        day = (start + index * DAY).date()
        rows.append((day, *by_date.get(day, (100.0, 100.0, 100.0))))
    return rows


def _scenario(
    created: str,
    expiry: str,
    invalidation: Invalidation = DAILY_STOP,
    targets: tuple[Target, ...] = (Target(price=110),),
    anchors: tuple[Anchor, ...] = (),
) -> Scenario:
    return Scenario(
        _day(created) + 2 * LAG,
        "owner",
        "BTC",
        SERIES,
        "1d",
        "S1",
        _day("2026-02-01") + LAG,
        "test.method",
        "Test scenario",
        anchors,
        (Branch("primary", True, invalidation, targets, _day(expiry) + 2 * LAG),),
    )


def _snapshot(live_publish: Callable[[Sequence[Row]], DataAccess]) -> Callable[[str], DataAccess]:
    own = live_publish(_rows({}, "2026-02-01"))

    def open_snapshot(snapshot_id: str) -> DataAccess:
        assert snapshot_id == own.snapshot_id
        return own

    return open_snapshot


@pytest.mark.usefixtures("fixed_states")
def test_scenario_record_counts_and_holdout_exclusion(
    live_publish: Callable[[Sequence[Row]], DataAccess],
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows(
        {
            "2026-03-04": (111, 100, 100),
            "2026-04-04": (111, 89, 100),  # target and stop on the same day
            "2026-11-29": (111, 100, 100),  # hit with incomplete expiry
        }
    )
    access = live_publish(rows)
    open_snapshot = _snapshot(live_publish)
    window = Anchor("window", "window", "", _day("2026-02-01"), None, _day("2026-02-02"))
    scenarios = [
        _scenario("2026-03-01", "2026-03-11"),  # hit
        _scenario("2026-03-03", "2026-03-13"),  # overlapping
        _scenario("2026-04-01", "2026-04-11"),  # stopped
        _scenario("2026-05-01", "2026-05-11"),  # expired
        replace(_scenario("2026-06-01", "2026-06-11"), as_of=_day("2026-01-30")),
        _scenario(
            "2026-07-01", "2026-07-11", targets=(Target(anchor_id="window"),), anchors=(window,)
        ),
        _scenario("2026-11-27", "2026-12-03"),  # within until but after last daily bar
        _scenario("2026-11-28", "2026-12-06"),  # after until
    ]

    holdout_start, holdout_end = access.holdout
    original = DataAccess.outcome_bars
    windows = []

    def guard(self: DataAccess, series: str, frame: str, after: datetime, until: datetime):
        windows.append((after, until))
        assert until <= holdout_start or after >= holdout_end
        return original(self, series, frame, after, until)

    monkeypatch.setattr(DataAccess, "outcome_bars", guard)
    until = _day("2026-12-04")
    result = comparator.compare_scenarios(
        access, open_snapshot, config, _family(), scenarios[::-1], until, 11
    )
    assert result.counts == dict(
        COUNTS, used=3, unfinished=2, overlapping=1, backdated=1, unsupported=1
    )
    assert result.n_independent == 3
    assert result.details["observed"] == pytest.approx(1 / 3)
    # The March hit has nine possible entries. Only two entries can reach the November
    # hit and still finish a nine-day horizon by December 1.
    # The pre-holdout segment has 731 daily bars and the forward segment has 334.
    # The first row supplies the first decision and the last ten rows cannot supply a path.
    baseline = 11 / (731 + 334 - 2 * 10)
    assert result.details["baseline"] == pytest.approx(baseline)
    assert result.effect == pytest.approx(1 / 3 - baseline)
    assert any(before >= holdout_end for before, _ in windows)
    assert any(end <= holdout_start for _, end in windows)

    changed = [
        (day, 500.0, 1.0, 200.0)
        if holdout_start.date() <= day < holdout_end.date()
        else (day, high, low, close)
        for day, high, low, close in rows
    ]
    assert result == comparator.compare_scenarios(
        live_publish(changed), open_snapshot, config, _family(), scenarios, until, 11
    )
    assert result == comparator.compare_scenarios(
        access, open_snapshot, config, _family(), scenarios, _day("2026-12-20"), 11
    )


@pytest.mark.usefixtures("fixed_states")
def test_scenarios_with_different_expiries_use_common_pool_dates(
    live_publish: Callable[[Sequence[Row]], DataAccess], config: Config
) -> None:
    access = live_publish(_rows({"2026-03-03": (111, 100, 100), "2026-11-29": (111, 100, 100)}))
    short = _scenario("2026-03-01", "2026-03-04")
    long = _scenario("2026-04-01", "2026-04-11")
    result = comparator.compare_scenarios(
        access, _snapshot(live_publish), config, _family(), [short, long], _day("2026-12-01"), 4
    )
    assert result.counts == dict(COUNTS, used=2)
    assert result.details["observed"] == 0.5
    # Both tables have the same 1,045 eligible dates. The long table can reach the November
    # hit from two entries. The short table has enough bars to reach it only from later entries.
    assert result.details["baseline"] == pytest.approx((2 + 9 + 2) / (2 * 1045))


@pytest.mark.usefixtures("fixed_states")
def test_weekly_scenario_and_pool_both_use_seven_daily_closes(
    live_publish: Callable[[Sequence[Row]], DataAccess], config: Config
) -> None:
    access = live_publish(_rows({"2026-02-17": (111, 100, 100)}))
    scenario = replace(_scenario("2026-02-10", "2026-02-18"), timeframe="1w")
    result = comparator.compare_scenarios(
        access, _snapshot(live_publish), config, _family("1w"), [scenario], _day("2026-12-01"), 4
    )
    assert result.counts == dict(COUNTS, used=1)
    assert result.details["observed"] == 1
    # Entry closes on February 11 and the target is touched on the seventh close.
    # Across both segments, seven possible entries can reach that one spike.
    # In each segment the first daily bar is the first decision, and eight trailing
    # decisions cannot fill and still have seven closes left.
    assert result.details["baseline"] == pytest.approx(7 / (731 + 334 - 2 * 8))


@pytest.mark.usefixtures("fixed_states")
def test_scenario_without_safe_entry_or_any_horizon_bar(
    live_publish: Callable[[Sequence[Row]], DataAccess], config: Config
) -> None:
    access = live_publish(_rows({}))
    own = live_publish(_rows({}, "2026-01-02"))
    as_of = _day("2026-01-02") + LAG
    before_safe_entry = replace(
        _scenario("2026-01-02", "2026-01-20", Invalidation("low", "below", "1w", price=90)),
        as_of=as_of,
    )
    zero_horizon = replace(_scenario("2026-03-01", "2026-03-02"), as_of=as_of)
    result = comparator.compare_scenarios(
        access,
        lambda _: own,
        config,
        _family(),
        [before_safe_entry, zero_horizon],
        _day("2026-12-01"),
        4,
    )
    assert result.counts == dict(COUNTS, not_enterable=2)
    assert (result.effect, result.p_value, result.n_independent) == (None, 1, 0)


@pytest.mark.usefixtures("fixed_states")
@pytest.mark.parametrize(
    ("field", "prices", "expected"),
    [
        ("close", {"2026-02-12": (100, 85, 85), "2026-02-16": (111, 100, 100)}, 1),
        pytest.param(
            "close",
            {"2026-02-17": (111, 100, 100), "2026-02-22": (100, 85, 85)},
            1,
            id="target_before_week_end_stop",
        ),
        ("low", {"2026-02-12": (100, 85, 100), "2026-02-16": (111, 100, 100)}, 1),
        ("low", {"2026-02-17": (100, 85, 100), "2026-02-22": (111, 100, 100)}, 0),
        ("low", {"2026-02-17": (100, 90, 100), "2026-02-22": (111, 100, 100)}, 1),
    ],
)
def test_scenario_weekly_invalidation(
    live_publish: Callable[[Sequence[Row]], DataAccess],
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    field: Literal["close", "low"],
    prices: dict[str, tuple[float, float, float]],
    expected: int,
) -> None:
    access = live_publish(_rows(prices))
    open_snapshot = _snapshot(live_publish)
    scenario = _scenario("2026-02-10", "2026-03-01", Invalidation(field, "below", "1w", price=90))
    original = DataAccess.outcome_bars
    forward_starts = set()

    def guard(self: DataAccess, series: str, frame: str, after: datetime, until: datetime):
        if until > access.holdout[0]:
            forward_starts.add(after)
        return original(self, series, frame, after, until)

    monkeypatch.setattr(DataAccess, "outcome_bars", guard)
    result = comparator.compare_scenarios(
        access, open_snapshot, config, _family(), [scenario], _day("2026-12-01"), 4
    )
    assert result.counts == dict(COUNTS, used=1)
    assert result.details["observed"] == expected
    assert forward_starts == {_day("2026-01-05")}


@pytest.mark.usefixtures("fixed_states")
@pytest.mark.parametrize("direction", ["up", "down"])
def test_scenario_uses_near_target_and_far_stop_zone_edges(
    live_publish: Callable[[Sequence[Row]], DataAccess], config: Config, direction: str
) -> None:
    start, end = _day("2026-01-01"), _day("2026-02-01")
    if direction == "up":
        target_low, target_high, stop_low, stop_high = 110, 120, 85, 95
        op, bar, other = "below", (111, 90, 100), 140
    else:
        target_low, target_high, stop_low, stop_high = 80, 90, 105, 115
        op, bar, other = "above", (110, 89, 100), 60
    target = Anchor("target", "zone", "", start, target_low, end, target_high)
    stop = Anchor("stop", "zone", "", start, stop_low, end, stop_high)
    scenario = _scenario(
        "2026-02-10",
        "2026-02-20",
        Invalidation("low" if op == "below" else "high", op, "1d", anchor_id="stop"),
        (Target(price=other), Target(anchor_id="target")),
        (target, stop),
    )
    result = comparator.compare_scenarios(
        live_publish(_rows({"2026-02-12": bar})),
        _snapshot(live_publish),
        config,
        _family(),
        [scenario],
        _day("2026-12-01"),
        4,
    )
    assert result.counts == dict(COUNTS, used=1)
    assert result.details["observed"] == 1


def test_scenarios_reject_dev_and_mismatched_records(
    publish: Publish, live_publish: Callable[[Sequence[Row]], DataAccess], config: Config
) -> None:
    live = live_publish(_rows({}))
    dev = publish(_rows({}), SERIES)
    until = _day("2026-12-01")

    def unexpected(_: str) -> DataAccess:
        raise AssertionError("should reject before opening the scenario snapshot")

    with pytest.raises((ValueError, PermissionError), match="live"):
        comparator.compare_scenarios(dev, unexpected, config, _family(), [], until, 4)

    valid = _scenario("2026-03-01", "2026-03-11")
    for scenario in (
        replace(valid, created_at=_day("2025-12-31")),
        replace(valid, timeframe="1w"),
        replace(valid, series_id="BTC.spot.coinbase"),
    ):
        with pytest.raises(ComparatorError):
            comparator.compare_scenarios(live, unexpected, config, _family(), [scenario], until, 4)


@pytest.mark.usefixtures("fixed_states")
@pytest.mark.parametrize(("entry", "targets"), [(105, (101, 120)), (115, (101, 120))])
def test_entry_already_past_first_target_is_not_enterable(
    live_publish: Callable[[Sequence[Row]], DataAccess],
    config: Config,
    entry: float,
    targets: tuple[float, float],
) -> None:
    access = live_publish(_rows({"2026-03-01": (entry, entry, entry)}))
    scenario = _scenario(
        "2026-03-01", "2026-03-11", targets=tuple(Target(price=price) for price in targets)
    )
    result = comparator.compare_scenarios(
        access, _snapshot(live_publish), config, _family(), [scenario], _day("2026-12-01"), 4
    )
    assert result.counts == dict(COUNTS, not_enterable=1)


@pytest.mark.usefixtures("fixed_states")
@pytest.mark.parametrize(
    ("expiry", "expected"), [("2026-02-09", "no_match"), ("2026-02-08", "used")]
)
def test_scenario_pool_requires_twenty_dates_at_its_own_horizon(
    live_publish: Callable[[Sequence[Row]], DataAccess], config: Config, expiry: str, expected: str
) -> None:
    rows = [row for row in _rows({}, "2026-02-24") if row[0] >= date(2026, 2, 1)]
    access = live_publish(rows)
    scenario = _scenario("2026-02-05", expiry)
    result = comparator.compare_scenarios(
        access, _snapshot(live_publish), config, _family(), [scenario], _day("2026-02-24"), 4
    )
    # Twenty-three bars, with one bar to enter and two or three more to finish.
    assert result.counts == {**COUNTS, expected: 1}


@pytest.mark.usefixtures("fixed_states")
def test_scenario_fails_if_common_pool_has_fewer_dates_than_cases(
    live_publish: Callable[[Sequence[Row]], DataAccess], config: Config
) -> None:
    start = _day("2026-02-01")
    rows = [((start + i * DAY).date(), 111.0, 100.0, 100.0) for i in range(68)]
    access = live_publish(rows)
    scenarios = []
    for i in range(21):
        created = start + (1 + 2 * i) * DAY
        expiry = created + (48 if i == 0 else 2) * DAY
        scenarios.append(_scenario(created.date().isoformat(), expiry.date().isoformat()))

    # All 21 resolve at their first eligible touch. The longest case has
    # 47 closes after entry, leaving exactly 20 dates in the shared pool.
    with pytest.raises(ComparatorError, match="more cases than pool dates"):
        comparator.compare_scenarios(
            access, _snapshot(live_publish), config, _family(), scenarios, start + 68 * DAY, 4
        )


@pytest.mark.usefixtures("fixed_states")
def test_scenario_after_resolution_before_expiry_is_kept(
    live_publish: Callable[[Sequence[Row]], DataAccess], config: Config
) -> None:
    access = live_publish(_rows({"2026-03-03": (111, 100, 100), "2026-03-07": (111, 100, 100)}))
    first = _scenario("2026-03-01", "2026-03-11")
    second = _scenario("2026-03-05", "2026-03-15")
    result = comparator.compare_scenarios(
        access, _snapshot(live_publish), config, _family(), [second, first], _day("2026-12-01"), 4
    )
    assert result.counts == dict(COUNTS, used=2)
    assert result.details["observed"] == 1


@dataclass(frozen=True)
class _Bar:
    start: datetime
    end: datetime
    high: float
    low: float
    close: float


def _reference_weeks(bars: list[_Bar]) -> dict[datetime, _Bar]:
    weeks = {}
    for index, bar in enumerate(bars):
        week = bars[index : index + 7]
        if bar.start.weekday() == 0 and len(week) == 7:
            last = week[-1]
            weeks[last.end] = _Bar(
                bar.start,
                last.end,
                max(day.high for day in week),
                min(day.low for day in week),
                last.close,
            )
    return weeks


def _reference_hit(
    bars: list[_Bar],
    weeks: dict[datetime, _Bar],
    entry: int,
    horizon: int,
    target: float,
    stop: float,
    rule: Invalidation,
) -> tuple[bool, datetime | None]:
    entry_bar = bars[entry]
    up = rule.op == "below"
    for bar in bars[entry + 1 : entry + 1 + horizon]:
        stop_bar = bar if rule.timeframe == "1d" else weeks.get(bar.end)
        if stop_bar is not None and (rule.field == "close" or stop_bar.start >= entry_bar.end):
            price = {"close": stop_bar.close, "high": stop_bar.high, "low": stop_bar.low}[
                rule.field
            ]
            ratio = price / entry_bar.close
            if (up and ratio < stop) or (not up and ratio > stop):
                return False, bar.end
        if (up and bar.high / entry_bar.close >= target) or (
            not up and bar.low / entry_bar.close <= target
        ):
            return True, bar.end
    return False, None


def _slow_reference(
    access: DataAccess,
    rows: list[Row],
    scenarios: list[Scenario],
    until: datetime,
) -> tuple[dict[str, int], list[bool], list[float]]:
    daily = []
    for label, high, low, close in rows:
        start = _day(label.isoformat())
        daily.append(_Bar(start, start + DAY, high, low, close))
    before, after = access.holdout
    # The fixture has a continuous UTC day grid, and complete weeks start on Monday.
    if any(s.branches[0].invalidation.timeframe == "1w" for s in scenarios):
        after += (-after.weekday() % 7) * DAY
    pre = [bar for bar in daily if bar.end <= before]
    forward = [bar for bar in daily if bar.start >= after and bar.end <= until]
    segments = (pre, forward)
    weeks = [_reference_weeks(bars) for bars in segments]

    pool_dates, pool_entries = [], []
    for segment, bars in enumerate(segments):
        for index, bar in enumerate(bars[:-1]):
            pool_dates.append(bar.end + LAG)
            # With zero delay and continuous daily bars, the next bar supplies the fill.
            pool_entries.append((segment, index + 1))
    pools = defaultdict(list)
    for cell, entry in zip(match_states(access, SERIES, pool_dates), pool_entries, strict=True):
        if cell is not None:
            pools[cell].append(entry)

    ordered = sorted(scenarios, key=lambda scenario: scenario.created_at)
    states = match_states(access, SERIES, [scenario.created_at for scenario in ordered])
    counts = dict(COUNTS)
    open_until = after
    kept = []
    for scenario, cell in zip(ordered, states, strict=True):
        branch = scenario.branches[0]
        if scenario.created_at < open_until:
            counts["overlapping"] += 1
            continue
        if branch.expiry > forward[-1].end:
            counts["unfinished"] += 1
            continue
        entry = next(
            (index for index, bar in enumerate(forward) if bar.end > scenario.created_at), None
        )
        if entry is None:
            counts["not_enterable"] += 1
            continue
        horizon = sum(bar.end <= branch.expiry for bar in forward[entry + 1 :])
        close = forward[entry].close
        rule = branch.invalidation
        target, stop = branch.targets[0].price, rule.price
        assert target is not None and stop is not None
        straddles = stop < close < target if rule.op == "below" else target < close < stop
        if not horizon or not straddles:
            counts["not_enterable"] += 1
            continue
        if (
            cell is None
            or sum(fill + horizon < len(segments[segment]) for segment, fill in pools[cell]) < 20
        ):
            counts["no_match"] += 1
            continue
        hit, resolved = _reference_hit(
            forward,
            weeks[1],
            entry,
            horizon,
            target / close,
            stop / close,
            rule,
        )
        open_until = resolved or branch.expiry
        counts["used"] += 1
        kept.append((cell, horizon, target / close, stop / close, rule, hit))

    longest: dict[tuple[str, str], int] = {}
    for cell, horizon, *_ in kept:
        longest[cell] = max(longest.get(cell, 0), horizon)

    observed, baselines = [], []
    for cell, horizon, target, stop, rule, hit in kept:
        random_hits = []
        for segment, entry in pools[cell]:
            if entry + longest[cell] < len(segments[segment]):
                result, _ = _reference_hit(
                    segments[segment],
                    weeks[segment],
                    entry,
                    horizon,
                    target,
                    stop,
                    rule,
                )
                random_hits.append(result)
        observed.append(hit)
        baselines.append(mean(random_hits))
    # The fixture must exercise several kept states for cell mix-ups to be detectable.
    assert len(longest) >= 3
    return counts, observed, baselines


@pytest.mark.parametrize("timeframe", ["1d", "1w"])
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("stop_frames", ["1d", "1w", "mixed"])
def test_scenario_matches_slow_reference(
    live_publish: Callable[[Sequence[Row]], DataAccess],
    config: Config,
    timeframe: str,
    direction: str,
    stop_frames: str,
) -> None:
    rng = np.random.default_rng(538)
    start, until = _day("2020-01-01"), _day("2026-11-30")
    days = (until - start).days
    sigma = np.where(np.arange(days) // 91 % 2 == 0, 0.009, 0.024)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.00015, sigma)))
    rows = [
        (
            (start + index * DAY).date(),
            float(close * rng.uniform(1, 1.015)),
            float(close * rng.uniform(0.985, 1)),
            float(close),
        )
        for index, close in enumerate(closes)
    ]
    access = live_publish(rows)
    scenarios = []
    sign = 1 if direction == "up" else -1
    for i, index in enumerate(range((_day("2026-02-02") - start).days, days, 13)):
        created = rows[index][0]
        expiry = created + (4 + i % 9) * DAY
        frame = ("1d" if i % 2 else "1w") if stop_frames == "mixed" else stop_frames
        # The fixture's decision at 00:10 fills on the close of its UTC calendar day.
        close = rows[index][3]
        target = close * (1 + sign * rng.uniform(0.007, 0.055))
        stop = close * (1 - sign * rng.uniform(0.008, 0.045))
        rule = Invalidation("close", "below" if sign == 1 else "above", frame, price=stop)
        scenarios.append(
            replace(
                _scenario(created.isoformat(), expiry.isoformat(), rule, (Target(price=target),)),
                timeframe=timeframe,
            )
        )

    counts, observed, baselines = _slow_reference(access, rows, scenarios, until)
    result = comparator.compare_scenarios(
        access, _snapshot(live_publish), config, _family(timeframe), scenarios[::-1], until, 13
    )
    assert result.counts == counts
    assert result.n_independent == len(observed)
    assert result.details["observed"] == pytest.approx(mean(observed))
    assert result.details["baseline"] == pytest.approx(mean(baselines))


@pytest.mark.parametrize("timeframe", ["1d", "1w"])
def test_practice_matches_backdated_rule(
    live_publish: Callable[[Sequence[Row]], DataAccess],
    timeframe: str,
) -> None:
    from tt.chartbook.replay import is_practice, latest_available_at

    snapshot = _snapshot(live_publish)("S1")
    bars = snapshot.bars(SERIES, timeframe)
    latest = bars["available_at"].max()
    assert isinstance(latest, datetime)
    for own_bars in (bars, bars.clear()):
        for as_of in (latest - LAG, latest, latest + LAG):
            expected = any(stamp > as_of for stamp in own_bars["available_at"])
            assert is_practice(as_of, latest_available_at(own_bars)) == expected
