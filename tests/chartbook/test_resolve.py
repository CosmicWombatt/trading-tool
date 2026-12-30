from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path
from shutil import copytree
from threading import Barrier
from typing import Literal

import duckdb
import numpy as np
import polars as pl
import pytest

from tt.access import DataAccess
from tt.calendar import session_bounds
from tt.chartbook.scenarios import (
    Anchor,
    Branch,
    Invalidation,
    Resolution,
    Scenario,
    ScenarioStore,
    Target,
)
from tt.config import Config, Series, load_config
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA, _aggregate
from tt.validate import scenario as scorer
from tt.validate.outcomes import load_prices

SERIES = "BTC.spot.bitstamp"
DAY = timedelta(days=1)
HOUR = timedelta(hours=1)
LAG = timedelta(minutes=5)


def day(day_of_month: int) -> datetime:
    return datetime(2026, 1, day_of_month, tzinfo=UTC)


SAVED = day(5) + timedelta(hours=10)
NOW = day(20)
EXPIRY = day(19)
DAILY_STOP = Invalidation("low", "below", "1d", price=90)
type OHLC = tuple[float, float, float]
type DailyRow = tuple[date, float | None, float | None, float | None]
type Publish = Callable[[Sequence[DailyRow], str], DataAccess]


def rows(changes: dict[int, OHLC], last: int, missing: tuple[int, ...] = ()) -> list[DailyRow]:
    return [
        (day(index).date(), *changes.get(index, (105, 95, 100)))
        for index in range(5, last + 1)
        if index not in missing
    ]


def setup(
    rule: Invalidation = DAILY_STOP,
    targets: tuple[Target, ...] = (Target(price=120),),
    expiry: datetime = EXPIRY,
) -> Scenario:
    return Scenario(
        SAVED,
        "owner",
        "BTC",
        SERIES,
        "1d",
        "own",
        day(5) + LAG,
        "manual",
        "",
        (),
        (Branch("primary", True, rule, targets, expiry),),
    )


@pytest.fixture
def config() -> Config:
    return load_config(Path(__file__).parents[2])


class Record:
    def __init__(self, root: Path, publish: Publish, config: Config) -> None:
        self.root = root
        self.publish = publish
        self.config = config
        self.db = root / "tt.duckdb"
        self.store = ScenarioStore(
            self.db, config.settings.holdout_start, config.settings.holdout_end
        )
        self.add_snapshot("own", [(day(4).date(), 105, 95, 100)])

    def add_snapshot(self, name: str, daily: Sequence[DailyRow]) -> DataAccess:
        source = self.publish(daily, SERIES).data_root / "curated/snapshots/S1"
        copytree(source, self.root / "curated/snapshots" / name)
        snapshot.publish(self.root, name)
        return DataAccess("live", self.root)

    def add_curated(self, name: str, series: Series, daily: Sequence[DailyRow]) -> None:
        """Publish daily rows with the weekly and monthly bars that curation makes of them."""
        calendar = self.config.bar_calendar(series.calendar)
        bars = []
        for label, high, low, close in daily:
            start, end = session_bounds(label, series.session)
            bars.append((start, end, label, close, high, low, close, 1.0, end + LAG, "ok"))
        columns = [name for name in BARS_SCHEMA.names() if name not in ("series_id", "timeframe")]
        frame = pl.DataFrame(bars, schema={c: BARS_SCHEMA[c] for c in columns}, orient="row")
        frames = {"1d": frame} | {t: _aggregate(frame, t, series, calendar) for t in ("1w", "1M")}
        path = self.root / "curated/snapshots" / name
        copytree(self.root / "curated/snapshots/own", path)
        pl.concat(
            f.with_columns(series_id=pl.lit(series.id), timeframe=pl.lit(t)).select(
                BARS_SCHEMA.names()
            )
            for t, f in frames.items()
        ).write_parquet(path / "bars.parquet")
        snapshot.publish(self.root, name)

    def resolve(self, now: datetime = NOW) -> list[str]:
        from tt.chartbook.resolve import resolve_scenarios

        access = DataAccess("live", self.root)
        return list(resolve_scenarios(self.store, access, self.config, now))

    def resolutions(self) -> list[tuple[object, ...]]:
        with duckdb.connect(str(self.db)) as connection:
            connection.execute("SET TimeZone = 'UTC'")
            return connection.execute(
                "SELECT * FROM scenario_resolutions ORDER BY scenario_id, branch_position"
            ).fetchall()


@pytest.fixture
def record(tmp_path: Path, publish: Publish, config: Config) -> Record:
    return Record(tmp_path / "data", publish, config)


@pytest.mark.parametrize(
    ("changes", "rule", "last", "expected"),
    [
        ({7: (121, 99, 110)}, DAILY_STOP, 10, ("target_hit", "1d", 7, 8, 120)),
        ({7: (120, 99, 110)}, DAILY_STOP, 10, ("target_hit", "1d", 7, 8, 120)),
        ({7: (105, 90, 100)}, DAILY_STOP, 10, None),
        ({7: (105, 89.99, 100)}, DAILY_STOP, 10, ("invalidated", "1d", 7, 8, 90)),
        ({5: (125, 85, 100)}, DAILY_STOP, 10, None),
        ({5: (125, 95, 121)}, DAILY_STOP, 10, ("target_hit", "1d", 5, 6, 120)),
        ({5: (105, 85, 89)}, DAILY_STOP, 10, ("invalidated", "1d", 5, 6, 90)),
        (
            {5: (105, 85, 89)},
            replace(DAILY_STOP, field="close"),
            10,
            ("invalidated", "1d", 5, 6, 90),
        ),
        ({8: (121, 89, 100)}, DAILY_STOP, 10, ("invalidated", "1d", 8, 9, 90)),
        (
            {8: (105, 79, 80), 11: (105, 94, 95)},
            replace(DAILY_STOP, field="close", timeframe="1w"),
            11,
            None,
        ),
        (
            {11: (105, 88, 89)},
            replace(DAILY_STOP, field="close", timeframe="1w"),
            11,
            ("invalidated", "1w", 5, 12, 90),
        ),
        (
            {11: (120, 88, 89)},
            replace(DAILY_STOP, field="close", timeframe="1w"),
            11,
            ("invalidated", "1w", 5, 12, 90),
        ),
        ({8: (105, 80, 100)}, replace(DAILY_STOP, timeframe="1w"), 11, None),
        (
            {14: (105, 89, 100)},
            replace(DAILY_STOP, timeframe="1w"),
            18,
            ("invalidated", "1w", 12, 19, 90),
        ),
        (
            {14: (105, 89, 100), 16: (120, 95, 100)},
            replace(DAILY_STOP, timeframe="1w"),
            18,
            ("target_hit", "1d", 16, 17, 120),
        ),
        ({}, DAILY_STOP, 18, ("expired", "1d", 18, 19, 100)),
        ({}, DAILY_STOP, 17, None),
        ({19: (121, 89, 100)}, DAILY_STOP, 19, ("expired", "1d", 18, 19, 100)),
    ],
)
def test_daily_and_weekly_resolution(
    record: Record,
    changes: dict[int, OHLC],
    rule: Invalidation,
    last: int,
    expected: tuple[str, str, int, int, float] | None,
) -> None:
    record.store.save(setup(rule))
    current = record.add_snapshot("current", rows(changes, last))
    messages = record.resolve(day(20) + LAG)
    scenario = record.store.get("S0001")
    if expected is None:
        assert messages[0] == "S0001 primary: still open"
        assert scenario.status == scenario.branches[0].status == "open"
        assert record.resolutions() == []
    else:
        outcome, frame, start, end, price = expected
        assert scenario.status == "resolved"
        assert scenario.branches[0].status == outcome
        assert record.resolutions() == [
            (
                "S0001",
                0,
                outcome,
                frame,
                day(start),
                day(end),
                price,
                current.snapshot_id,
                day(20) + LAG,
            )
        ]


def test_bar_counts_only_once_available(record: Record) -> None:
    record.store.save(setup())
    record.add_snapshot("current", rows({7: (121, 99, 110)}, 8))
    assert record.resolve(day(8))[0] == "S0001 primary: still open"
    record.resolve(day(8) + LAG)
    assert record.resolutions()[0][2:7] == ("target_hit", "1d", day(7), day(8), 120)


def test_legacy_expiry_is_used_as_stored(record: Record) -> None:
    record.store.save(setup(expiry=EXPIRY - timedelta(microseconds=1)))
    record.add_snapshot("current", rows({18: (121, 89, 107), 17: (105, 95, 104)}, 18))
    record.resolve()
    assert record.resolutions()[0][2:7] == ("expired", "1d", day(17), day(18), 104)


def test_down_chooses_nearest_target(record: Record) -> None:
    record.store.save(
        setup(Invalidation("high", "above", "1d", price=110), (Target(price=80), Target(price=90)))
    )
    record.add_snapshot("current", rows({7: (105, 89, 100)}, 10))
    record.resolve()
    assert record.resolutions()[0][2:7] == ("target_hit", "1d", day(7), day(8), 90)


@pytest.mark.parametrize(
    ("up", "stop_hit", "bar", "expected"),
    [
        (True, False, (118, 95, 100), 118),
        (True, True, (105, 87, 100), 88),
        (False, False, (105, 82, 100), 82),
        (False, True, (113, 95, 100), 112),
    ],
)
def test_zone_edges(record: Record, up: bool, stop_hit: bool, bar: OHLC, expected: float) -> None:
    rule = Invalidation("low" if up else "high", "below" if up else "above", "1d", anchor_id="S")
    target = (118, 125) if up else (75, 82)
    stop = (88, 92) if up else (108, 112)
    anchors = (
        Anchor("T", "zone", "", day(4), target[0], day(5), target[1]),
        Anchor("S", "zone", "", day(4), stop[0], day(5), stop[1]),
    )
    record.store.save(replace(setup(rule, (Target(anchor_id="T"),)), anchors=anchors))
    record.add_snapshot("current", rows({7: bar}, 10))
    record.resolve()
    assert record.resolutions()[0][2:7] == (
        "invalidated" if stop_hit else "target_hit",
        "1d",
        day(7),
        day(8),
        expected,
    )


def test_branches_resolve_independently_and_results_are_final(record: Record) -> None:
    scenario = setup()
    alternate = replace(
        scenario.branches[0], label="alternate", is_primary=False, targets=(Target(price=130),)
    )
    record.store.save(replace(scenario, branches=(*scenario.branches, alternate)))
    record.add_snapshot("first", rows({7: (121, 99, 110)}, 10))
    record.resolve()
    assert record.store.get("S0001").status == "open"
    assert [branch.status for branch in record.store.get("S0001").branches] == [
        "target_hit",
        "open",
    ]
    assert len(record.resolutions()) == 1

    record.add_snapshot("second", rows({7: (121, 99, 110), 9: (131, 95, 110)}, 10))
    record.resolve()
    assert record.store.get("S0001").status == "resolved"
    prior = record.resolutions()
    assert [row[7] for row in prior] == ["first", "second"]
    database = record.db.read_bytes()
    record.resolve(NOW + DAY)
    assert record.db.read_bytes() == database
    record.add_snapshot("revision", rows({7: (110, 99, 110)}, 10))
    record.resolve(NOW + 2 * DAY)
    assert record.resolutions() == prior
    assert record.db.read_bytes() == database


@pytest.mark.parametrize(("touch", "expected"), [(7, "target_hit"), (9, "open"), (None, "open")])
def test_gap_only_blocks_when_before_decision(
    record: Record, touch: int | None, expected: str
) -> None:
    record.store.save(setup())
    record.add_snapshot("gap", rows({touch: (121, 95, 110)} if touch else {}, 18, (8,)))
    lines = record.resolve()
    assert record.store.get("S0001").branches[0].status == expected
    if expected == "open":
        assert "2026-01-08" in lines[0]
        assert record.resolutions() == []


def test_gap_on_the_last_day_before_expiry_blocks_expired(record: Record) -> None:
    record.store.save(setup())
    record.add_snapshot("gap", rows({}, 19, (18,)))
    assert "missing sessions 2026-01-18" in record.resolve(day(20) + LAG)[0]
    assert record.resolutions() == []


def test_missing_weekly_bar_blocks_a_final_result(record: Record) -> None:
    record.store.save(setup(replace(DAILY_STOP, field="close", timeframe="1w")))
    record.add_snapshot("current", rows({11: (105, 79, 80), 14: (121, 95, 110)}, 18))
    path = record.root / "curated/snapshots/current/bars.parquet"
    complete = pl.read_parquet(path)
    complete.filter(pl.col("timeframe") != "1w").write_parquet(path)
    line = record.resolve()[0]
    assert "still open" in line and "missing 1w bars 2026-01-05" in line
    assert record.resolutions() == []

    complete.write_parquet(path)
    record.resolve()
    assert record.resolutions()[0][2:7] == ("invalidated", "1w", day(5), day(12), 90)


def test_monthly_close_decides_at_month_end(record: Record) -> None:
    february = datetime(2026, 2, 1, tzinfo=UTC)
    rule = replace(DAILY_STOP, field="close", timeframe="1M")
    record.store.save(setup(rule, expiry=february + 9 * DAY))
    # Start on 1 January so that the month has a whole bar.
    daily: list[DailyRow] = [
        ((day(1) + index * DAY).date(), 105, 85, 89 if index in (10, 30) else 100)
        for index in range(33)
    ]
    btc = record.config.instruments["BTC"].series[SERIES]
    record.add_curated("early", btc, daily[:30])
    assert record.resolve(day(31))[0] == "S0001 primary: still open"
    record.add_curated("current", btc, daily)
    record.resolve(february + 3 * DAY)
    assert record.resolutions()[0][2:7] == ("invalidated", "1M", day(1), february, 90)


def test_weekend_and_holiday_are_not_gaps(record: Record) -> None:
    instrument = next(
        item for item in record.config.instruments.values() if "XAU.tradable.GLD" in item.series
    )
    series = instrument.series["XAU.tradable.GLD"]
    # Weekdays from 5 to 23 January, without Martin Luther King Jr. Day on the 19th.
    dates = [day(n).date() for n in range(5, 24) if day(n).weekday() < 5 and n != 19]
    record.add_curated("gld-own", series, [(day(2).date(), 105, 95, 100)])
    record.add_curated("gld", series, [(d, 121 if d.day == 22 else 105, 95, 100) for d in dates])
    record.store.save(
        replace(
            setup(replace(DAILY_STOP, field="close", timeframe="1w"), expiry=day(30)),
            instrument=instrument.id,
            series_id=series.id,
            snapshot_id="gld-own",
        )
    )
    lines = record.resolve(day(28))
    assert lines[0] == "S0001 primary: target hit at 120 on 2026-01-22 (1d bar)"
    assert record.resolutions()[0][5] == session_bounds(date(2026, 1, 22), series.session)[1]


def test_week_ends_with_its_last_session_when_saved_and_expiring_at_weekends(
    record: Record,
) -> None:
    instrument = next(
        item for item in record.config.instruments.values() if "XAU.tradable.GLD" in item.series
    )
    series = instrument.series["XAU.tradable.GLD"]
    # Saved on Saturday 10 January and expiring on Saturday the 24th; Monday the 19th is a holiday.
    dates = [day(n).date() for n in range(5, 28) if day(n).weekday() < 5 and n != 19]
    record.add_curated("gld-own", series, [(d, 105, 95, 100) for d in dates if d.day < 10])
    record.add_curated("gld", series, [(d, 105, 95, 100) for d in dates if d.day > 10])
    record.store.save(
        replace(
            setup(replace(DAILY_STOP, field="close", timeframe="1w"), expiry=day(24) + 12 * HOUR),
            created_at=day(10) + 12 * HOUR,
            as_of=day(10) + 6 * HOUR,
            instrument=instrument.id,
            series_id=series.id,
            snapshot_id="gld-own",
        )
    )
    path = record.root / "curated/snapshots/gld/bars.parquet"
    complete = pl.read_parquet(path)
    last_week = (pl.col("timeframe") == "1w") & (pl.col("label_date") == day(19).date())
    complete.filter(~last_week).write_parquet(path)
    assert "still open (missing 1w bars 2026-01-19)" in record.resolve(day(29))[0]
    assert record.resolutions() == []

    complete.write_parquet(path)
    assert "expired at 100 on 2026-01-23" in record.resolve(day(29))[0]


def test_unreadable_records_do_not_stop_the_others(record: Record) -> None:
    ids = [record.store.save(setup()) for _ in range(3)]
    copytree(record.root / "curated/snapshots/own", record.root / "curated/snapshots/broken")
    (record.root / "curated/snapshots/broken/bars.parquet").write_bytes(b"not parquet")
    with duckdb.connect(str(record.db)) as connection:
        connection.execute(
            "UPDATE scenarios SET snapshot_id = 'broken' WHERE scenario_id = ?", [ids[0]]
        )
        connection.execute(
            "UPDATE scenario_branches SET invalidation_field = 'odd' WHERE scenario_id = ?",
            [ids[1]],
        )
    record.add_snapshot("current", rows({7: (121, 95, 110)}, 10))
    lines = record.resolve()
    assert "still open" in lines[0] and "still open" in lines[1]
    assert [row[0] for row in record.resolutions()] == [ids[2]]


def test_recorded_results_are_reported_before_a_later_write_fails(
    record: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tt.chartbook.resolve import resolve_scenarios

    for _ in range(2):
        record.store.save(setup())
    record.add_snapshot("current", rows({7: (121, 95, 110)}, 10))
    write = ScenarioStore.record_resolution

    def fail_second(
        self: ScenarioStore, scenario_id: str, position: int, result: Resolution
    ) -> bool:
        if scenario_id == "S0002":
            raise duckdb.IOException("locked")
        return write(self, scenario_id, position, result)

    monkeypatch.setattr(ScenarioStore, "record_resolution", fail_second)
    lines = []
    with pytest.raises(duckdb.IOException):
        for line in resolve_scenarios(
            record.store, DataAccess("live", record.root), record.config, NOW
        ):
            lines.append(line)
    assert lines == ["S0001 primary: target hit at 120 on 2026-01-07 (1d bar)"]


def test_gap_on_save_day_is_detected(record: Record) -> None:
    record.store.save(setup())
    record.add_snapshot("gap", rows({7: (121, 95, 110)}, 10, (5,)))
    assert "2026-01-05" in record.resolve()[0]
    assert record.resolutions() == []


def test_gap_before_expiry_with_no_eligible_daily_bar(record: Record) -> None:
    record.store.save(setup(expiry=day(6)))
    record.add_snapshot("gap", rows({}, 7, (5,)))
    assert "missing sessions 2026-01-05" in record.resolve()[0]
    assert record.resolutions() == []


def test_resolution_respects_the_live_outcome_guard(record: Record) -> None:
    as_of = datetime(2021, 12, 31, 0, 5, tzinfo=UTC)
    record.add_snapshot("before", [((as_of - DAY).date(), 105, 95, 100)])
    record.store.save(
        replace(
            setup(),
            created_at=datetime(2025, 12, 31, 10, tzinfo=UTC),
            as_of=as_of,
            snapshot_id="before",
        )
    )
    record.add_snapshot("current", rows({7: (121, 95, 110)}, 10))
    assert "Outcome window overlaps the holdout" in record.resolve()[0]
    assert record.resolutions() == []


def test_two_resolvers_cannot_replace_a_result(
    record: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    record.store.save(setup())
    record.add_snapshot("current", rows({7: (121, 95, 110)}, 10))
    ready = Barrier(2, timeout=10)
    write = ScenarioStore.record_resolution

    def wait_for_other_writer(
        self: ScenarioStore, scenario_id: str, position: int, result: Resolution
    ) -> bool:
        ready.wait()
        return write(self, scenario_id, position, result)

    monkeypatch.setattr(ScenarioStore, "record_resolution", wait_for_other_writer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        messages = list(pool.map(record.resolve, (NOW, NOW + DAY)))
    assert sorted(lines[-1] for lines in messages) == [
        "0 resolved, 0 still open, 0 practice",
        "1 resolved, 0 still open, 0 practice",
    ]
    assert sum("already resolved" in lines[0] for lines in messages) == 1
    (result,) = record.resolutions()
    assert result[2:7] == ("target_hit", "1d", day(7), day(8), 120)
    assert result[-1] in (NOW, NOW + DAY)
    assert record.store.get("S0001").status == "resolved"


def test_practice_and_legacy_records_do_not_prevent_other_resolutions(record: Record) -> None:
    record.add_snapshot("practice", rows({}, 6))
    ids = [record.store.save(setup()) for _ in range(6)]
    with duckdb.connect(str(record.db)) as connection:
        # The legacy records predate save-time validation.
        connection.execute(
            "UPDATE scenarios SET snapshot_id = 'practice' WHERE scenario_id = ?", [ids[0]]
        )
        for scenario_id, shape in zip(ids[1:3], ("trendline", "window"), strict=True):
            connection.execute(
                "INSERT INTO anchors VALUES (?, 0, 'old', ?, '', ?, 120, ?, 125)",
                [scenario_id, shape, day(4), day(5)],
            )
            connection.execute(
                "UPDATE scenario_branches SET targets = [{'price': NULL, 'anchor_id': 'old'}] "
                "WHERE scenario_id = ?",
                [scenario_id],
            )
        connection.execute(
            "UPDATE scenario_branches SET targets = [{'price': 85, 'anchor_id': NULL}] "
            "WHERE scenario_id = ?",
            [ids[3]],
        )
        connection.execute(
            "UPDATE scenarios SET snapshot_id = 'gone' WHERE scenario_id = ?", [ids[4]]
        )

    record.add_snapshot("current", rows({7: (121, 95, 110)}, 10))
    lines = record.resolve()
    assert lines[0] == "S0001: practice, replay only"
    for line, reason in zip(
        lines[1:5], ("trendline", "window", "wrong side", "snapshot"), strict=True
    ):
        assert "still open" in line and reason in line
    assert [row[0] for row in record.resolutions()] == [ids[5]]
    assert [s.status for s in record.store.list()] == ["open"] * 5 + ["resolved"]


def test_agrees_with_scorer_on_seeded_paths(record: Record) -> None:
    rng = np.random.default_rng(572)
    fields: tuple[Literal["close", "high", "low"], ...] = ("close", "high", "low")
    variants = list(product((True, False), ("1d", "1w"), fields))
    daily: list[DailyRow] = []
    cases: list[tuple[datetime, Scenario]] = []
    for path in range(240):
        start = day(5) + 14 * path * DAY
        weekday = path % 5
        saved = start + weekday * DAY + timedelta(hours=10)
        expiry = start + 14 * DAY
        for offset in range(14):
            close = float(rng.uniform(91, 109)) if offset != weekday else 100.0
            high = close + float(rng.uniform(0, 8))
            low = close - float(rng.uniform(0, 8))
            daily.append(((start + offset * DAY).date(), high, low, close))

        up, frame, field = variants[path % len(variants)]
        sign = 1 if up else -1
        target = 100 + sign * float(rng.uniform(2, 21))
        stop = 100 - sign * float(rng.uniform(2, 16))
        rule = Invalidation(field, "below" if up else "above", frame, price=stop)
        scenario = replace(setup(rule, (Target(price=target),), expiry), created_at=saved)
        cases.append((start, scenario))
        record.store.save(scenario)

    current = record.add_snapshot("paths", daily)
    expected = []
    for start, scenario in cases:
        branch = scenario.branches[0]
        frame = branch.invalidation.timeframe
        prices = load_prices(current, SERIES, "1d", start, branch.expiry)
        segment = scorer._Segment(prices, {frame: scorer.ScenarioBars.load(current, prices, frame)})
        entry = next(i for i, end in enumerate(prices.daily_end) if end > scenario.created_at)
        close = prices.close[entry]
        end = prices.daily_end.index(branch.expiry)
        levels = scorer.scenario_levels(scenario, branch)
        assert levels != "unsupported"
        stop, target = levels.stop_price, levels.target_prices[0]
        assert (stop < close < target) if levels.up else (target < close < stop)
        hit, resolved = scorer._hit(segment, entry, end, target / close, stop / close, levels)
        outcome = "target_hit" if hit else "expired" if resolved is None else "invalidated"
        expected.append((outcome, resolved))

    record.resolve(cases[-1][1].branches[0].expiry + LAG)
    resolved_rows = record.resolutions()
    assert len(resolved_rows) == 240
    assert {outcome for outcome, _ in expected} == {"target_hit", "invalidated", "expired"}
    for (outcome, resolved), resolution in zip(expected, resolved_rows, strict=True):
        assert resolution[2] == outcome
        if resolved is not None:
            assert resolution[5] == resolved


def test_old_database_opens_and_resolves(record: Record) -> None:
    with duckdb.connect(str(record.db)) as connection:
        connection.execute("""
            CREATE TABLE scenarios (
                scenario_id VARCHAR PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL,
                author VARCHAR NOT NULL, instrument VARCHAR NOT NULL, series_id VARCHAR NOT NULL,
                timeframe VARCHAR NOT NULL, snapshot_id VARCHAR NOT NULL,
                as_of TIMESTAMPTZ NOT NULL,
                method VARCHAR NOT NULL, thesis VARCHAR NOT NULL, status VARCHAR NOT NULL,
                promoted_family VARCHAR
            );
            CREATE TABLE anchors (
                scenario_id VARCHAR NOT NULL REFERENCES scenarios (scenario_id),
                anchor_position INTEGER NOT NULL, anchor_id VARCHAR NOT NULL, type VARCHAR NOT NULL,
                label VARCHAR NOT NULL, time_1 TIMESTAMPTZ, price_1 DOUBLE,
                time_2 TIMESTAMPTZ, price_2 DOUBLE,
                PRIMARY KEY (scenario_id, anchor_position), UNIQUE (scenario_id, anchor_id)
            );
            CREATE TABLE scenario_branches (
                scenario_id VARCHAR NOT NULL REFERENCES scenarios (scenario_id),
                branch_position INTEGER NOT NULL, label VARCHAR NOT NULL,
                is_primary BOOLEAN NOT NULL,
                invalidation_field VARCHAR NOT NULL, invalidation_op VARCHAR NOT NULL,
                invalidation_timeframe VARCHAR NOT NULL, invalidation_price DOUBLE,
                invalidation_anchor_id VARCHAR,
                targets STRUCT(price DOUBLE, anchor_id VARCHAR)[] NOT NULL,
                expiry TIMESTAMPTZ NOT NULL, status VARCHAR NOT NULL,
                PRIMARY KEY (scenario_id, branch_position)
            );
            CREATE TABLE scenario_signals (
                scenario_id VARCHAR PRIMARY KEY REFERENCES scenarios (scenario_id),
                family_id VARCHAR NOT NULL, variant_id VARCHAR NOT NULL, signal VARCHAR NOT NULL,
                params JSON NOT NULL, signal_at TIMESTAMPTZ NOT NULL,
                horizon_bars INTEGER, confirm_bars INTEGER
            );
            INSERT INTO scenarios VALUES (
                'S0001', '2026-01-05 10:00Z', 'owner', 'BTC', 'BTC.spot.bitstamp', '1d',
                'own', '2026-01-05 00:05Z', 'manual', '', 'open', NULL
            );
            INSERT INTO scenario_branches VALUES (
                'S0001', 0, 'primary', TRUE, 'low', 'below', '1d', 90, NULL,
                [{'price': 120, 'anchor_id': NULL}], '2026-01-19 00:00Z', 'open'
            );
        """)
    assert record.store.list() == [replace(setup(), scenario_id="S0001")]
    record.add_snapshot("current", rows({7: (121, 95, 110)}, 10))
    record.resolve()
    assert record.store.get("S0001").status == "resolved"
    assert record.resolutions()[0][2:7] == ("target_hit", "1d", day(7), day(8), 120)


def test_failed_write_rolls_back_resolution_and_status(record: Record) -> None:
    saved = record.store.save(setup())
    record.add_snapshot("current", rows({7: (121, 95, 110)}, 10))
    # Reject the evidence insert after the branch status update.
    with duckdb.connect(str(record.db)) as connection:
        connection.execute("""
            CREATE INDEX fail_evidence ON scenario_resolutions (
                (CAST(CASE WHEN price = 120 THEN 'forced failure' ELSE '1' END AS INTEGER))
            )
        """)
    with pytest.raises(duckdb.Error, match="forced failure"):
        record.resolve()
    assert record.resolutions() == []
    assert record.store.get(saved).status == record.store.get(saved).branches[0].status == "open"
