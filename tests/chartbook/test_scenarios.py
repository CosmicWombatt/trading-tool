from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pytest

from tt.chartbook import scenarios
from tt.chartbook.overlays import OverlayChoice
from tt.chartbook.replay import HoldoutAsOfError
from tt.chartbook.scenarios import (
    Anchor,
    Branch,
    Invalidation,
    Resolution,
    Scenario,
    ScenarioSignal,
    ScenarioStore,
    Target,
)
from tt.store.snapshot import _ensure_log


def _store(db_path: Path) -> ScenarioStore:
    return ScenarioStore(db_path, date(2022, 1, 1), date(2025, 12, 31))


@pytest.fixture
def store(tmp_path: Path) -> ScenarioStore:
    return _store(tmp_path / "tt.duckdb")


@pytest.fixture
def scenario() -> Scenario:
    return Scenario(
        created_at=datetime(2026, 12, 9, 3, tzinfo=UTC),
        author="owner",
        instrument="BTC",
        series_id="BTC.spot.bitstamp",
        timeframe="1w",
        snapshot_id="abc",
        as_of=datetime(2021, 6, 1, 0, 5, tzinfo=UTC),
        method="manual",
        thesis="range reclaim",
        anchors=(
            Anchor(
                "Z1",
                "zone",
                "range",
                datetime(2021, 5, 10, tzinfo=UTC),
                30000.0,
                datetime(2021, 5, 31, tzinfo=UTC),
                32500.5,
            ),
            Anchor("L1", "level", "resistance", datetime(2021, 4, 12, tzinfo=UTC), 42000.25),
        ),
        branches=(
            Branch(
                "reclaim",
                True,
                Invalidation("close", "below", "1w", anchor_id="Z1"),
                (Target(anchor_id="L1"), Target(price=50000.0)),
                datetime(2021, 9, 1, tzinfo=UTC),
            ),
            Branch(
                "breakdown",
                False,
                Invalidation("close", "above", "1w", price=36000.0),
                (Target(price=25000.0),),
                datetime(2021, 8, 1, tzinfo=UTC),
            ),
        ),
    )


def test_round_trip(store: ScenarioStore, scenario: Scenario) -> None:
    first = replace(scenario, scenario_id="S0001")
    second = replace(scenario, thesis="second thesis")

    assert store.get(store.save(scenario)) == first
    assert store.save(second) == "S0002"
    assert store.list() == [first, replace(second, scenario_id="S0002")]


def test_round_trip_other_anchor_shapes(store: ScenarioStore, scenario: Scenario) -> None:
    zone, level = scenario.anchors
    anchors = (
        replace(level, time_1=None),
        replace(zone, anchor_id="T1", type="trendline", price_2=29000.0),
        replace(zone, anchor_id="P1", type="point", time_2=None, price_2=None),
        replace(zone, anchor_id="W1", type="window", price_1=None, price_2=None),
        zone,
    )
    alternate = replace(scenario.branches[1], status="target_hit")
    scenario = replace(
        scenario,
        anchors=anchors,
        branches=(scenario.branches[0], alternate),
        promoted_family="range_reclaim",
    )

    assert store.get(store.save(scenario)) == replace(scenario, scenario_id="S0001")


def test_reopen(store: ScenarioStore, scenario: Scenario, tmp_path: Path) -> None:
    scenario_id = store.save(scenario)
    del store

    assert _store(tmp_path / "tt.duckdb").get(scenario_id) == replace(
        scenario, scenario_id=scenario_id
    )


def test_as_of_returns_in_utc(store: ScenarioStore, scenario: Scenario) -> None:
    local_time = datetime(2021, 6, 1, 10, 5, tzinfo=timezone(timedelta(hours=10)))

    saved = store.get(store.save(replace(scenario, as_of=local_time)))

    assert saved.as_of == datetime(2021, 6, 1, 0, 5, tzinfo=UTC)
    assert saved.as_of.tzinfo is UTC


def test_save_keeps_snapshot_log(store: ScenarioStore, scenario: Scenario, tmp_path: Path) -> None:
    db_path = tmp_path / "tt.duckdb"
    with duckdb.connect(str(db_path)) as connection:
        _ensure_log(connection)
        connection.execute(
            "INSERT INTO snapshot_log (started_at, finished_at, command, status, snapshot_id) "
            "VALUES (?, ?, 'update', 'ok', 'abc')",
            [scenario.as_of, scenario.created_at],
        )
        before = connection.execute("SELECT * FROM snapshot_log").fetchall()
    assert len(before) == 1

    store.save(scenario)

    with duckdb.connect(str(db_path)) as connection:
        assert connection.execute("SELECT * FROM snapshot_log").fetchall() == before


def _assert_empty(store: ScenarioStore, db_path: Path) -> None:
    assert store.list() == []
    with duckdb.connect(str(db_path)) as connection:
        assert connection.execute("SELECT count(*) FROM anchors").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM scenario_branches").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM scenario_signals").fetchone() == (0,)


def _assert_refused_without_write(store: ScenarioStore, scenario: Scenario, db_path: Path) -> None:
    assert not db_path.exists()
    _assert_empty(store, db_path)
    assert store.save(scenario) == "S0001"


def test_save_refuses_holdout(store: ScenarioStore, scenario: Scenario, tmp_path: Path) -> None:
    invalid = replace(scenario, as_of=datetime(2023, 3, 1, tzinfo=UTC))

    with pytest.raises(HoldoutAsOfError, match="as_of date 2023-03-01 UTC is inside the holdout"):
        store.save(invalid)

    _assert_refused_without_write(store, scenario, tmp_path / "tt.duckdb")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"as_of": datetime(2021, 6, 1, 0, 5)}, "as_of"),
        ({"created_at": datetime(2026, 12, 9, 3)}, "created_at"),
        ({"created_at": datetime(2021, 5, 31, tzinfo=UTC)}, "created_at"),
        ({"scenario_id": "S0003"}, "scenario_id"),
        ({"branches": ()}, "primary"),
    ],
)
def test_save_refuses_invalid_scenario(
    store: ScenarioStore,
    scenario: Scenario,
    tmp_path: Path,
    changes: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        store.save(replace(scenario, **changes))

    _assert_refused_without_write(store, scenario, tmp_path / "tt.duckdb")


@pytest.mark.parametrize(
    ("branch_position", "changes", "message"),
    [
        (0, {"is_primary": False}, "primary"),
        (1, {"is_primary": True}, "primary"),
        (0, {"targets": ()}, "target"),
        (0, {"targets": (Target(anchor_id="X9"),)}, "X9"),
        (0, {"targets": (Target(price=50000.0, anchor_id="L1"),)}, "exactly one"),
        (0, {"targets": (Target(),)}, "exactly one"),
        (0, {"invalidation": Invalidation("close", "below", "1w", anchor_id="X9")}, "X9"),
        (0, {"invalidation": Invalidation("close", "below", "1w")}, "exactly one"),
        (0, {"invalidation": Invalidation("close", "below", "1w", 36000.0, "Z1")}, "exactly one"),
        (0, {"expiry": datetime(2021, 6, 1, 0, 5, tzinfo=UTC)}, "expiry"),
        (0, {"expiry": datetime(2021, 9, 1)}, "expiry"),
    ],
)
def test_save_refuses_invalid_branch(
    store: ScenarioStore,
    scenario: Scenario,
    tmp_path: Path,
    branch_position: int,
    changes: dict[str, object],
    message: str,
) -> None:
    branches = list(scenario.branches)
    branches[branch_position] = replace(branches[branch_position], **changes)

    with pytest.raises(ValueError, match=message):
        store.save(replace(scenario, branches=tuple(branches)))

    _assert_refused_without_write(store, scenario, tmp_path / "tt.duckdb")


@pytest.mark.parametrize(
    ("anchor_position", "changes", "message"),
    [
        (1, {"anchor_id": "Z1"}, "duplicate anchor id"),
        (0, {"price_1": 32500.5}, "zone"),
        (1, {"time_2": datetime(2021, 5, 31, tzinfo=UTC)}, "level"),
        (0, {"type": "window"}, "window"),
        (0, {"time_1": datetime(2021, 5, 10)}, "time_1"),
        (0, {"time_2": datetime(2021, 5, 31)}, "time_2"),
        (0, {"type": "trendline", "time_2": datetime(2021, 5, 10, tzinfo=UTC)}, "trendline"),
        (0, {"type": "point"}, "point"),
    ],
)
def test_save_refuses_invalid_anchor(
    store: ScenarioStore,
    scenario: Scenario,
    tmp_path: Path,
    anchor_position: int,
    changes: dict[str, object],
    message: str,
) -> None:
    anchors = list(scenario.anchors)
    anchors[anchor_position] = replace(anchors[anchor_position], **changes)

    with pytest.raises(ValueError, match=message):
        store.save(replace(scenario, anchors=tuple(anchors)))

    _assert_refused_without_write(store, scenario, tmp_path / "tt.duckdb")


def test_save_rolls_back_partial_branch_write(
    store: ScenarioStore,
    scenario: Scenario,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = replace(scenario, signal=_signal(scenario))
    write_branches = scenarios._write_branches

    def fail_after_one_branch(
        connection: duckdb.DuckDBPyConnection,
        scenario_id: str,
        branches: tuple[Branch, ...],
    ) -> None:
        write_branches(connection, scenario_id, branches[:1])
        raise RuntimeError("branch write failed")

    with monkeypatch.context() as patch:
        patch.setattr(scenarios, "_write_branches", fail_after_one_branch)
        with pytest.raises(RuntimeError, match="branch write failed"):
            store.save(scenario)

    _assert_empty(store, tmp_path / "tt.duckdb")
    assert store.save(scenario) == "S0001"


def test_get_missing_scenario(store: ScenarioStore) -> None:
    with pytest.raises(KeyError, match="S9999"):
        store.get("S9999")


def _signal(scenario: Scenario) -> ScenarioSignal:
    choice = OverlayChoice(
        "F0003",
        "v1",
        "donalt.range_reclaim@1",
        {"range_weeks": 6, "reclaim_within_weeks": 8},
        scenario.series_id,
        "1w",
        13,
        None,
    )
    return ScenarioSignal(choice, scenario.as_of)


def test_round_trip_saved_signal(store: ScenarioStore, scenario: Scenario, tmp_path: Path) -> None:
    signal = _signal(scenario)
    signal_scenario = replace(scenario, method="edited method", signal=signal)
    first = store.save(signal_scenario)
    second = store.save(scenario)
    reopened = _store(tmp_path / "tt.duckdb")
    assert reopened.get(first) == replace(
        signal_scenario, method=signal.choice.signal, scenario_id=first
    )
    assert reopened.get(second).signal is None
    with duckdb.connect(str(tmp_path / "tt.duckdb")) as connection:
        assert connection.execute(
            "SELECT scenario_id, CAST(params AS VARCHAR) FROM scenario_signals"
        ).fetchall() == [(first, '{"range_weeks":6,"reclaim_within_weeks":8}')]


def test_opens_old_schema(store: ScenarioStore, scenario: Scenario, tmp_path: Path) -> None:
    db_path = tmp_path / "tt.duckdb"
    with duckdb.connect(str(db_path)) as connection:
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
                scenario_id VARCHAR REFERENCES scenarios (scenario_id), anchor_position INTEGER,
                anchor_id VARCHAR NOT NULL, type VARCHAR NOT NULL, label VARCHAR NOT NULL,
                time_1 TIMESTAMPTZ, price_1 DOUBLE, time_2 TIMESTAMPTZ, price_2 DOUBLE,
                PRIMARY KEY (scenario_id, anchor_position), UNIQUE (scenario_id, anchor_id)
            );
            CREATE TABLE scenario_branches (
                scenario_id VARCHAR REFERENCES scenarios (scenario_id), branch_position INTEGER,
                label VARCHAR NOT NULL, is_primary BOOLEAN NOT NULL,
                invalidation_field VARCHAR NOT NULL, invalidation_op VARCHAR NOT NULL,
                invalidation_timeframe VARCHAR NOT NULL, invalidation_price DOUBLE,
                invalidation_anchor_id VARCHAR,
                targets STRUCT(price DOUBLE, anchor_id VARCHAR)[] NOT NULL,
                expiry TIMESTAMPTZ NOT NULL, status VARCHAR NOT NULL,
                PRIMARY KEY (scenario_id, branch_position)
            );
            INSERT INTO scenarios VALUES (
                'S0001', '2026-12-09 03:00Z', 'owner', 'BTC', 'BTC.spot.bitstamp', '1w',
                'abc', '2021-06-01 00:05Z', 'manual', 'original', 'open', NULL
            );
            INSERT INTO anchors VALUES (
                'S0001', 0, 'W1', 'window', 'legacy', '2021-06-01 00:00Z', NULL,
                '2021-08-01 00:00Z', NULL
            );
            INSERT INTO scenario_branches VALUES (
                'S0001', 0, 'primary', TRUE, 'close', 'below', '1d', 100, NULL,
                [{'price': NULL, 'anchor_id': 'W1'}], '2021-08-01 00:00Z', 'open'
            );
        """)

    (original,) = store.list()
    assert original.signal is None
    assert original.thesis == "original"
    assert original.branches[0].targets == (Target(anchor_id="W1"),)
    signal = _signal(scenario)
    new = replace(scenario, method=signal.choice.signal, signal=signal)
    assert store.save(new) == "S0002"
    assert store.list() == [original, replace(new, scenario_id="S0002")]


@pytest.mark.parametrize(
    ("invalidation", "targets", "message"),
    [
        (Invalidation("low", "below", "1d", price=100), (Target(anchor_id="W1"),), "window"),
        (Invalidation("low", "below", "1d", anchor_id="W1"), (Target(price=120),), "window"),
        (Invalidation("low", "below", "1d", price=100), (Target(price=95),), "opposite"),
        (
            Invalidation("low", "below", "1d", price=100),
            (Target(price=120), Target(price=95)),
            "opposite",
        ),
        (Invalidation("low", "below", "1d", price=100), (Target(anchor_id="Z1"),), "opposite"),
        (Invalidation("high", "above", "1d", price=100), (Target(anchor_id="Z1"),), "opposite"),
    ],
)
def test_save_refuses_invalid_level_side_or_window(
    store: ScenarioStore,
    scenario: Scenario,
    tmp_path: Path,
    invalidation: Invalidation,
    targets: tuple[Target, ...],
    message: str,
) -> None:
    start, end = scenario.as_of - timedelta(days=1), scenario.as_of
    anchors = (
        Anchor("W1", "window", "", start, None, end),
        Anchor("Z1", "zone", "", start, 95, end, 105),
    )
    branch = replace(scenario.branches[0], invalidation=invalidation, targets=targets)
    with pytest.raises(ValueError, match=message):
        store.save(replace(scenario, anchors=anchors, branches=(branch,)))
    _assert_refused_without_write(store, scenario, tmp_path / "tt.duckdb")


def test_resolutions_are_keyed_by_scenario_and_branch_in_utc(
    store: ScenarioStore, scenario: Scenario
) -> None:
    assert store.resolutions() == {}
    first = store.save(scenario)
    second = store.save(scenario)
    local = timezone(timedelta(hours=10))
    start = datetime(2026, 12, 20, 10, tzinfo=local)
    result = Resolution(
        "target_hit",
        "1d",
        start,
        start + timedelta(days=1),
        42000.25,
        "S2",
        start + timedelta(days=2),
    )
    expired = replace(result, outcome="expired")
    assert store.record_resolution(first, 1, result)
    assert store.record_resolution(second, 0, expired)

    saved = store.resolutions()
    assert saved == {(first, 1): result, (second, 0): expired}
    for resolution in saved.values():
        assert resolution.bar_start.tzinfo is UTC
        assert resolution.bar_end.tzinfo is UTC
        assert resolution.resolved_at.tzinfo is UTC
