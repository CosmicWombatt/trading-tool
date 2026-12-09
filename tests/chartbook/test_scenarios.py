from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pytest

from tt.chartbook import scenarios
from tt.chartbook.replay import HoldoutAsOfError
from tt.chartbook.scenarios import Anchor, Branch, Invalidation, Scenario, ScenarioStore, Target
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
