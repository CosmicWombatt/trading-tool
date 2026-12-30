from datetime import UTC, date, datetime, timedelta
from inspect import signature
from pathlib import Path

import pytest
from registry.conftest import CONFIRM_VISIBLE_DAILY_BARS
from registry.conftest import count_runner as count_runner
from registry.conftest import dev_attempt as dev_attempt
from registry.conftest import family_file as family_file
from registry.conftest import ready as ready
from registry.conftest import ready_family as ready_family
from registry.conftest import registry as registry
from registry.conftest import run_repo as run_repo

from tt.access import DataAccess, HoldoutError, access_for
from tt.chartbook.replay import replay_window
from tt.registry import Registry
from tt.registry import confirm as confirmation
from tt.registry.confirm import ConfirmGrant, _open_holdout
from tt.registry.reads import RegistryReader
from tt.registry.runs import Attempt, Runner, RunOutput, replay, write_verdict
from tt.validate.walkforward import walk_forward_splits

SERIES_ID = "BTC.spot.test"
H0 = datetime(2022, 1, 1, tzinfo=UTC)
H1 = datetime(2026, 1, 1, tzinfo=UTC)


def now() -> datetime:
    return datetime(2026, 12, 10, tzinfo=UTC)


@pytest.fixture
def grant(registry: Registry, run_repo: Path, ready: list[Attempt]) -> ConfirmGrant:
    return _open_holdout(registry, run_repo, "F0003", "F0003", initiator="owner", now=now)


def test_forward_labels_cannot_cross_into_holdout(
    holdout_data_root: Path, grant: ConfirmGrant
) -> None:
    dev = DataAccess("dev", holdout_data_root)
    after = datetime(2021, 12, 30, tzinfo=UTC)
    bars = dev.outcome_bars(SERIES_ID, "1d", after, H0)
    assert bars["bar_end"].to_list() == [datetime(2021, 12, 31, tzinfo=UTC), H0]
    with pytest.raises(HoldoutError):
        dev.outcome_bars(SERIES_ID, "1d", after, H0 + timedelta(seconds=1))
    with pytest.raises(HoldoutError):
        dev.outcome_bars(SERIES_ID, "1w", after, datetime(2022, 1, 3, tzinfo=UTC))

    confirm = DataAccess("confirm", holdout_data_root, grant=grant)
    after = datetime(2025, 12, 30, tzinfo=UTC)
    bars = confirm.outcome_bars(SERIES_ID, "1d", after, H1)
    assert bars["bar_end"].to_list() == [datetime(2025, 12, 31, tzinfo=UTC), H1]
    with pytest.raises(HoldoutError):
        confirm.outcome_bars(SERIES_ID, "1d", after, H1 + timedelta(seconds=1))


def test_chartbook_replay_in_dev_stops_before_holdout(holdout_data_root: Path) -> None:
    dev = DataAccess("dev", holdout_data_root)
    visible, hidden = replay_window(
        dev.bars(SERIES_ID, "1d"), as_of=datetime(2021, 12, 31, 0, 15, tzinfo=UTC), step=100
    )
    assert visible["label_date"].to_list() == [date(2021, 12, 30)]
    assert hidden == 0


def test_walk_forward_splits_cannot_read_dev_outcomes_past_holdout(
    holdout_data_root: Path,
) -> None:
    dev = DataAccess("dev", holdout_data_root)
    start = H0 - timedelta(days=2)
    bars = dev.outcome_bars(SERIES_ID, "1d", start, H0)
    decisions = bars["bar_start"].to_list()
    ends = bars["bar_end"].to_list()
    splits = walk_forward_splits(decisions, ends, start, H0, timedelta())
    assert splits[0].train == (0,)
    assert splits[0].test == (1,)
    assert ends[splits[0].test[0]] == H0
    assert all(ends[i] <= H0 for split in splits for i in split.train + split.test)

    with pytest.raises(HoldoutError):
        dev.outcome_bars(SERIES_ID, "1d", start, H0 + timedelta(seconds=1))


def test_scenario_resolution_in_live_refuses_holdout_outcomes(
    holdout_data_root: Path, grant: ConfirmGrant
) -> None:
    for family_id in (None, grant.family_id):
        live = DataAccess("live", holdout_data_root, family_id=family_id)
        with pytest.raises(HoldoutError):
            live.outcome_bars(
                SERIES_ID,
                "1d",
                datetime(2021, 12, 30, tzinfo=UTC),
                datetime(2022, 1, 10, tzinfo=UTC),
            )


def test_registry_replay_of_dev_run_stays_in_dev(
    registry: Registry, run_repo: Path, ready: list[Attempt], count_runner: Runner
) -> None:
    seen = []

    def record_mode(*args) -> RunOutput:
        seen.append(args[0].mode)
        return count_runner(*args)

    result = replay(
        registry,
        run_repo,
        run_repo / "data",
        ready[0].attempt_id,
        initiator="codex",
        now=now,
        runner=record_mode,
    )
    assert result.identical
    assert seen == ["dev"]
    assert {"mode", "grant", "snapshot", "snapshot_id"}.isdisjoint(signature(replay).parameters)


def test_registry_reads_hide_confirm_results(
    registry: Registry, run_repo: Path, ready: list[Attempt], count_runner: Runner
) -> None:
    dev = RegistryReader(registry, "dev")
    live = RegistryReader(registry, "live")
    dev_ids = {attempt.attempt_id for attempt in ready}

    def assert_hidden(reader: RegistryReader, attempt_id: str) -> None:
        assert set(reader.runs("F0003")["attempt_id"]) == dev_ids
        assert reader.metrics(attempt_id).is_empty()
        assert reader.verdicts("F0003").is_empty()

    def fail_after_checking_visibility(*args) -> RunOutput:
        if args[2].id == "v1":
            return count_runner(*args)

        with registry._connection() as conn:
            (([first_id],),) = conn.execute("SELECT attempt_ids FROM holdout_events").fetchall()
            write_verdict(
                conn,
                family_id="F0003",
                variant_id="v1",
                stage="confirm",
                verdict="supported",
                attempt_id=first_id,
                decided_at=now(),
            )
        assert_hidden(dev, first_id)
        assert_hidden(live, first_id)
        # Remove the injected row so the real finalization can write its verdict.
        with registry._connection() as conn:
            conn.execute("DELETE FROM verdicts WHERE attempt_id = ?", [first_id])
        raise RuntimeError("v2 failed after visibility checks")

    result = confirmation.confirm(
        registry,
        run_repo,
        run_repo / "data",
        "F0003",
        "F0003",
        now=now,
        runner=fail_after_checking_visibility,
    )
    first, second = result.attempts
    assert first.status == "ok"
    assert second.error == "RuntimeError: v2 failed after visibility checks"
    assert_hidden(dev, first.attempt_id)
    assert_hidden(dev, second.attempt_id)
    assert set(live.runs("F0003")["attempt_id"]) == dev_ids | {first.attempt_id, second.attempt_id}
    bars = live.metrics(first.attempt_id).filter(metric="n_bars")
    assert bars["value"].to_list() == [CONFIRM_VISIBLE_DAILY_BARS]
    assert live.verdicts("F0003")["attempt_id"].to_list() == [first.attempt_id]


def test_notebook_project_api_cannot_reach_holdout(
    holdout_data_root: Path, grant: ConfirmGrant
) -> None:
    dev = DataAccess("dev", holdout_data_root)
    latest = dev.bars()["available_at"].max()
    assert isinstance(latest, datetime) and latest < H0
    with pytest.raises(HoldoutError):
        dev.quality()
    with pytest.raises(HoldoutError):
        DataAccess("confirm", holdout_data_root)
    forged = ConfirmGrant(grant.family_id, "made-up", grant.family_sha256, "0" * 64)
    with pytest.raises(HoldoutError):
        DataAccess("confirm", holdout_data_root, grant=forged)
    with pytest.raises(HoldoutError):
        DataAccess("live", holdout_data_root).outcome_bars(
            SERIES_ID, "1d", datetime(2021, 12, 30, tzinfo=UTC), datetime(2022, 1, 10, tzinfo=UTC)
        )


def test_mcp_caller_cannot_use_confirm(holdout_data_root: Path, grant: ConfirmGrant) -> None:
    with pytest.raises(PermissionError):
        access_for("ai", "confirm", holdout_data_root, grant=grant)
    dev = access_for("ai", "dev", holdout_data_root)
    latest = dev.bars()["available_at"].max()
    assert isinstance(latest, datetime) and latest < H0
    with pytest.raises(HoldoutError):
        dev.outcome_bars(
            SERIES_ID, "1d", datetime(2021, 12, 30, tzinfo=UTC), H0 + timedelta(seconds=1)
        )
    assert "initiator" not in signature(confirmation.confirm).parameters
    assert not hasattr(confirmation, "open_holdout")
