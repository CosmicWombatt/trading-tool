from datetime import UTC, datetime
from pathlib import Path

import pytest

from tt.access import DataAccess, HoldoutError
from tt.chartbook.replay import replay_window
from tt.config import ConfigError
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA

SERIES_ID = "BTC.spot.test"
H0 = datetime(2022, 1, 1, tzinfo=UTC)
H1 = datetime(2026, 1, 1, tzinfo=UTC)


def midnight(day: str) -> datetime:
    return datetime.fromisoformat(f"{day}T00:00Z")


@pytest.mark.parametrize("mode", ["dev", "live"])
def test_holdout_instants(holdout_data_root: Path, mode: str) -> None:
    holdout = DataAccess(mode, holdout_data_root).holdout
    assert holdout == (H0, H1)
    assert all(bound.tzinfo is UTC for bound in holdout)


@pytest.mark.parametrize("timeframe, expected", [("1d", "2021-12-30"), ("1w", "2021-12-20")])
def test_dev_bars_use_publication_cutoff(
    holdout_data_root: Path, timeframe: str, expected: str
) -> None:
    bars = DataAccess("dev", holdout_data_root).bars(series_id=SERIES_ID, timeframe=timeframe)
    assert bars["bar_start"].to_list() == [midnight(expected)]


def test_dev_observations_use_strict_publication_cutoff(holdout_data_root: Path) -> None:
    observations = DataAccess("dev", holdout_data_root).observations(series_id="US.macro.TEST")
    assert observations["available_at"].to_list() == [datetime(2021, 12, 31, 12, tzinfo=UTC)]


def test_dev_quality_is_refused(holdout_data_root: Path) -> None:
    with pytest.raises(HoldoutError):
        DataAccess("dev", holdout_data_root).quality()


@pytest.mark.parametrize("mode", ["dev", "live"])
def test_outcomes_ending_at_holdout_start(holdout_data_root: Path, mode: str) -> None:
    bars = DataAccess(mode, holdout_data_root).outcome_bars(
        SERIES_ID, "1d", after=midnight("2021-12-29"), until=H0
    )
    assert bars["bar_start"].to_list() == [midnight("2021-12-30"), midnight("2021-12-31")]
    assert bars.schema == BARS_SCHEMA


@pytest.mark.parametrize(
    "timeframe, after, until",
    [
        ("1d", "2021-12-29T00:00Z", "2022-01-01T00:00:01Z"),
        ("1d", "2021-12-29T00:00Z", "2022-01-02T00:00Z"),
        ("1w", "2021-12-20T00:00Z", "2022-01-03T00:00Z"),
    ],
)
def test_dev_refuses_outcome_windows_after_cutoff(
    holdout_data_root: Path, timeframe: str, after: str, until: str
) -> None:
    with pytest.raises(HoldoutError):
        DataAccess("dev", holdout_data_root).outcome_bars(
            SERIES_ID,
            timeframe,
            after=datetime.fromisoformat(after),
            until=datetime.fromisoformat(until),
        )


@pytest.mark.parametrize("mode", ["dev", "live"])
@pytest.mark.parametrize(
    "after, until",
    [
        ("2021-12-29T00:00Z", "2022-01-01T00:00"),
        ("2021-12-29T00:00", "2022-01-01T00:00Z"),
        ("2022-01-01T00:00Z", "2022-01-01T00:00Z"),
        ("2022-01-01T00:00Z", "2021-12-29T00:00Z"),
    ],
)
def test_invalid_outcome_windows(
    holdout_data_root: Path, mode: str, after: str, until: str
) -> None:
    with pytest.raises(ValueError):
        DataAccess(mode, holdout_data_root).outcome_bars(
            SERIES_ID,
            "1d",
            after=datetime.fromisoformat(after),
            until=datetime.fromisoformat(until),
        )


def test_live_daily_outcomes_after_holdout(holdout_data_root: Path) -> None:
    bars = DataAccess("live", holdout_data_root).outcome_bars(
        SERIES_ID, "1d", after=H1, until=midnight("2026-01-03")
    )
    assert bars["bar_start"].to_list() == [midnight("2026-01-01"), midnight("2026-01-02")]


@pytest.mark.parametrize(
    "after, until",
    [
        ("2025-12-31", "2026-01-02"),
        ("2021-12-31", "2022-01-02"),
        ("2023-01-01", "2023-02-01"),
    ],
)
def test_live_refuses_outcome_windows_touching_holdout(
    holdout_data_root: Path, after: str, until: str
) -> None:
    with pytest.raises(HoldoutError):
        DataAccess("live", holdout_data_root).outcome_bars(
            SERIES_ID, "1d", after=midnight(after), until=midnight(until)
        )


def test_live_refuses_weekly_outcomes_overlapping_holdout(holdout_data_root: Path) -> None:
    with pytest.raises(HoldoutError):
        DataAccess("live", holdout_data_root).outcome_bars(
            SERIES_ID, "1w", after=H1, until=midnight("2026-01-12")
        )


def test_live_weekly_outcomes_after_overlapping_bar(holdout_data_root: Path) -> None:
    bars = DataAccess("live", holdout_data_root).outcome_bars(
        SERIES_ID, "1w", after=midnight("2026-01-05"), until=midnight("2026-01-12")
    )
    assert bars["bar_start"].to_list() == [midnight("2026-01-05")]


def test_dev_replay_cannot_step_into_holdout(holdout_data_root: Path) -> None:
    dev = DataAccess("dev", holdout_data_root)
    visible, hidden = replay_window(
        dev.bars(SERIES_ID, "1d"), as_of=datetime(2021, 12, 31, 0, 15, tzinfo=UTC), step=10
    )
    assert visible["bar_start"].to_list() == [midnight("2021-12-30")]
    assert hidden == 0


def test_dev_requires_settings_at_construction(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"settings\.yaml"):
        DataAccess("dev", tmp_path / "data")


def test_live_requires_settings_for_outcomes(holdout_data_root: Path) -> None:
    (holdout_data_root.parent / "config/settings.yaml").unlink()
    live = DataAccess("live", holdout_data_root)
    assert live.bars(SERIES_ID, "1d").height == 8
    assert live.observations("US.macro.TEST").height == 5
    assert live.quality() == {"issues": [], "cross_checks": []}
    with pytest.raises(ConfigError, match=r"settings\.yaml"):
        live.outcome_bars(SERIES_ID, "1d", after=H1, until=midnight("2026-01-03"))


def test_dev_observations_on_pre_observation_snapshot(holdout_data_root: Path) -> None:
    path = holdout_data_root / "curated/snapshots/legacy"
    path.mkdir()
    (path / "quality.json").write_text('{"issues":[],"cross_checks":[]}', encoding="utf-8")
    snapshot.publish(holdout_data_root, "legacy")

    observations = DataAccess("dev", holdout_data_root).observations("US.macro.TEST")
    assert observations.schema == OBSERVATIONS_SCHEMA
    assert observations.is_empty()
