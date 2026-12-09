from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile

import pytest

from tt.access import DataAccess, HoldoutError, access_for
from tt.registry import Registry
from tt.registry.confirm import ConfirmGrant, open_holdout
from tt.registry.families import lock_family

SERIES_ID = "BTC.spot.test"
NOW = datetime(2026, 12, 10, tzinfo=UTC)


def midnight(day: str) -> datetime:
    return datetime.fromisoformat(f"{day}T00:00Z")


@pytest.fixture
def registry(holdout_data_root: Path) -> Registry:
    repo_root = holdout_data_root.parent
    source = Path(__file__).parents[1] / "registry/F0003-donalt-weekly-range-reclaim.yaml"
    family_file = repo_root / "config/families" / source.name
    family_file.parent.mkdir(parents=True)
    copyfile(source, family_file)
    registry = Registry(holdout_data_root / "tt.duckdb")
    lock_family(registry, repo_root, "F0003", NOW)
    return registry


@pytest.fixture
def grant(registry: Registry, holdout_data_root: Path) -> ConfirmGrant:
    return open_holdout(
        registry, holdout_data_root.parent, "F0003", "F0003", initiator="owner", now=lambda: NOW
    )


def finish_confirmation(registry: Registry) -> None:
    with registry._connection() as conn:
        conn.execute("UPDATE families SET confirmed_at = ? WHERE family_id = 'F0003'", [NOW])


def test_confirm_reads_use_availability_cutoff(
    holdout_data_root: Path, grant: ConfirmGrant
) -> None:
    access = DataAccess("confirm", holdout_data_root, grant=grant)
    starts = ("2021-12-30", "2021-12-31", "2022-01-01", "2022-01-02", "2025-12-30")
    bars = access.bars(SERIES_ID, "1d")
    assert sorted(bars["bar_start"].to_list()) == [midnight(day) for day in starts]
    observations = access.observations("US.macro.TEST")
    assert sorted(observations["available_at"].to_list()) == [
        datetime.fromisoformat(stamp)
        for stamp in (
            "2021-12-31T12:00Z",
            "2022-01-01T00:00Z",
            "2022-01-05T00:00Z",
            "2025-12-31T23:59Z",
        )
    ]
    with pytest.raises(HoldoutError):
        access.quality()


def test_confirm_outcomes_include_bars_ending_at_holdout_end(
    holdout_data_root: Path, grant: ConfirmGrant
) -> None:
    access = DataAccess("confirm", holdout_data_root, grant=grant)
    after = midnight("2025-12-30")
    bars = access.outcome_bars(SERIES_ID, "1d", after, midnight("2026-01-01"))
    assert bars["bar_start"].to_list() == [after, midnight("2025-12-31")]
    with pytest.raises(HoldoutError):
        access.outcome_bars(SERIES_ID, "1d", after, midnight("2026-01-02"))


def test_confirm_requires_current_registry_grant(
    holdout_data_root: Path, registry: Registry, grant: ConfirmGrant, tmp_path: Path
) -> None:
    with pytest.raises(HoldoutError):
        DataAccess("confirm", tmp_path / "missing", grant=grant)
    for supplied in (None, replace(grant, grant_id="made-up"), replace(grant, family_sha256="x")):
        with pytest.raises(HoldoutError):
            DataAccess("confirm", holdout_data_root, grant=supplied)

    access = DataAccess("confirm", holdout_data_root, grant=grant)
    finish_confirmation(registry)
    with pytest.raises(HoldoutError):
        DataAccess("confirm", holdout_data_root, grant=grant)
    with pytest.raises(HoldoutError):
        access.bars(SERIES_ID, "1d")
    with pytest.raises(HoldoutError):
        access.observations("US.macro.TEST")
    with pytest.raises(HoldoutError):
        access.outcome_bars(SERIES_ID, "1d", midnight("2025-12-30"), midnight("2026-01-01"))


def test_access_rejects_wrong_mode_options(holdout_data_root: Path, grant: ConfirmGrant) -> None:
    for mode in ("dev", "live"):
        with pytest.raises(ValueError):
            DataAccess(mode, holdout_data_root, grant=grant)
    for mode in ("dev", "confirm"):
        with pytest.raises(ValueError):
            DataAccess(mode, holdout_data_root, family_id="F0003")


def test_live_outcomes_require_completed_confirmation(
    holdout_data_root: Path, registry: Registry, grant: ConfirmGrant
) -> None:
    after, until = midnight("2025-12-30"), midnight("2026-01-02")
    live = DataAccess("live", holdout_data_root, family_id=grant.family_id)
    with pytest.raises(HoldoutError):
        live.outcome_bars(SERIES_ID, "1d", after, until)

    finish_confirmation(registry)
    starts = live.outcome_bars(SERIES_ID, "1d", after, until)["bar_start"].to_list()
    assert starts == [after, midnight("2025-12-31"), midnight("2026-01-01")]
    weekly = live.outcome_bars(SERIES_ID, "1w", midnight("2026-01-01"), midnight("2026-01-05"))
    assert weekly["bar_start"].to_list() == [midnight("2025-12-29")]
    with pytest.raises(HoldoutError):
        DataAccess("live", holdout_data_root, family_id="F0042").outcome_bars(
            SERIES_ID, "1d", after, until
        )


def test_access_for_limits_confirm_to_owner(holdout_data_root: Path, grant: ConfirmGrant) -> None:
    for initiator in ("ai", "codex"):
        with pytest.raises(PermissionError):
            access_for(initiator, "confirm", holdout_data_root, grant=grant)
    assert access_for("owner", "confirm", holdout_data_root, grant=grant).mode == "confirm"
    assert access_for("ai", "dev", holdout_data_root).mode == "dev"
    assert access_for("ai", "live", holdout_data_root).mode == "live"
    with pytest.raises(ValueError):
        access_for("bob", "dev", holdout_data_root)
