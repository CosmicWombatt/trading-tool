from datetime import UTC, datetime
from pathlib import Path
from shutil import copytree

import pytest

from tt.store import snapshot
from tt.store.curate import OBSERVATIONS_SCHEMA
from tt.store.raw import RawStore


@pytest.mark.parametrize("mode", ["dev", "confirm"])
def test_phase_two_modes_are_unimplemented(mode: str, tmp_path: Path) -> None:
    from tt.access import DataAccess

    with pytest.raises(NotImplementedError, match="dev and confirm modes arrive in Phase 2"):
        DataAccess(mode, tmp_path)


def test_unknown_mode(tmp_path: Path) -> None:
    from tt.access import DataAccess

    with pytest.raises(ValueError, match="x"):
        DataAccess("x", tmp_path)


def test_live_requires_current(tmp_path: Path) -> None:
    from tt.access import DataAccess

    with pytest.raises(FileNotFoundError, match="CURRENT"):
        DataAccess("live", tmp_path)


def test_live_access_pins_current(tmp_path: Path) -> None:
    from tt.access import DataAccess

    tests = Path(__file__).parents[1]
    copytree(tests.parent / "config", tmp_path / "config")
    data_root = tmp_path / "data"
    store = RawStore(data_root)
    now = datetime(2026, 11, 30, 12, tzinfo=UTC)

    def write(source: str) -> None:
        content = (tests / "fixtures/sources" / f"{source}_2024-03-01_14d.json").read_bytes()
        store.write(source, f"BTC.spot.{source}", now, content, "json")

    write("coinbase")
    first = snapshot.refresh(tmp_path, data_root, lambda: now, command="update")
    access = DataAccess("live", data_root)
    write("bitstamp")
    second = snapshot.refresh(tmp_path, data_root, lambda: now, command="update")
    assert snapshot.read_current(data_root) == second.snapshot_id != first.snapshot_id
    assert access.snapshot_id == first.snapshot_id
    assert access.bars(series_id="BTC.spot.coinbase", timeframe="1d").height == 14
    assert access.bars(series_id="BTC.spot.bitstamp").is_empty()
    assert access.bars(timeframe="1d").height == 14
    assert access.bars().height >= 14
    assert access.quality()["cross_checks"][0]["n_overlap"] == 0


def test_live_access_pins_explicit_snapshot(tmp_path: Path) -> None:
    from tt.access import DataAccess

    tests = Path(__file__).parents[1]
    copytree(tests.parent / "config", tmp_path / "config")
    data_root = tmp_path / "data"
    store = RawStore(data_root)
    now = datetime(2026, 11, 30, 12, tzinfo=UTC)

    snapshot_ids = []
    for source in ("coinbase", "bitstamp"):
        content = (tests / "fixtures/sources" / f"{source}_2024-03-01_14d.json").read_bytes()
        store.write(source, f"BTC.spot.{source}", now, content, "json")
        result = snapshot.refresh(tmp_path, data_root, lambda: now, command="update")
        snapshot_ids.append(result.snapshot_id)

    first, second = snapshot_ids
    assert snapshot.read_current(data_root) == second != first
    pinned = DataAccess("live", data_root, snapshot_id=first)
    assert pinned.snapshot_id == first
    assert pinned.bars(series_id="BTC.spot.bitstamp").is_empty()
    assert snapshot.read_current(data_root) == second

    (data_root / "curated/CURRENT").unlink()
    pinned_without_current = DataAccess("live", data_root, snapshot_id=first)
    assert pinned_without_current.snapshot_id == first
    assert pinned_without_current.bars(series_id="BTC.spot.bitstamp").is_empty()


def test_live_access_requires_explicit_snapshot_quality(tmp_path: Path) -> None:
    from tt.access import DataAccess

    (tmp_path / "curated/snapshots/incomplete").mkdir(parents=True)
    for snapshot_id in ("unknown", "incomplete"):
        with pytest.raises(FileNotFoundError, match=snapshot_id):
            DataAccess("live", tmp_path, snapshot_id=snapshot_id)


@pytest.mark.parametrize("snapshot_id", ["../x", "a/b", "", "x\n"])
def test_live_access_rejects_invalid_snapshot_id(tmp_path: Path, snapshot_id: str) -> None:
    from tt.access import DataAccess

    with pytest.raises(ValueError, match="snapshot id"):
        DataAccess("live", tmp_path, snapshot_id=snapshot_id)


def test_live_access_rejects_snapshot_symlink(tmp_path: Path) -> None:
    from tt.access import DataAccess

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "quality.json").write_text("{}")
    snapshots = tmp_path / "curated/snapshots"
    snapshots.mkdir(parents=True)
    (snapshots / "linked").symlink_to(outside, target_is_directory=True)

    with pytest.raises(FileNotFoundError, match="linked"):
        DataAccess("live", tmp_path, snapshot_id="linked")


@pytest.mark.parametrize("snapshot_id", ["x", "../x"])
def test_explicit_snapshot_does_not_enable_dev_mode(tmp_path: Path, snapshot_id: str) -> None:
    from tt.access import DataAccess

    with pytest.raises(NotImplementedError, match="dev and confirm modes arrive in Phase 2"):
        DataAccess("dev", tmp_path, snapshot_id=snapshot_id)


def test_live_observations_on_pre_observation_snapshot(tmp_path: Path) -> None:
    from tt.access import DataAccess

    path = tmp_path / "curated/snapshots/legacy"
    path.mkdir(parents=True)
    (path / "quality.json").write_text('{"issues":[],"cross_checks":[]}\n')
    snapshot.publish(tmp_path, "legacy")

    observations = DataAccess("live", tmp_path).observations(series_id="US.macro.CPIAUCSL")
    assert observations.schema == OBSERVATIONS_SCHEMA
    assert observations.is_empty()
