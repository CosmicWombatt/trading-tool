import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import polars as pl
import pytest

from tt.access import DataAccess
from tt.config import content_hash
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA, curate_bars
from tt.store.manifest import Manifest
from tt.store.raw import RawFile, RawStore

REPO_ROOT = Path(__file__).parents[2]
FIXTURES = REPO_ROOT / "tests/fixtures/sources"
FETCHED_AT = datetime(2026, 11, 30, tzinfo=UTC)
NEXT_FETCH = FETCHED_AT + timedelta(hours=1)
PUBLISHED_AT = FETCHED_AT + timedelta(hours=2)
BITSTAMP = "BTC.spot.bitstamp"
COINBASE = "BTC.spot.coinbase"


def _fixture_bytes(source: str) -> bytes:
    return (FIXTURES / f"{source}_2024-03-01_14d.json").read_bytes()


def _write_inputs(data_root: Path) -> list[RawFile]:
    store = RawStore(data_root)
    return [
        store.write(source, series_id, FETCHED_AT, _fixture_bytes(source), "json")
        for source, series_id in (("bitstamp", BITSTAMP), ("coinbase", COINBASE))
    ]


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    repo_root, data_root = tmp_path / "repo", tmp_path / "data"
    shutil.copytree(REPO_ROOT / "config", repo_root / "config")
    _write_inputs(data_root)
    return repo_root, data_root


def _refresh(roots: tuple[Path, Path], time: datetime = PUBLISHED_AT) -> snapshot.RefreshResult:
    repo_root, data_root = roots
    return snapshot.refresh(repo_root, data_root, lambda: time, "rebuild")


def _snapshot_hashes(path: Path) -> dict[str, str]:
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in path.iterdir()}


def _add_bitstamp(data_root: Path, content: bytes | None = None) -> RawFile:
    return RawStore(data_root).write(
        "bitstamp",
        BITSTAMP,
        NEXT_FETCH,
        _fixture_bytes("bitstamp") if content is None else content,
        "json",
    )


def test_compute_snapshot_id() -> None:
    hashes = {"instruments.yaml": "cc", "curation.yaml": "bb", "calendars/24x7.yaml": "aa"}
    raw = [
        ("coinbase", COINBASE, "20261130T000000000000Z.json", "ff"),
        ("bitstamp", BITSTAMP, "20261130T000000000000Z.json", "01"),
    ]
    expected = "055945997bd1c6593bdea72d0373529224e8f5bda1c5b3bcc3616b9cb4dc67ec"
    assert snapshot.compute_snapshot_id(raw, hashes, "c0de") == expected
    assert snapshot.compute_snapshot_id(reversed(raw), hashes, "c0de") == expected


def test_code_version(tmp_path: Path) -> None:
    package = shutil.copytree(REPO_ROOT / "src/tt", tmp_path / "tt")
    original = snapshot.code_version(package)
    curate = package / "store/curate.py"
    curate.write_bytes(curate.read_bytes() + b"\n# Curation comment\n")
    after_curate = snapshot.code_version(package)
    assert after_curate != original
    cli = package / "cli.py"
    cli.write_bytes(cli.read_bytes() + b"\n# CLI comment\n")
    assert snapshot.code_version(package) == after_curate
    (package / "quality/new_check.py").write_bytes(b"# New quality check\n")
    assert snapshot.code_version(package) != after_curate
    before_config = snapshot.code_version(package)
    config = package / "config.py"
    config.write_bytes(config.read_bytes() + b"\n# Config comment\n")
    assert snapshot.code_version(package) != before_config


def test_code_version_includes_polars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = shutil.copytree(REPO_ROOT / "src/tt", tmp_path / "tt")
    pairs = [
        [path.relative_to(package).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()]
        for path in package.rglob("*.py")
        if path.relative_to(package).parts[0] in ("sources", "store", "quality")
        or path.name in ("config.py", "calendar.py")
    ]
    monkeypatch.setattr("importlib.metadata.version", lambda name: "2.2.0")
    canonical = json.dumps(sorted([*pairs, ["polars", "2.2.0"]]), separators=(",", ":"))
    assert snapshot.code_version(package) == hashlib.sha256(canonical.encode()).hexdigest()
    previous = snapshot.code_version(package)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "2.2.1")
    assert snapshot.code_version(package) != previous


def test_build_and_publish(roots: tuple[Path, Path]) -> None:
    repo_root, data_root = roots
    result = _refresh(roots)
    curated = data_root / "curated"
    assert (curated / "CURRENT").read_text() == f"{result.snapshot_id}\n"
    assert snapshot.read_current(data_root) == result.snapshot_id
    assert result.path == curated / "snapshots" / result.snapshot_id
    assert {file.name for file in result.path.iterdir()} == {
        "bars.parquet",
        "observations.parquet",
        "quality.json",
        "inputs.json",
    }
    observations = DataAccess(mode="live", data_root=data_root).observations()
    assert observations.schema == OBSERVATIONS_SCHEMA and observations.is_empty()
    bars = pl.read_parquet(result.path / "bars.parquet")
    assert bars.schema == BARS_SCHEMA
    assert bars.filter(pl.col("timeframe") == "1d").group_by("series_id").len().sort(
        "series_id"
    ).rows() == [(BITSTAMP, 14), (COINBASE, 14)]
    assert bars.select("series_id", "timeframe", "bar_start").rows() == sorted(
        bars.select("series_id", "timeframe", "bar_start").rows(),
        key=lambda row: (row[0], ("1d", "1w", "1M").index(row[1]), row[2]),
    )
    inputs = json.loads((result.path / "inputs.json").read_bytes())
    assert inputs["snapshot_id"] == result.snapshot_id
    expected_raw = []
    for source, series_id in (("bitstamp", BITSTAMP), ("coinbase", COINBASE)):
        (raw_file,) = RawStore(data_root).list_files(source, series_id)
        expected_raw.append(
            {
                "source": source,
                "series_id": series_id,
                "file": raw_file.path.relative_to(data_root).as_posix(),
                "sha256": hashlib.sha256(_fixture_bytes(source)).hexdigest(),
            }
        )
    assert inputs["raw"] == expected_raw
    config_files = (
        "instruments.yaml",
        "curation.yaml",
        "calendars/24x7.yaml",
        "calendars/asx.yaml",
        "calendars/metals_spot.yaml",
        "calendars/nyse.yaml",
        "calendars/us_federal.yaml",
    )
    assert inputs["config_hashes"] == {
        name: content_hash(repo_root / "config" / name) for name in config_files
    }
    assert inputs["code_version"] == snapshot.code_version()
    quality = json.loads((result.path / "quality.json").read_bytes())
    assert quality["observations"] == {}
    assert quality["cross_checks"][0]["n_overlap"] == 14
    assert len(quality["issues"]) == len(result.report.issues)
    for name, document in (("inputs.json", inputs), ("quality.json", quality)):
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"
        assert (result.path / name).read_bytes() == canonical.encode()
    assert list((curated / "_staging").iterdir()) == []


def test_rebuild_reuses_identical_snapshot(roots: tuple[Path, Path]) -> None:
    first = _refresh(roots)
    hashes = _snapshot_hashes(first.path)
    second = _refresh(roots, PUBLISHED_AT + timedelta(hours=1))
    assert second.snapshot_id == first.snapshot_id
    assert _snapshot_hashes(second.path) == hashes
    assert list(first.path.parent.iterdir()) == [first.path]


def test_lag_rule_and_yaml_comments(roots: tuple[Path, Path]) -> None:
    repo_root, _ = roots
    first = _refresh(roots)
    curation_path = repo_root / "config/curation.yaml"
    original = curation_path.read_text()
    curation_path.write_text(original.replace("bitstamp: 5", "bitstamp: 6"))
    changed = _refresh(roots)
    assert changed.snapshot_id != first.snapshot_id
    bars = pl.read_parquet(changed.path / "bars.parquet")
    available_at = bars.filter(
        (pl.col("series_id") == BITSTAMP)
        & (pl.col("timeframe") == "1d")
        & (pl.col("label_date") == date(2024, 3, 9))
    )["available_at"].item()
    assert available_at == datetime(2024, 3, 10, 0, 6, tzinfo=UTC)
    curation_path.write_text(original + "\n# This comment leaves the lag at five minutes.\n")
    assert _refresh(roots).snapshot_id == first.snapshot_id


def test_new_raw_file_changes_id(roots: tuple[Path, Path]) -> None:
    _, data_root = roots
    first = _refresh(roots)
    _add_bitstamp(data_root)
    assert _refresh(roots).snapshot_id != first.snapshot_id


def test_build_requires_raw_files(roots: tuple[Path, Path]) -> None:
    repo_root, data_root = roots
    with pytest.raises(snapshot.BuildError, match="raw files"):
        snapshot.build_snapshot(repo_root, data_root.with_name("empty"))


def test_observation_only_inputs_are_hashed_and_published(roots: tuple[Path, Path]) -> None:
    repo_root, data_root = roots
    data_root = data_root.with_name("observation-only")
    store = RawStore(data_root)
    source, series_id = "cftc", "XAU.positioning.cftc"
    content = (REPO_ROOT / "tests/fixtures/handchecked/cftc_gold_2021-06.json").read_bytes()
    first_raw = store.write(source, series_id, FETCHED_AT, content, "json")
    first = _refresh((repo_root, data_root))
    access = DataAccess(mode="live", data_root=data_root)
    assert access.bars().is_empty()
    assert access.observations(series_id=series_id).height == 70

    inputs = json.loads((first.path / "inputs.json").read_bytes())
    expected_hash = hashlib.sha256(content).hexdigest()
    assert inputs["raw"] == [
        {
            "source": source,
            "series_id": series_id,
            "file": first_raw.path.relative_to(data_root).as_posix(),
            "sha256": expected_hash,
        }
    ]
    assert first.snapshot_id == snapshot.compute_snapshot_id(
        [(source, series_id, first_raw.path.name, expected_hash)],
        inputs["config_hashes"],
        inputs["code_version"],
    )
    store.write(source, series_id, NEXT_FETCH, content, "json")
    assert _refresh((repo_root, data_root)).snapshot_id != first.snapshot_id


def test_rebuild_rejects_different_bytes(roots: tuple[Path, Path]) -> None:
    _, data_root = roots
    first = _refresh(roots)
    quality_path = first.path / "quality.json"
    quality_path.write_bytes(quality_path.read_bytes() + b"\n")
    before = _snapshot_hashes(first.path)
    with pytest.raises(snapshot.BuildError, match="non-deterministic rebuild"):
        _refresh(roots, PUBLISHED_AT + timedelta(hours=1))
    assert snapshot.read_current(data_root) == first.snapshot_id
    assert _snapshot_hashes(first.path) == before
    assert list((data_root / "curated/_staging").iterdir()) == []


@pytest.mark.parametrize("step", ["curate", "parquet", "replace"])
def test_mid_refresh_failure_keeps_current(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    _, data_root = roots
    first = _refresh(roots)
    _add_bitstamp(data_root)
    message = "forced failure https://example.test/?token=private"
    calls = 0
    replace = snapshot.os.replace

    def fail_second_curation(*args, **kwargs) -> pl.DataFrame:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError(message)
        return curate_bars(*args, **kwargs)

    def fail_parquet(self: pl.DataFrame, file: Path, **kwargs) -> None:
        assert file.parent.parent == data_root / "curated/_staging"
        file.write_bytes(b"partial")
        raise RuntimeError(message)

    def fail_current_replace(src: Path, dst: Path) -> None:
        if dst == data_root / "curated/CURRENT":
            assert src == dst.with_name("CURRENT.tmp")
            assert src.is_file()
            raise RuntimeError(message)
        replace(src, dst)

    if step == "curate":
        monkeypatch.setattr(snapshot, "curate_bars", fail_second_curation)
    elif step == "parquet":
        monkeypatch.setattr(pl.DataFrame, "write_parquet", fail_parquet)
    else:
        monkeypatch.setattr(snapshot.os, "replace", fail_current_replace)

    failed_at = PUBLISHED_AT + timedelta(hours=1)
    with pytest.raises(RuntimeError, match="forced failure"):
        _refresh(roots, failed_at)
    assert snapshot.read_current(data_root) == first.snapshot_id
    snapshots = set(first.path.parent.iterdir())
    if step == "replace":
        assert len(snapshots) == 2
        assert first.path in snapshots
        for candidate in snapshots:
            assert {file.name for file in candidate.iterdir()} == set(_snapshot_hashes(first.path))
        assert not (data_root / "curated/CURRENT.tmp").exists()
    else:
        assert snapshots == {first.path}
    if step == "curate":
        assert calls == 2
    assert list((data_root / "curated/_staging").iterdir()) == []
    with duckdb.connect(str(data_root / "tt.duckdb")) as connection:
        row = connection.execute(
            "SELECT status, error FROM snapshot_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert row == ("error", "forced failure https://example.test/?token=***")
    state = snapshot.status(data_root, failed_at, stale_after_hours=36)
    assert state.current_id == first.snapshot_id
    assert state.stale is True
    assert "last refresh failed" in state.stale_reasons


def test_blocking_issue_keeps_current(roots: tuple[Path, Path]) -> None:
    _, data_root = roots
    first = _refresh(roots)
    content = json.loads(_fixture_bytes("bitstamp"))
    (bar,) = [bar for bar in content["data"]["ohlc"] if bar["timestamp"] == "1709596800"]
    bar["close"] = "0.00"
    _add_bitstamp(data_root, json.dumps(content).encode())
    with pytest.raises(snapshot.BuildError) as caught:
        _refresh(roots, PUBLISHED_AT + timedelta(hours=1))
    assert "non_positive_price" in {issue.check for issue in caught.value.issues}
    assert snapshot.read_current(data_root) == first.snapshot_id


@pytest.mark.parametrize("has_current", [False, True])
def test_failed_ok_log_update_prevents_publication(
    roots: tuple[Path, Path], has_current: bool
) -> None:
    repo_root, data_root = roots
    with duckdb.connect(str(data_root / "tt.duckdb")) as connection:
        connection.execute("CREATE SEQUENCE snapshot_log_id_seq")
        connection.execute("""
            CREATE TABLE snapshot_log (
                id BIGINT PRIMARY KEY DEFAULT nextval('snapshot_log_id_seq'),
                started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ, command VARCHAR,
                status VARCHAR, snapshot_id VARCHAR, error VARCHAR,
                CHECK (command <> 'fails-to-log-ok' OR status <> 'ok')
            )
        """)
    current_id = None
    if has_current:
        current_id = _refresh(roots).snapshot_id
        _add_bitstamp(data_root)

    failed_at = PUBLISHED_AT + timedelta(hours=1)
    with pytest.raises(duckdb.ConstraintException):
        snapshot.refresh(repo_root, data_root, lambda: failed_at, "fails-to-log-ok")
    assert snapshot.read_current(data_root) == current_id
    assert not (data_root / "curated/CURRENT.tmp").exists()
    assert list((data_root / "curated/_staging").iterdir()) == []
    state = snapshot.status(data_root, failed_at, stale_after_hours=36)
    assert state.current_id == current_id
    assert state.stale_reasons == ["last refresh failed"]
    assert state.last_failure is not None


def test_status_ages_from_live_raw_inputs(roots: tuple[Path, Path]) -> None:
    _, data_root = roots
    first = _refresh(roots)
    republished_at = PUBLISHED_AT + timedelta(hours=1)
    second = _refresh(roots, republished_at)
    assert second.snapshot_id == first.snapshot_id
    before = snapshot.status(data_root, FETCHED_AT + timedelta(hours=35), stale_after_hours=36)
    assert before.current_id == first.snapshot_id
    assert before.published_at == republished_at
    assert before.age_hours == 35
    assert before.stale is False
    boundary = snapshot.status(data_root, FETCHED_AT + timedelta(hours=36), stale_after_hours=36)
    assert boundary.age_hours == 36
    assert boundary.stale is False
    after = snapshot.status(data_root, FETCHED_AT + timedelta(hours=37), stale_after_hours=36)
    assert after.age_hours == 37
    assert after.stale is True
    assert "older than 36 hours" in after.stale_reasons


def test_rebuilding_old_inputs_does_not_reset_data_age(roots: tuple[Path, Path]) -> None:
    _, data_root = roots
    first = _refresh(roots, FETCHED_AT + timedelta(hours=1))
    rebuilt_at = FETCHED_AT + timedelta(days=10)
    second = _refresh(roots, rebuilt_at)
    assert second.snapshot_id == first.snapshot_id
    state = snapshot.status(data_root, rebuilt_at, stale_after_hours=36)
    assert state.published_at == rebuilt_at
    assert state.age_hours == pytest.approx(240)
    assert state.stale is True
    assert state.stale_reasons == ["older than 36 hours"]


def test_data_age_uses_newest_input_in_live_snapshot(roots: tuple[Path, Path]) -> None:
    _, data_root = roots
    _add_bitstamp(data_root)
    _refresh(roots)
    # An unpublished fetch is excluded from the live snapshot's age.
    RawStore(data_root).write(
        "coinbase", COINBASE, FETCHED_AT + timedelta(hours=2), _fixture_bytes("coinbase"), "json"
    )
    state = snapshot.status(data_root, FETCHED_AT + timedelta(hours=10), stale_after_hours=36)
    assert state.age_hours == 9
    assert state.stale is False


def test_successful_refresh_clears_failure_staleness(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, data_root = roots
    first = _refresh(roots)
    next_attempt = PUBLISHED_AT + timedelta(hours=1)

    def fail_publish(*args, **kwargs) -> None:
        raise OSError("temporary replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(snapshot.os, "replace", fail_publish)
        with pytest.raises(OSError, match="temporary replace failure"):
            _refresh(roots, next_attempt)
    recovered = _refresh(roots, next_attempt)
    state = snapshot.status(data_root, next_attempt, stale_after_hours=36)
    assert state.current_id == recovered.snapshot_id == first.snapshot_id
    assert state.stale is False
    assert not state.stale_reasons


@pytest.mark.parametrize("sources", [("coinbase",), ("coinbase", "bitstamp")])
def test_status_reports_failed_series_as_stale(
    roots: tuple[Path, Path], sources: tuple[str, ...]
) -> None:
    _, data_root = roots
    manifest = Manifest(data_root / "tt.duckdb")
    url = "https://example.test/candles"
    for source in sources:
        series_id = f"BTC.spot.{source}"
        (raw_file,) = RawStore(data_root).list_files(source, series_id)
        manifest.record_ok(raw_file, source, series_id, url)
        manifest.record_error(source, series_id, NEXT_FETCH, url, "fetch failed")
    _refresh(roots)
    state = snapshot.status(data_root, PUBLISHED_AT, stale_after_hours=36)
    expected_ids = sorted(f"BTC.spot.{source}" for source in sources)
    assert state.failed_series == expected_ids
    assert state.stale is True
    assert state.stale_reasons == ["fetch failing: " + ", ".join(expected_ids)]

    for source in sources:
        series_id = f"BTC.spot.{source}"
        recovered = RawStore(data_root).write(
            source, series_id, PUBLISHED_AT, _fixture_bytes(source), "json"
        )
        manifest.record_ok(recovered, source, series_id, url)
    recovered_state = snapshot.status(data_root, PUBLISHED_AT, stale_after_hours=36)
    assert recovered_state.failed_series == []
    assert recovered_state.stale is False


def test_snapshot_files_are_independent_of_clock(roots: tuple[Path, Path]) -> None:
    repo_root, data_root = roots
    second_data_root = data_root.with_name("second-data")
    _write_inputs(second_data_root)
    first = _refresh(roots)
    second = _refresh((repo_root, second_data_root), PUBLISHED_AT + timedelta(days=30))
    assert second.snapshot_id == first.snapshot_id
    assert _snapshot_hashes(second.path) == _snapshot_hashes(first.path)


def test_fetch_time_in_fresh_root_changes_id(roots: tuple[Path, Path]) -> None:
    repo_root, data_root = roots
    first = _refresh(roots)
    other = data_root.with_name("later-inputs")
    for source, series_id in (("bitstamp", BITSTAMP), ("coinbase", COINBASE)):
        RawStore(other).write(source, series_id, NEXT_FETCH, _fixture_bytes(source), "json")
    assert _refresh((repo_root, other)).snapshot_id != first.snapshot_id


@pytest.mark.parametrize("step", ["curate", "parquet"])
def test_config_changed_during_build(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    repo_root, data_root = roots
    first = _refresh(roots)
    curation = repo_root / "config/curation.yaml"
    original = curation.read_text()
    curate = snapshot.curate_bars
    write_parquet = pl.DataFrame.write_parquet

    def change_config() -> None:
        curation.write_text(original.replace("bitstamp: 5", "bitstamp: 6"))

    def curate_and_edit(*args, **kwargs) -> pl.DataFrame:
        result = curate(*args, **kwargs)
        change_config()
        return result

    def write_and_edit(self: pl.DataFrame, *args, **kwargs) -> None:
        write_parquet(self, *args, **kwargs)
        change_config()

    if step == "curate":
        monkeypatch.setattr(snapshot, "curate_bars", curate_and_edit)
    else:
        monkeypatch.setattr(pl.DataFrame, "write_parquet", write_and_edit)
    with pytest.raises(snapshot.BuildError, match="^config changed during build$"):
        _refresh(roots)
    assert snapshot.read_current(data_root) == first.snapshot_id
    assert list(first.path.parent.iterdir()) == [first.path]
    assert list((data_root / "curated/_staging").iterdir()) == []
    with duckdb.connect(str(data_root / "tt.duckdb")) as connection:
        assert connection.execute(
            "SELECT status, error FROM snapshot_log ORDER BY id DESC LIMIT 1"
        ).fetchone() == ("error", "config changed during build")


def test_keyboard_interrupt_is_logged(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, data_root = roots
    first = _refresh(roots)
    _add_bitstamp(data_root)

    def interrupt(*args, **kwargs) -> pl.DataFrame:
        raise KeyboardInterrupt("interrupted https://example.test/?token=private")

    monkeypatch.setattr(snapshot, "curate_bars", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _refresh(roots)
    assert snapshot.read_current(data_root) == first.snapshot_id
    with duckdb.connect(str(data_root / "tt.duckdb")) as connection:
        assert connection.execute(
            "SELECT status, error FROM snapshot_log ORDER BY id DESC LIMIT 1"
        ).fetchone() == ("error", "interrupted https://example.test/?token=***")
        assert connection.execute("SELECT count(*) FROM snapshot_log").fetchone() == (2,)
    state = snapshot.status(data_root, PUBLISHED_AT, 36)
    assert state.stale_reasons == ["last refresh failed"]


def test_started_row_reports_interrupted_or_running(roots: tuple[Path, Path]) -> None:
    _, data_root = roots
    first = _refresh(roots)
    with duckdb.connect(str(data_root / "tt.duckdb")) as connection:
        # A backwards clock still leaves this attempt last by its sequence id.
        connection.execute(
            "INSERT INTO snapshot_log (started_at, command, status) "
            "VALUES (?, 'rebuild', 'started')",
            [PUBLISHED_AT - timedelta(hours=1)],
        )
    state = snapshot.status(data_root, PUBLISHED_AT, 36)
    assert state.current_id == first.snapshot_id
    assert state.stale is True
    assert state.stale_reasons == ["refresh interrupted or running"]


@pytest.mark.parametrize("existing_log", [False, True])
def test_unlogged_publication_is_stale(roots: tuple[Path, Path], existing_log: bool) -> None:
    repo_root, data_root = roots
    if existing_log:
        _refresh(roots)
        _add_bitstamp(data_root)
    built = snapshot.build_snapshot(repo_root, data_root)
    snapshot.publish(data_root, built.snapshot_id)
    state = snapshot.status(data_root, PUBLISHED_AT, 36)
    assert state.current_id == built.snapshot_id
    assert state.stale is True
    assert state.stale_reasons == ["publication not logged"]
    assert state.published_at == (PUBLISHED_AT if existing_log else None)


def test_latest_ok_must_match_current(roots: tuple[Path, Path]) -> None:
    _, data_root = roots
    first = _refresh(roots)
    _add_bitstamp(data_root)
    _refresh(roots, PUBLISHED_AT + timedelta(hours=1))
    snapshot.publish(data_root, first.snapshot_id)
    state = snapshot.status(data_root, PUBLISHED_AT + timedelta(hours=2), 36)
    assert state.stale_reasons == ["publication not logged"]
    assert state.published_at == PUBLISHED_AT + timedelta(hours=1)
    assert state.age_hours == 4


def test_status_does_not_lock(roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    _, data_root = roots
    first = _refresh(roots)

    def fail_lock(*args, **kwargs) -> None:
        pytest.fail("status must not wait for the build lock")

    monkeypatch.setattr(snapshot, "flock", fail_lock)
    assert snapshot.status(data_root, PUBLISHED_AT, 36).current_id == first.snapshot_id


@pytest.mark.parametrize("has_log", [False, True])
def test_status_only_reads_database(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, has_log: bool
) -> None:
    _, data_root = roots
    if has_log:
        _refresh(roots)
    else:
        Manifest(data_root / "tt.duckdb")
    connect = duckdb.connect

    def read_only_connect(database: str):
        return connect(database, read_only=True)

    monkeypatch.setattr(snapshot.duckdb, "connect", read_only_connect)
    state = snapshot.status(data_root, PUBLISHED_AT, 36)
    assert state.published_at == (PUBLISHED_AT if has_log else None)
    assert state.last_failure is None
    assert state.stale is False
    with connect(str(data_root / "tt.duckdb"), read_only=True) as connection:
        tables = {name for (name,) in connection.execute("SHOW TABLES").fetchall()}
        assert ("snapshot_log" in tables) is has_log


def test_started_is_committed_and_connections_close_before_build(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, data_root = roots
    connect = duckdb.connect
    active = []
    connections = []

    @contextmanager
    def track_connection(*args, **kwargs):
        with connect(*args, **kwargs) as connection:
            connections.append(connection)
            active.append(connection)
            try:
                yield connection
            finally:
                active.remove(connection)

    def inspect_build(*args, **kwargs) -> pl.DataFrame:
        assert not active
        with connect(str(data_root / "tt.duckdb")) as connection:
            assert connection.execute(
                "SELECT status, finished_at, snapshot_id FROM snapshot_log ORDER BY id"
            ).fetchall() == [("started", None, None)]
        return curate_bars(*args, **kwargs)

    monkeypatch.setattr(snapshot.duckdb, "connect", track_connection)
    monkeypatch.setattr(snapshot, "curate_bars", inspect_build)
    _refresh(roots)
    assert len(connections) == 2
    assert not active
    snapshot.status(data_root, PUBLISHED_AT, 36)
    assert len(connections) == 3
    assert not active


@pytest.mark.parametrize("failures", [0, 2, 4])
def test_log_connection_retries_before_success(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    _, data_root = roots
    connect = duckdb.connect
    calls = 0
    waits: list[float] = []

    def fail_then_connect(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= failures:
            raise duckdb.IOException("database locked by another process")
        return connect(*args, **kwargs)

    monkeypatch.setattr(snapshot.duckdb, "connect", fail_then_connect)
    with snapshot._log_connection(data_root, sleep=waits.append) as connection:
        assert connection.execute("SELECT 1").fetchone() == (1,)
    assert calls == failures + 1
    assert waits == [0.1, 0.2, 0.4, 0.8][:failures]


def test_log_connection_does_not_retry_errors_after_connect(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, data_root = roots
    connect = duckdb.connect
    calls = 0
    waits: list[float] = []

    def track_connect(*args, **kwargs):
        nonlocal calls
        calls += 1
        return connect(*args, **kwargs)

    monkeypatch.setattr(snapshot.duckdb, "connect", track_connect)
    with pytest.raises(duckdb.IOException, match="query failed"):
        with snapshot._log_connection(data_root, sleep=waits.append):
            raise duckdb.IOException("query failed")
    assert calls == 1
    assert waits == []


@pytest.mark.parametrize("operation", ["refresh", "status"])
def test_database_connect_failure_is_clear(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    _, data_root = roots
    first = _refresh(roots)
    calls = 0
    waits: list[float] = []

    def fail_connect(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise duckdb.IOException("database locked by another process")

    monkeypatch.setattr(snapshot.duckdb, "connect", fail_connect)
    monkeypatch.setattr("time.sleep", waits.append)
    with pytest.raises(RuntimeError, match="connect.*snapshot log.*database locked"):
        if operation == "refresh":
            _refresh(roots)
        else:
            snapshot.status(data_root, PUBLISHED_AT, 36)
    assert snapshot.read_current(data_root) == first.snapshot_id
    assert calls == 5
    assert waits == [0.1, 0.2, 0.4, 0.8]


def test_files_and_directories_are_synced_in_publication_order(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, data_root = roots
    events: list[tuple[str, Path]] = []
    fsync, rename, replace = os.fsync, Path.rename, os.replace

    def track_sync(fd: int) -> None:
        events.append(("fsync", Path(os.readlink(f"/proc/self/fd/{fd}"))))
        fsync(fd)

    def track_rename(self: Path, target: Path) -> Path:
        events.append(("rename", target))
        return rename(self, target)

    def track_replace(src: Path, dst: Path) -> None:
        with duckdb.connect(str(data_root / "tt.duckdb")) as connection:
            assert connection.execute(
                "SELECT status, snapshot_id, finished_at FROM snapshot_log ORDER BY id DESC LIMIT 1"
            ).fetchone() == ("ok", src.read_text().strip(), PUBLISHED_AT)
        events.append(("replace", dst))
        replace(src, dst)

    monkeypatch.setattr(snapshot.os, "fsync", track_sync)
    monkeypatch.setattr(Path, "rename", track_rename)
    monkeypatch.setattr(snapshot.os, "replace", track_replace)
    result = _refresh(roots)
    staging = data_root / "curated/_staging" / result.snapshot_id
    rename_at = events.index(("rename", result.path))
    for path in (staging, *(staging / name for name in _snapshot_hashes(result.path))):
        assert events.index(("fsync", path)) < rename_at
    replace_at = events.index(("replace", data_root / "curated/CURRENT"))
    assert rename_at < events.index(("fsync", result.path.parent)) < replace_at
    assert events.index(("fsync", data_root / "curated/CURRENT.tmp")) < replace_at
    assert events.index(("fsync", data_root / "curated")) > replace_at


@pytest.mark.parametrize("had_current", [False, True])
def test_failure_after_current_swap_restores_previous(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, had_current: bool
) -> None:
    _, data_root = roots
    previous = _refresh(roots).snapshot_id if had_current else None
    if had_current:
        _add_bitstamp(data_root)
    fsync = os.fsync
    failed = False

    def fail_directory_sync(fd: int) -> None:
        nonlocal failed
        if Path(os.readlink(f"/proc/self/fd/{fd}")) == data_root / "curated" and not failed:
            failed = True
            raise OSError("curated directory sync failed")
        fsync(fd)

    monkeypatch.setattr(snapshot.os, "fsync", fail_directory_sync)
    with pytest.raises(OSError, match="curated directory sync failed"):
        _refresh(roots)
    assert failed
    assert snapshot.read_current(data_root) == previous
    assert snapshot.status(data_root, PUBLISHED_AT, 36).stale_reasons == ["last refresh failed"]


def test_raw_files_are_unchanged_by_refresh(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, data_root = roots
    raw_root = data_root / "raw"

    def raw_bytes() -> dict[str, bytes]:
        return {
            path.relative_to(raw_root).as_posix(): path.read_bytes()
            for path in raw_root.rglob("*")
            if path.is_file()
        }

    before = raw_bytes()
    _refresh(roots)
    assert raw_bytes() == before
    _add_bitstamp(data_root)
    before_failure = raw_bytes()

    def fail_write(*args, **kwargs) -> None:
        raise OSError("partial build")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", fail_write)
    with pytest.raises(OSError, match="partial build"):
        _refresh(roots)
    assert raw_bytes() == before_failure


@pytest.mark.parametrize("fail_build", [False, True])
def test_build_cleans_all_abandoned_staging_entries(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, fail_build: bool
) -> None:
    repo_root, data_root = roots
    staging = data_root / "curated/_staging"
    abandoned = staging / "old-id"
    abandoned.mkdir(parents=True)
    (abandoned / "partial.parquet").write_bytes(b"partial")
    (staging / "temporary-file").write_bytes(b"temporary")
    (staging / "raw-link").symlink_to(data_root / "raw", target_is_directory=True)

    def inspect_curation(*args, **kwargs) -> pl.DataFrame:
        assert list(staging.iterdir()) == []
        if fail_build:
            raise RuntimeError("failed after cleanup")
        return curate_bars(*args, **kwargs)

    monkeypatch.setattr(snapshot, "curate_bars", inspect_curation)
    if fail_build:
        with pytest.raises(RuntimeError, match="failed after cleanup"):
            snapshot.build_snapshot(repo_root, data_root)
    else:
        snapshot.build_snapshot(repo_root, data_root)
    assert list(staging.iterdir()) == []
    assert len(list((data_root / "raw").rglob("*.json"))) == 2
