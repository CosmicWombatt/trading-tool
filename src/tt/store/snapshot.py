"""Build deterministic curated snapshots and publish them atomically.

Lock-owning public entry points delegate only to private helpers while the lock
is held. A helper must never re-enter a public snapshot function under the lock.
Status reads use the atomic CURRENT pointer without acquiring the writer lock.
"""

import hashlib
import importlib.metadata
import json
import os
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from fcntl import LOCK_EX, flock
from itertools import zip_longest
from pathlib import Path

import duckdb
import polars as pl

from tt.config import ConfigError, content_hash, load_config
from tt.quality.checks import Issue, QualityReport, run_checks, run_observation_checks
from tt.sources.http import redact_error
from tt.sources.registry import get_parser
from tt.store.curate import (
    BARS_SCHEMA,
    OBSERVATIONS_SCHEMA,
    ParsedRaw,
    curate_bars,
    curate_observations,
)
from tt.store.raw import _FETCH_TIME_FORMAT, RawStore

_PACKAGE_DIR = Path(__file__).parents[1]
_TIMEFRAME_ORDER = {"1d": 0, "1w": 1, "1M": 2}
_CREATE_LOG = """
    CREATE TABLE IF NOT EXISTS snapshot_log (
        id BIGINT PRIMARY KEY DEFAULT nextval('snapshot_log_id_seq'),
        started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ, command VARCHAR,
        status VARCHAR, snapshot_id VARCHAR, error VARCHAR
    )
"""
type RawEntry = tuple[str, str, str, str]


class BuildError(RuntimeError):
    """A snapshot could not be built or failed a blocking quality check."""

    def __init__(self, message: str, issues: Iterable[Issue] = ()) -> None:
        super().__init__(message)
        self.issues = list(issues)


@dataclass(frozen=True)
class BuildResult:
    snapshot_id: str
    path: Path
    report: QualityReport


RefreshResult = BuildResult


@dataclass(frozen=True)
class Status:
    current_id: str | None
    published_at: datetime | None
    age_hours: float | None
    stale: bool
    stale_reasons: list[str]
    last_failure: str | None
    failed_series: list[str]


def _json_default(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Cannot encode {type(value).__name__} as canonical JSON")


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default).encode(
        "utf-8"
    )


def code_version(package_dir: Path = _PACKAGE_DIR) -> str:
    return _code_version(package_dir)


def _code_version(package_dir: Path = _PACKAGE_DIR) -> str:
    files = [
        path
        for directory in ("sources", "store", "quality")
        for path in (package_dir / directory).rglob("*.py")
        if path.is_file()
    ]
    files.extend(
        path for name in ("config.py", "calendar.py") if (path := package_dir / name).is_file()
    )
    pairs = sorted(
        [
            (
                path.relative_to(package_dir).as_posix(),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            for path in files
        ]
        + [("polars", importlib.metadata.version("polars"))]
    )
    return hashlib.sha256(_canonical_json(pairs)).hexdigest()


def compute_snapshot_id(
    raw_entries: Iterable[RawEntry], config_hashes: Mapping[str, str], code: str
) -> str:
    return _compute_snapshot_id(raw_entries, config_hashes, code)


def _compute_snapshot_id(
    raw_entries: Iterable[RawEntry], config_hashes: Mapping[str, str], code: str
) -> str:
    inputs = {"code": code, "config": dict(config_hashes), "raw": sorted(raw_entries)}
    return hashlib.sha256(_canonical_json(inputs)).hexdigest()


@contextmanager
def _snapshot_lock(data_root: Path) -> Iterator[None]:
    # The data directory is stable across publications and needs no lock file.
    fd = os.open(data_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(fd, LOCK_EX)
        yield
    finally:
        os.close(fd)


def _same_files(staging: Path, existing: Path) -> bool:
    if existing.is_symlink() or not existing.is_dir():
        return False
    names = sorted(path.name for path in staging.iterdir())
    if names != sorted(path.name for path in existing.iterdir()):
        return False
    for name in names:
        previous = existing / name
        if previous.is_symlink() or not previous.is_file():
            return False
        with (staging / name).open("rb") as left, previous.open("rb") as right:
            left_chunks = iter(lambda: left.read(1024 * 1024), b"")
            right_chunks = iter(lambda: right.read(1024 * 1024), b"")
            if any(a != b for a, b in zip_longest(left_chunks, right_chunks)):
                return False
    return True


def _config_hashes(repo_root: Path) -> dict[str, str]:
    config_dir = repo_root / "config"
    config_files = [config_dir / "instruments.yaml", config_dir / "curation.yaml"]
    config_files.extend(sorted((config_dir / "calendars").glob("*.yaml")))
    return {path.relative_to(config_dir).as_posix(): content_hash(path) for path in config_files}


def _clear_staging(data_root: Path) -> Path:
    staging_root = data_root / "curated/_staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    for path in staging_root.iterdir():
        if path.is_symlink() or not path.is_dir():
            path.unlink()
        else:
            shutil.rmtree(path)
    return staging_root


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _build_snapshot(repo_root: Path, data_root: Path) -> BuildResult:
    staging_root = _clear_staging(data_root)
    config_hashes = _config_hashes(repo_root)
    config = load_config(repo_root)
    # YAML key order is ignored by the content hash and must also be ignored by checks.
    config = replace(config, instruments=dict(sorted(config.instruments.items())))
    store = RawStore(data_root)
    frames: list[pl.DataFrame] = []
    raw_inputs: list[dict[str, str]] = []
    fetch_times: list[datetime] = []

    def load_raw(source: str, series_id: str) -> list[ParsedRaw]:
        files = store.list_files(source, series_id)
        if not files:
            return []
        parse = get_parser(source)
        parsed = []
        for file in files:
            frame = parse(file.path.read_bytes(), file.path.name)
            parsed.append(ParsedRaw(file.fetched_at, file.path.name, frame))
            fetch_times.append(file.fetched_at)
            raw_inputs.append(
                {
                    "source": source,
                    "series_id": series_id,
                    "file": file.path.relative_to(data_root).as_posix(),
                    "sha256": file.sha256,
                }
            )
        return parsed

    for instrument in config.instruments.values():
        for series_id, series in sorted(instrument.series.items()):
            parsed = load_raw(series.source, series_id)
            if not parsed:
                continue
            frames.append(
                curate_bars(
                    series,
                    instrument,
                    config.bar_calendar(series.calendar),
                    config.curation.bar_delay_minutes[series.source],
                    parsed,
                )
            )
    bar_as_of = max(fetch_times, default=None)
    observation_frames: list[pl.DataFrame] = []
    observation_notes: dict[str, dict[str, object]] = {}
    for series_id, series in sorted(config.observations.items()):
        parsed = load_raw(series.source, series_id)
        if parsed:
            curated = curate_observations(series, config, parsed)
            observation_frames.append(curated.frame)
            observation_notes[series_id] = curated.notes

    if not raw_inputs:
        raise BuildError("No raw files for any configured series")

    # Let checks report schema violations before concatenation or sorting can fail.
    invalid = next((frame for frame in frames if frame.schema != BARS_SCHEMA), None)
    bars = (
        invalid
        if invalid is not None
        else pl.concat(frames or [pl.DataFrame(schema=BARS_SCHEMA)]).sort(
            "series_id", pl.col("timeframe").replace_strict(_TIMEFRAME_ORDER), "bar_start"
        )
    )
    invalid_observations = next(
        (frame for frame in observation_frames if frame.schema != OBSERVATIONS_SCHEMA), None
    )
    observations = (
        invalid_observations
        if invalid_observations is not None
        else pl.concat(observation_frames or [pl.DataFrame(schema=OBSERVATIONS_SCHEMA)])
    )
    report = run_checks(bars, config, as_of=bar_as_of or max(fetch_times))
    observation_issues = run_observation_checks(observations, observation_notes)
    report = replace(report, issues=[*report.issues, *observation_issues])
    blocking = [issue for issue in report.issues if issue.severity == "blocking"]
    if blocking:
        checks = ", ".join(sorted({issue.check for issue in blocking}))
        raise BuildError(f"Blocking quality checks failed: {checks}", blocking)

    code = _code_version()
    raw_entries = (
        (item["source"], item["series_id"], Path(item["file"]).name, item["sha256"])
        for item in raw_inputs
    )
    snapshot_id = _compute_snapshot_id(raw_entries, config_hashes, code)
    raw_inputs.sort(key=lambda item: (item["source"], item["series_id"], item["file"]))
    inputs = {
        "snapshot_id": snapshot_id,
        "raw": raw_inputs,
        "config_hashes": config_hashes,
        "code_version": code,
    }
    quality = {
        "issues": [asdict(issue) for issue in report.issues],
        "cross_checks": [asdict(check) for check in report.cross_checks],
        "observations": observation_notes,
    }

    curated = data_root / "curated"
    staging = staging_root / snapshot_id
    destination = curated / "snapshots" / snapshot_id
    staging.mkdir()
    try:
        report.bars.write_parquet(staging / "bars.parquet", compression="zstd", statistics=True)
        observations.write_parquet(
            staging / "observations.parquet", compression="zstd", statistics=True
        )
        (staging / "quality.json").write_bytes(_canonical_json(quality) + b"\n")
        (staging / "inputs.json").write_bytes(_canonical_json(inputs) + b"\n")
        for path in sorted(staging.iterdir()):
            _fsync_path(path)
        _fsync_path(staging)
        try:
            final_hashes = _config_hashes(repo_root)
        except ConfigError as error:
            raise BuildError("config changed during build") from error
        if config_hashes != final_hashes:
            raise BuildError("config changed during build")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            if not _same_files(staging, destination):
                raise BuildError(f"non-deterministic rebuild for snapshot {snapshot_id}")
        else:
            staging.rename(destination)
            _fsync_path(destination.parent)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return BuildResult(snapshot_id, destination, report)


def build_snapshot(repo_root: Path, data_root: Path) -> BuildResult:
    data_root.mkdir(parents=True, exist_ok=True)
    with _snapshot_lock(data_root):
        return _build_snapshot(repo_root, data_root)


def _publish(data_root: Path, snapshot_id: str) -> None:
    current = data_root / "curated/CURRENT"
    current.parent.mkdir(parents=True, exist_ok=True)
    temporary = current.with_name("CURRENT.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(f"{snapshot_id}\n".encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, current)
        _fsync_path(current.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def publish(data_root: Path, snapshot_id: str) -> None:
    data_root.mkdir(parents=True, exist_ok=True)
    with _snapshot_lock(data_root):
        _publish(data_root, snapshot_id)


def read_current(data_root: Path) -> str | None:
    return _read_current(data_root)


def _read_current(data_root: Path) -> str | None:
    try:
        return (data_root / "curated/CURRENT").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None


def _restore_current(data_root: Path, previous: str | None) -> None:
    if previous is not None:
        _publish(data_root, previous)
    else:
        current = data_root / "curated/CURRENT"
        temporary = current.with_name("CURRENT.tmp")
        os.replace(current, temporary)
        temporary.unlink()
        _fsync_path(current.parent)


@contextmanager
def _log_connection(
    data_root: Path, sleep: Callable[[float], None] | None = None
) -> Iterator[duckdb.DuckDBPyConnection]:
    db_path = data_root / "tt.duckdb"
    pause = time.sleep if sleep is None else sleep
    for attempt in range(5):
        try:
            connection = duckdb.connect(str(db_path))
        except Exception as error:
            if attempt == 4:
                raise RuntimeError(
                    f"Could not connect to snapshot log at {db_path}: {redact_error(str(error))}"
                ) from error
            pause(0.1 * 2**attempt)
        else:
            with connection as opened:
                yield opened
            return


def _ensure_log(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute("CREATE SEQUENCE IF NOT EXISTS snapshot_log_id_seq")
    connection.execute(_CREATE_LOG)


def _start_refresh(data_root: Path, started_at: datetime, command: str) -> int:
    with _log_connection(data_root) as connection:
        connection.begin()
        _ensure_log(connection)
        (attempt_id,) = connection.execute(
            "INSERT INTO snapshot_log (started_at, command, status) "
            "VALUES (?, ?, 'started') RETURNING id",
            [started_at, command],
        ).fetchall()[0]
        connection.commit()
    return attempt_id


def _finish_refresh(
    data_root: Path,
    attempt_id: int,
    finished_at: datetime,
    outcome: str,
    snapshot_id: str | None,
    error: str | None = None,
) -> None:
    with _log_connection(data_root) as connection:
        connection.execute(
            "UPDATE snapshot_log SET finished_at = ?, status = ?, snapshot_id = ?, error = ? "
            "WHERE id = ?",
            [finished_at, outcome, snapshot_id, error, attempt_id],
        )


def _refresh(
    repo_root: Path, data_root: Path, now: Callable[[], datetime], command: str
) -> RefreshResult:
    attempt_id = _start_refresh(data_root, now(), command)
    previous = None
    publishing = False
    try:
        previous = _read_current(data_root)
        result = _build_snapshot(repo_root, data_root)
        _finish_refresh(data_root, attempt_id, now(), "ok", result.snapshot_id)
        publishing = True
        _publish(data_root, result.snapshot_id)
    except BaseException as error:
        try:
            if publishing and _read_current(data_root) != previous:
                _restore_current(data_root, previous)
        finally:
            _finish_refresh(data_root, attempt_id, now(), "error", None, redact_error(str(error)))
        raise
    return result


def refresh(
    repo_root: Path, data_root: Path, now: Callable[[], datetime], command: str
) -> RefreshResult:
    data_root.mkdir(parents=True, exist_ok=True)
    with _snapshot_lock(data_root):
        return _refresh(repo_root, data_root, now, command)


def status(data_root: Path, now: datetime, stale_after_hours: int) -> Status:
    current_id = _read_current(data_root)
    published_at = None
    last_failure = None
    latest_status = None
    latest_ok_id = None
    failed_series: list[str] = []
    if (data_root / "tt.duckdb").is_file():
        with _log_connection(data_root) as connection:
            tables = {name for (name,) in connection.execute("SHOW TABLES").fetchall()}
            if "snapshot_log" in tables:
                latest = connection.execute(
                    "SELECT status FROM snapshot_log ORDER BY id DESC LIMIT 1"
                ).fetchone()
                latest_status = latest[0] if latest else None
                latest_ok = connection.execute(
                    "SELECT snapshot_id, finished_at FROM snapshot_log WHERE status = 'ok' "
                    "ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if latest_ok:
                    latest_ok_id, published_at = latest_ok
                failure = connection.execute(
                    "SELECT error FROM snapshot_log WHERE status = 'error' ORDER BY id DESC LIMIT 1"
                ).fetchone()
                last_failure = failure[0] if failure else None
            if "raw_manifest" in tables:
                failed_series = [
                    series_id
                    for (series_id,) in connection.execute("""
                        SELECT series_id FROM raw_manifest
                        QUALIFY row_number() OVER (
                            PARTITION BY series_id
                            ORDER BY fetched_at DESC, source DESC, status DESC, path DESC,
                                     sha256 DESC, bytes DESC, request_url_redacted DESC, error DESC
                        ) = 1 AND status = 'error'
                        ORDER BY series_id
                    """).fetchall()
                ]

    stale_reasons = []
    if latest_status == "error":
        stale_reasons.append("last refresh failed")
    if latest_status == "started":
        stale_reasons.append("refresh interrupted or running")
    if latest_ok_id != current_id:
        stale_reasons.append("publication not logged")
    if failed_series:
        stale_reasons.append("fetch failing: " + ", ".join(failed_series))
    age_hours = None
    if published_at is not None:
        published_at = published_at.astimezone(UTC)
    if current_id is not None:
        inputs_path = data_root / "curated/snapshots" / current_id / "inputs.json"
        inputs = json.loads(inputs_path.read_bytes())
        newest_fetch = max(
            datetime.strptime(
                Path(item["file"]).name.partition(".")[0], _FETCH_TIME_FORMAT
            ).replace(tzinfo=UTC)
            for item in inputs["raw"]
        )
        age_hours = (now - newest_fetch).total_seconds() / 3600
        if age_hours > stale_after_hours:
            stale_reasons.append(f"older than {stale_after_hours} hours")
    return Status(
        current_id,
        published_at,
        age_hours,
        bool(stale_reasons),
        stale_reasons,
        last_failure,
        failed_series,
    )
