"""Fetch configured series and record their raw downloads."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import chain
from pathlib import Path

from tt.config import Config, load_secrets
from tt.sources.http import FetchError, HttpClient, redact_error
from tt.sources.registry import get_adapter, get_parser, min_interval_s
from tt.store.manifest import Manifest
from tt.store.raw import RawFile, RawStore


@dataclass(frozen=True)
class FetchOutcome:
    series_id: str
    ok: bool
    n_payloads: int
    error: str | None


def _payload_clock(
    now: Callable[[], datetime], previous: datetime | None
) -> Callable[[], datetime]:
    def fetched_at() -> datetime:
        nonlocal previous
        timestamp = now()
        # Raw filenames have microsecond resolution and must be unique per series.
        if previous is not None and timestamp <= previous:
            timestamp = previous + timedelta(microseconds=1)
        previous = timestamp
        return timestamp

    return fetched_at


def _latest_stored_day(store: RawStore, source: str, series_id: str) -> date | None:
    """The newest bar date in the raw files on disk, whatever fetch produced it."""
    parse = get_parser(source)
    latest: date | None = None
    for raw_file in store.list_files(source, series_id):
        bars = parse(raw_file.path.read_bytes(), raw_file.path.name)
        if bars.height:
            newest = bars["bar_start"].max()
            assert isinstance(newest, datetime)
            if latest is None or newest.date() > latest:
                latest = newest.date()
    return latest


def _latest_observation_start(
    files: list[RawFile], source: str, *, field: str | None = None
) -> date | None:
    parse = get_parser(source)
    latest: dict[str, date] = {}
    for raw_file in files:
        observations = parse(raw_file.path.read_bytes(), raw_file.path.name)
        if field is not None:
            observations = observations.filter(observations["field"] == field)
        for column in ("realtime_start", "period_date"):
            newest = observations[column].max()
            if isinstance(newest, date) and (column not in latest or newest > latest[column]):
                latest[column] = newest
    return latest.get("realtime_start", latest.get("period_date"))


def _count_files(n: int) -> str:
    return f"{n} file" if n == 1 else f"{n} files"


def fetch_all(
    repo_root: Path,
    data_root: Path,
    config: Config,
    client_factory: Callable[[dict[str, float]], HttpClient],
    now: Callable[[], datetime],
    progress: Callable[[str], None] = lambda _: None,
) -> list[FetchOutcome]:
    manifest = Manifest(data_root / "tt.duckdb")
    store = RawStore(data_root)
    secrets = load_secrets(repo_root)
    outcomes: list[FetchOutcome] = []
    clients: dict[str, HttpClient] = {}
    bar_series = (
        (series, instrument)
        for instrument in config.instruments.values()
        for series in instrument.series.values()
    )
    observation_series = ((series, None) for _, series in sorted(config.observations.items()))
    all_series = list(chain(bar_series, observation_series))
    with ExitStack() as stack:
        for number, (series, instrument) in enumerate(all_series, start=1):
            source = series.source
            progress(f"[{number}/{len(all_series)}] {series.id} from {source}")
            request_url = source
            n_payloads = 0
            try:
                latest = next(
                    (
                        row.fetched_at
                        for row in reversed(manifest.rows(series_id=series.id))
                        if row.status == "ok"
                    ),
                    None,
                )
                # Resume from stored data so a partial backfill cannot leave a hole.
                if instrument is None:
                    files = store.list_files(source, series.id)
                    field = series.symbol if source == "worldbank" else None
                    start = _latest_observation_start(files, source, field=field)
                    if files and (latest is None or files[-1].fetched_at > latest):
                        latest = files[-1].fetched_at
                else:
                    stored = _latest_stored_day(store, source, series.id)
                    start = stored - timedelta(days=3) if stored else instrument.history_start
                    if start is None:
                        raise ValueError(f"No history_start configured for {instrument.id}")
                end = now().date()
                progress(f"  fetching {start or 'all history'} to {end}")
                if source not in clients:
                    client = client_factory(min_interval_s(source))
                    stack.callback(client.close)
                    clients[source] = client
                adapter = get_adapter(source, clients[source], _payload_clock(now, latest), secrets)
                for payload in adapter.fetch(series, start, end):
                    request_url = payload.request_url_redacted
                    raw_file = store.write(
                        source, series.id, payload.fetched_at, payload.content, payload.ext
                    )
                    manifest.record_ok(raw_file, source, series.id, request_url)
                    n_payloads += 1
                    progress(f"  saved file {n_payloads} ({len(payload.content):,} bytes)")
            except Exception as error:
                message = redact_error(str(error))
                if isinstance(error, FetchError):
                    _, _, url = message.partition(" for ")
                    if url.startswith(("https://", "http://")):
                        request_url = url
                manifest.record_error(source, series.id, now(), request_url, message)
                outcomes.append(FetchOutcome(series.id, False, n_payloads, message))
                progress(f"  failed after {_count_files(n_payloads)}: {message}")
            else:
                outcomes.append(FetchOutcome(series.id, True, n_payloads, None))
                progress(f"  done, {_count_files(n_payloads)}")
    return outcomes
