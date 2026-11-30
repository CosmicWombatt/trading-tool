"""Fetch configured series and record their raw downloads."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from tt.config import Config
from tt.sources.http import FetchError, HttpClient, redact_error
from tt.sources.registry import get_adapter, get_parser, min_interval_s
from tt.store.manifest import Manifest
from tt.store.raw import RawStore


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
        bars = parse(raw_file.path.read_bytes())
        if bars.height:
            newest = bars["bar_start"].max()
            assert isinstance(newest, datetime)
            if latest is None or newest.date() > latest:
                latest = newest.date()
    return latest


def fetch_all(
    repo_root: Path,
    data_root: Path,
    config: Config,
    client_factory: Callable[[dict[str, float]], HttpClient],
    now: Callable[[], datetime],
) -> list[FetchOutcome]:
    manifest = Manifest(data_root / "tt.duckdb")
    store = RawStore(data_root)
    outcomes: list[FetchOutcome] = []
    clients: dict[str, HttpClient] = {}
    with ExitStack() as stack:
        for instrument in config.instruments.values():
            for series in instrument.series.values():
                source = series.source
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
                    # Resume from stored data, not from the last fetch time: a backfill
                    # that failed part-way must not leave a hole.
                    stored = _latest_stored_day(store, source, series.id)
                    start = stored - timedelta(days=3) if stored else instrument.history_start
                    if start is None:
                        raise ValueError(f"No history_start configured for {instrument.id}")
                    end = now().date()
                    if source not in clients:
                        client = client_factory(min_interval_s(source))
                        stack.callback(client.close)
                        clients[source] = client
                    adapter = get_adapter(source, clients[source], _payload_clock(now, latest))
                    for payload in adapter.fetch(series, start, end):
                        request_url = payload.request_url_redacted
                        raw_file = store.write(
                            source, series.id, payload.fetched_at, payload.content, payload.ext
                        )
                        manifest.record_ok(raw_file, source, series.id, request_url)
                        n_payloads += 1
                except Exception as error:
                    message = redact_error(str(error))
                    if isinstance(error, FetchError):
                        _, _, url = message.partition(" for ")
                        if url.startswith(("https://", "http://")):
                            request_url = url
                    manifest.record_error(source, series.id, now(), request_url, message)
                    outcomes.append(FetchOutcome(series.id, False, n_payloads, message))
                else:
                    outcomes.append(FetchOutcome(series.id, True, n_payloads, None))
    return outcomes
