from datetime import UTC, datetime, timedelta
from pathlib import Path

from tt.store.manifest import Manifest
from tt.store.raw import RawStore

SOURCE = "bitstamp"
SERIES_ID = "BTC.spot.bitstamp"
FETCHED_AT = datetime(2026, 11, 30, tzinfo=UTC)
URL = "https://x.org/a"
KEYED_URL = f"{URL}?api_key=SECRET123"


def test_manifest_records_success_and_failure(tmp_path: Path) -> None:
    raw_file = RawStore(tmp_path).write(SOURCE, SERIES_ID, FETCHED_AT, b"abc", "json")
    manifest = Manifest(tmp_path / "tt.duckdb")
    manifest.record_ok(raw_file, SOURCE, SERIES_ID, KEYED_URL)
    manifest.record_error(SOURCE, SERIES_ID, FETCHED_AT + timedelta(seconds=1), URL, "HTTP 500")

    ok, error = manifest.rows()
    assert (ok.status, error.status) == ("ok", "error")
    assert (ok.fetched_at, error.fetched_at) == (FETCHED_AT, FETCHED_AT + timedelta(seconds=1))
    assert (ok.sha256, ok.bytes, ok.path) == (raw_file.sha256, 3, raw_file.path)
    assert ok.request_url_redacted == f"{URL}?api_key=***"
    assert ok.error is None
    assert (error.sha256, error.bytes, error.path) == (None, None, None)
    assert error.error == "HTTP 500"
    assert manifest.rows(source=SOURCE, series_id=SERIES_ID) == [ok, error]
    assert manifest.rows(source="other") == []
    assert manifest.rows(series_id="other") == []


def test_manifest_redacts_url_and_error_before_writing(tmp_path: Path) -> None:
    path = tmp_path / "tt.duckdb"
    manifest = Manifest(path)
    manifest.record_error(SOURCE, SERIES_ID, FETCHED_AT, KEYED_URL, f"failed to fetch {KEYED_URL}")

    (row,) = manifest.rows()
    assert row.request_url_redacted == f"{URL}?api_key=***"
    assert row.error == f"failed to fetch {URL}?api_key=***"
    assert b"SECRET123" not in path.read_bytes()
