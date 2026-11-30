from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from stat import S_IMODE

import pytest

from tt.store.raw import RawFileExists, RawStore

SOURCE = "bitstamp"
SERIES_ID = "BTC.spot.bitstamp"
FETCHED_AT = datetime(2026, 11, 30, 1, 2, 3, 456789, tzinfo=UTC)
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_write_raw_bytes(tmp_path: Path) -> None:
    raw_file = RawStore(tmp_path).write(SOURCE, SERIES_ID, FETCHED_AT, b"abc", "json")
    assert raw_file.path == tmp_path / "raw/bitstamp/BTC.spot.bitstamp/20261130T010203456789Z.json"
    assert raw_file.path.read_bytes() == b"abc"
    assert raw_file.sha256 == ABC_SHA256
    assert raw_file.bytes == 3
    assert raw_file.fetched_at == FETCHED_AT
    assert S_IMODE(raw_file.path.stat().st_mode) == 0o444


def test_raw_file_cannot_be_overwritten(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    raw_file = store.write(SOURCE, SERIES_ID, FETCHED_AT, b"abc", "json")
    for content in (b"abc", b"replacement"):
        with pytest.raises(RawFileExists):
            store.write(SOURCE, SERIES_ID, FETCHED_AT, content, "json")
        assert raw_file.path.read_bytes() == b"abc"
    assert list(raw_file.path.parent.iterdir()) == [raw_file.path]


def test_naive_fetch_time_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        RawStore(tmp_path).write(SOURCE, SERIES_ID, FETCHED_AT.replace(tzinfo=None), b"abc", "json")


def test_fetch_time_is_converted_to_utc(tmp_path: Path) -> None:
    fetched_at = datetime(2026, 11, 30, 12, tzinfo=timezone(timedelta(hours=10)))
    raw_file = RawStore(tmp_path).write(SOURCE, SERIES_ID, fetched_at, b"abc", "json")
    assert raw_file.path.name == "20261130T020000000000Z.json"
    assert raw_file.fetched_at.isoformat() == "2026-11-30T02:00:00+00:00"


def test_list_files_ignores_temp_and_sorts_by_fetch_time(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    files = [
        store.write(SOURCE, SERIES_ID, FETCHED_AT + timedelta(days=day), b"abc", "json")
        for day in (2, 0, 1)
    ]
    temp = files[0].path.parent / ".download.tmp"
    temp.write_bytes(b"incomplete")

    assert store.list_files(SOURCE, SERIES_ID) == [files[1], files[2], files[0]]
    assert temp.read_bytes() == b"incomplete"
