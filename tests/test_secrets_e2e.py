import json
import logging
from datetime import timedelta
from pathlib import Path

import duckdb
import httpx
import pytest
from polars.testing import assert_frame_equal
from test_cli_data import CFTC_HOST, FRED_HOST, NOW, invoke, recorded_response
from test_cli_data import repo as repo

from tt import cli
from tt.access import DataAccess
from tt.config import load_config
from tt.sources.fred import FredAdapter
from tt.sources.http import HttpClient
from tt.store import snapshot
from tt.store.curate import ParsedRaw, curate_observations
from tt.store.manifest import Manifest

KEY = "0123456789abcdef0123456789abcdef"
CPI = "US.macro.CPIAUCSL"
GOLD = "XAU.positioning.cftc"
UNRATE = "US.macro.UNRATE"
HANDCHECKED = Path(__file__).parent / "fixtures/handchecked"
CPI_PATH = HANDCHECKED / "fred_CPIAUCSL_1971-1973.json"
GOLD_PATH = HANDCHECKED / "cftc_gold_2021-06.json"


@pytest.fixture
def observation_payloads(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    monkeypatch.setenv("FRED_API_KEY", KEY)
    payloads = {"CPIAUCSL": CPI_PATH.read_bytes(), "088691": GOLD_PATH.read_bytes()}

    def respond(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if request.url.host == FRED_HOST:
            assert params["api_key"] == KEY
            if request.url.path.endswith("/observations"):
                symbol = params["series_id"]
                if symbol == "UNRATE":
                    return httpx.Response(500, text=f"Server error for credential {KEY}")
                if symbol in payloads:
                    return httpx.Response(200, content=payloads[symbol])
        if request.url.host == CFTC_HOST and params["cftc_contract_market_code"] in payloads:
            return httpx.Response(200, content=payloads[params["cftc_contract_market_code"]])
        return recorded_response(request)

    monkeypatch.setattr(
        cli,
        "make_client",
        lambda intervals: HttpClient(
            httpx.MockTransport(respond), min_interval_s=intervals, sleep=lambda _: None
        ),
    )
    return payloads


@pytest.fixture
def updated(repo: Path, observation_payloads: dict[str, bytes]) -> DataAccess:
    result = invoke("update")
    assert result.exit_code == 0, result.output
    return DataAccess(mode="live", data_root=repo / "data")


def test_fred_key_never_reaches_output_logs_database_or_files(
    repo: Path, observation_payloads: dict[str, bytes], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")
    caplog.set_level(logging.DEBUG, logger="httpcore")
    result = invoke("update")

    assert result.exit_code == 0, result.output
    assert KEY not in result.output
    assert KEY not in caplog.text
    data_root = repo / "data"
    current = snapshot.read_current(data_root)
    assert current and f"published snapshot {current}" in result.stdout
    assert "insufficient_overlap, 14 aligned closes" in result.stdout
    database = data_root / "tt.duckdb"
    rows = Manifest(database).rows(source="fred")
    assert {(row.series_id, row.status) for row in rows} == {
        (series.id, "error" if series.id == UNRATE else "ok")
        for series in load_config(repo).observations.values()
        if series.source == "fred"
    }
    assert all("api_key=***" in row.request_url_redacted for row in rows)
    (failure,) = [row for row in rows if row.series_id == UNRATE]
    assert failure.error and failure.error.startswith("HTTP 500 for https://")

    with duckdb.connect(str(database), read_only=True) as connection:
        for (table,) in connection.execute("SHOW TABLES").fetchall():
            for row in connection.table(table).fetchall():
                for value in row:
                    if isinstance(value, str):
                        assert KEY not in value, table
    for path in data_root.rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes(), path


def test_update_publishes_curated_observations(repo: Path, updated: DataAccess) -> None:
    config = load_config(repo)
    raw = ParsedRaw(NOW, CPI_PATH.name, FredAdapter.parse(CPI_PATH.read_bytes()))
    expected = curate_observations(config.observations[CPI], config, [raw])

    assert_frame_equal(updated.observations(series_id=CPI), expected.frame, check_exact=True)
    assert updated.observations(series_id=GOLD).height == 70
    assert updated.observations(series_id=GOLD, field="managed_money_long").height == 5
    assert updated.observations(field="managed_money_long").height == 5
    assert updated.quality()["observations"][CPI] == expected.notes


def test_observation_rebuild_is_deterministic_and_tracks_release_config(
    repo: Path, updated: DataAccess, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_client(intervals: dict[str, float]) -> HttpClient:
        pytest.fail("rebuild attempted to create an HTTP client")

    monkeypatch.setattr(cli, "make_client", fail_client)
    data_root = repo / "data"
    directory = data_root / "curated/snapshots" / updated.snapshot_id
    contents = {path.name: path.read_bytes() for path in directory.iterdir()}
    assert set(contents) == {"bars.parquet", "observations.parquet", "quality.json", "inputs.json"}
    for _ in range(2):
        result = invoke("rebuild")
        assert result.exit_code == 0, result.output
        assert f"published snapshot {updated.snapshot_id}" in result.stdout
        assert snapshot.read_current(data_root) == updated.snapshot_id
        assert {path.name: path.read_bytes() for path in directory.iterdir()} == contents

    path = repo / "config/curation.yaml"
    path.write_text(path.read_text().replace('time: "15:30"', 'time: "15:31"'))
    result = invoke("rebuild")
    assert result.exit_code == 0, result.output
    changed = DataAccess(mode="live", data_root=data_root)
    assert changed.snapshot_id != updated.snapshot_id
    before = updated.observations(series_id=GOLD)
    after = changed.observations(series_id=GOLD)
    assert_frame_equal(after.drop("available_at"), before.drop("available_at"), check_exact=True)
    assert after["available_at"].to_list() == [
        stamp + timedelta(minutes=1) for stamp in before["available_at"]
    ]


def test_observation_curation_failure_keeps_current(
    repo: Path, updated: DataAccess, observation_payloads: dict[str, bytes]
) -> None:
    report = json.loads(GOLD_PATH.read_bytes())[0]
    report["report_date_as_yyyy_mm_dd"] = "2031-12-30T00:00:00.000"
    observation_payloads["088691"] = json.dumps([report]).encode()
    result = invoke("update")

    assert result.exit_code == 1, result.output
    assert "after calendar coverage" in result.stdout
    assert f"still using snapshot {updated.snapshot_id}" in result.stdout
    assert snapshot.read_current(repo / "data") == updated.snapshot_id
    assert list((repo / "data/curated/_staging").iterdir()) == []
    status = invoke("status")
    assert status.exit_code == 0, status.output
    assert f"snapshot {updated.snapshot_id}" in status.stdout
    assert "stale: yes (last refresh failed" in status.stdout
    assert "after calendar coverage" in status.stdout


def test_check_lists_observations_in_order(repo: Path, updated: DataAccess) -> None:
    result = invoke("check")

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert (
        "US.macro.CPIAUCSL: 1971-10-01..1973-01-01, 16 periods, 65 vintages, 10 estimated, "
        "early lag 23 days"
    ) in lines
    assert (
        "XAU.positioning.cftc: 2021-06-01..2021-06-29, 5 periods, 70 vintages, 0 estimated"
    ) in lines
    assert "AUDUSD.spot.fred: no observations" in lines
    series_ids = load_config(repo).observations
    assert [prefix for line in lines if (prefix := line.partition(":")[0]) in series_ids] == sorted(
        series_ids
    )


def test_check_lists_missing_fields_and_single_source(
    repo: Path, observation_payloads: dict[str, bytes]
) -> None:
    reports = json.loads(GOLD_PATH.read_bytes())
    del reports[0]["swap__positions_spread_all"]
    observation_payloads["088691"] = json.dumps(reports).encode()
    observation_payloads["SP500"] = json.dumps(
        {
            "count": 1,
            "observations": [
                {
                    "date": "2025-06-02",
                    "realtime_start": "2025-06-03",
                    "realtime_end": "9999-12-31",
                    "value": "6000",
                }
            ],
        }
    ).encode()
    update = invoke("update")
    assert update.exit_code == 0, update.output
    result = invoke("check")

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert "SPX.spot.fred single_source (no cross-check)" in lines
    assert "  missing_field: 1" in lines
    access = DataAccess(mode="live", data_root=repo / "data")
    quality = access.quality()
    assert quality["observations"][GOLD]["missing_fields"] == [["2021-06-01", "swap_spread"]]
    (issue,) = [issue for issue in quality["issues"] if issue["check"] == "missing_field"]
    assert (issue["series_id"], issue["severity"]) == (GOLD, "warning")
