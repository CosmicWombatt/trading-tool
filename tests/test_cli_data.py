import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copytree

import httpx
import pytest
from typer.testing import CliRunner, Result
from worldbank_fixture import HOSTS, PAGE, WORKBOOK, pink_sheet, worldbank_response

from tt import cli
from tt.config import load_config
from tt.sources.http import HttpClient
from tt.store import snapshot
from tt.store.manifest import Manifest
from tt.store.raw import RawStore

FIXTURES = Path(__file__).parent / "fixtures/sources"
BITSTAMP = "BTC.spot.bitstamp"
COINBASE = "BTC.spot.coinbase"
NOW = datetime(2026, 11, 30, 12, tzinfo=UTC)
MARCH_1 = date(2024, 3, 1)
FRED_HOST = "api.stlouisfed.org"
CFTC_HOST = "publicreporting.cftc.gov"
COINMETRICS_HOST = "community-api.coinmetrics.io"
YAHOO_HOST = "query1.finance.yahoo.com"
DUKASCOPY_HOST = "datafeed.dukascopy.com"
HANDCHECKED = Path(__file__).parent / "fixtures/handchecked"
# Yahoo symbol -> a recorded payload from the same exchange session and calendar.
YAHOO_FIXTURES = {
    "GLD": "yahoo_GLD_2024-03-18_3w.json",
    "IAU": "yahoo_GLD_2024-03-18_3w.json",
    "SLV": "yahoo_GLD_2024-03-18_3w.json",
    "GC=F": "yahoo_GC_2024-03-18_3w.json",
    "SI=F": "yahoo_GC_2024-03-18_3w.json",
    "^AXJO": "yahoo_AXJO_2024-03-18_3w.json",
    "STW.AX": "yahoo_AXJO_2024-03-18_3w.json",
}
YAHOO_FIXTURES_BY_SERIES = (
    "XAU.tradable.GLD",
    "XAU.tradable.IAU",
    "XAU.futures.GC",
    "XAG.tradable.SLV",
    "XAG.futures.SI",
    "ASX200.spot.yahoo",
    "ASX200.tradable.STW",
)
YAHOO_START = datetime(2024, 3, 18, tzinfo=UTC)
EMPTY_CHART = {
    "chart": {
        "result": [
            {
                "timestamp": [],
                "indicators": {
                    "quote": [{k: [] for k in ("open", "high", "low", "close", "volume")}]
                },
            }
        ],
        "error": None,
    }
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    copytree(Path(__file__).parents[1] / "config", root / "config")
    nested = root / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    monkeypatch.setattr(cli, "now", lambda: NOW, raising=False)
    return root


def recorded_response(request: httpx.Request) -> httpx.Response:
    params = request.url.params
    if request.url.host in HOSTS:
        return worldbank_response(request)
    if request.url.host == YAHOO_HOST:
        symbol = request.url.path.rsplit("/", 1)[1]
        period1 = datetime.fromtimestamp(int(params["period1"]), UTC)
        period2 = datetime.fromtimestamp(int(params["period2"]), UTC)
        if period1 <= YAHOO_START < period2:
            return httpx.Response(200, content=(HANDCHECKED / YAHOO_FIXTURES[symbol]).read_bytes())
        return httpx.Response(200, json=EMPTY_CHART)
    if request.url.host == DUKASCOPY_HOST:
        if request.url.path.endswith("/2025/BID_candles_day_1.bi5"):
            return httpx.Response(
                200, content=(FIXTURES / "dukascopy_XAUUSD_2025_day.bi5").read_bytes()
            )
        return httpx.Response(200, content=b"")
    if request.url.host == FRED_HOST:
        if request.url.path.endswith("/vintagedates"):
            return httpx.Response(200, json={"count": 1, "vintage_dates": ["1972-07-21"]})
        assert request.url.path.endswith("/observations")
        return httpx.Response(200, json={"count": 0, "observations": []})
    if request.url.host == CFTC_HOST:
        return httpx.Response(200, json=[])
    if request.url.host == COINMETRICS_HOST:
        return httpx.Response(
            200, content=(FIXTURES / "coinmetrics_btc_2024-03-25_7d.json").read_bytes()
        )
    if request.url.host == "www.bitstamp.net":
        start = datetime.fromtimestamp(int(params["start"]), UTC).date()
        days = int(params["limit"])
        if start <= MARCH_1 < start + timedelta(days=days):
            return httpx.Response(
                200, content=(FIXTURES / "bitstamp_2024-03-01_14d.json").read_bytes()
            )
        return httpx.Response(200, json={"data": {"pair": "BTC/USD", "ohlc": []}})
    assert request.url.host == "api.exchange.coinbase.com"
    if (
        date.fromisoformat(params["start"][:10])
        <= MARCH_1
        <= date.fromisoformat(params["end"][:10])
    ):
        return httpx.Response(200, content=(FIXTURES / "coinbase_2024-03-01_14d.json").read_bytes())
    return httpx.Response(200, json=[])


def invoke(command: str, *options: str) -> Result:
    return CliRunner().invoke(cli.app, ["data", command, *options])


@pytest.fixture
def mock_http(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []
    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return recorded_response(request)

    monkeypatch.setattr(
        cli,
        "make_client",
        lambda intervals: HttpClient(
            httpx.MockTransport(respond), min_interval_s=intervals, sleep=lambda _: None
        ),
        raising=False,
    )
    return requests


def test_update(repo: Path, mock_http: list[httpx.Request]) -> None:
    result = invoke("update")
    assert result.exit_code == 0, result.output
    data_root = repo / "data"
    current = snapshot.read_current(data_root)
    assert current and f"published snapshot {current}" in result.stdout
    assert "api_key" not in result.output
    assert "insufficient_overlap, 14 aligned closes" in result.stdout
    rows = Manifest(data_root / "tt.duckdb").rows()
    assert len(rows) == sum(
        str(request.url) != PAGE and not request.url.path.endswith("/vintagedates")
        for request in mock_http
    )
    config = load_config(repo)
    bar_series = [s for instrument in config.instruments.values() for s in instrument.series]
    assert {(row.series_id, row.status) for row in rows} == {
        *((series_id, "ok") for series_id in bar_series),
        *((series_id, "ok") for series_id in config.observations),
    }
    from tt.access import DataAccess

    access = DataAccess(mode="live", data_root=data_root)
    assert access.snapshot_id == current
    assert access.bars(series_id=COINBASE, timeframe="1d").height == 14
    assert access.bars(series_id=BITSTAMP, timeframe="1d").height == 14
    assert access.quality()["cross_checks"][0]["n_overlap"] == 14
    for series_id in YAHOO_FIXTURES_BY_SERIES:
        assert access.bars(series_id=series_id, timeframe="1d").height > 0, series_id
    for series_id in ("XAU.spot.dukascopy", "XAG.spot.dukascopy"):
        assert access.bars(series_id=series_id, timeframe="1d").height > 0, series_id

    check = invoke("check")
    assert check.exit_code == 0, check.output
    for series_id in (*YAHOO_FIXTURES_BY_SERIES, "XAU.spot.dukascopy", "XAG.spot.dukascopy"):
        # One run per series: weekends and Good Friday do not split it.
        assert check.stdout.count(f"{series_id} single_source:") == 1, series_id
    assert "XAU.tradable.GLD single_source: 2024-03-18..2024-04-05 (14 days)" in check.stdout
    paired = {pair[side] for pair in access.quality()["cross_checks"] for side in ("left", "right")}
    assert paired == {BITSTAMP, COINBASE}
    onchain = access.observations(series_id="BTC.onchain.coinmetrics")
    assert onchain.height == 49
    assert onchain["estimated"].all()
    for instrument, values in (("XAU", [2034.48, 2023.27, 2158.37]), ("XAG", [23.08, 24.64])):
        series_id = f"{instrument}.monthly_context.worldbank"
        monthly = access.observations(series_id=series_id, field="value")
        assert monthly["value"].to_list() == values
        (raw,) = RawStore(data_root).list_files("worldbank", series_id)
        assert raw.path.suffix == ".xlsx"
        assert raw.path.read_bytes() == pink_sheet()
        (row,) = Manifest(data_root / "tt.duckdb").rows(series_id=series_id)
        assert row.request_url_redacted == WORKBOOK


def test_update_with_one_source_failing(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.exchange.coinbase.com":
            return httpx.Response(500)
        return recorded_response(request)

    monkeypatch.setattr(
        cli,
        "make_client",
        lambda intervals: HttpClient(
            httpx.MockTransport(respond), min_interval_s=intervals, sleep=lambda _: None
        ),
        raising=False,
    )
    result = invoke("update")
    assert result.exit_code == 0, result.output
    assert f"fetch failed: {COINBASE}" in result.stdout
    assert "api_key" not in result.output
    current = snapshot.read_current(repo / "data")
    assert current and f"published snapshot {current}" in result.stdout
    rows = Manifest(repo / "data/tt.duckdb").rows(series_id=COINBASE)
    assert len(rows) == 1
    assert rows[0].status == "error"
    assert rows[0].request_url_redacted.startswith("https://api.exchange.coinbase.com/")

    result = invoke("status")
    assert result.exit_code == 0
    assert f"fetch failing: {COINBASE}" in result.stdout


def test_verbose_update_reports_each_step(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    slept: list[float] = []
    monkeypatch.setattr(cli.time, "sleep", slept.append)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.exchange.coinbase.com":
            return httpx.Response(500)
        return recorded_response(request)

    def make_client(intervals: dict[str, float], sleep: Callable[[float], None]) -> HttpClient:
        # A stopped clock makes every throttled request wait its full interval.
        return HttpClient(
            httpx.MockTransport(respond), min_interval_s=intervals, clock=lambda: 0.0, sleep=sleep
        )

    monkeypatch.setattr(cli, "make_client", make_client)
    result = invoke("update", "--verbose")
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()

    config = load_config(repo)
    bar_series = [s for instrument in config.instruments.values() for s in instrument.series]
    series_ids = [*bar_series, *sorted(config.observations)]
    headers = [line for line in lines if line.startswith("[")]
    assert [line.split()[1] for line in headers] == series_ids
    assert headers[0].startswith(f"[1/{len(series_ids)}] ")
    assert headers[-1].startswith(f"[{len(series_ids)}/{len(series_ids)}] ")

    bitstamp = lines[lines.index(f"[1/{len(series_ids)}] {BITSTAMP} from bitstamp") :]
    assert bitstamp[1] == "  fetching 2013-01-01 to 2026-11-30"
    assert bitstamp[2].startswith("  saved file 1 (")
    assert any(line.startswith("  failed after 0 files: HTTP 500 for https://") for line in lines)
    assert sum(line.startswith("  done, ") for line in lines) == len(series_ids) - 1

    # Coinbase retries wait 2, 4 and 8 seconds; waits too short to notice are not printed.
    for seconds in (2, 4, 8):
        assert f"  waiting {seconds} seconds before the next request" in lines
    assert sum(line.startswith("  waiting") for line in lines) == sum(s >= 2 for s in slept)

    building = lines.index("building, checking and publishing the snapshot")
    assert building > lines.index(headers[-1])
    assert lines[building + 1].startswith("published snapshot ")
    assert "test-fred-key" not in result.output


def test_update_is_quiet_by_default(repo: Path, mock_http: list[httpx.Request]) -> None:
    result = invoke("update")
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("published snapshot ")


def test_failed_refresh_keeps_snapshot(
    repo: Path, mock_http: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = invoke("update")
    assert first.exit_code == 0, first.output
    current = snapshot.read_current(repo / "data")
    assert current is not None

    def fail_curation(*args, **kwargs) -> None:
        raise RuntimeError("forced curation error")

    monkeypatch.setattr(snapshot, "curate_bars", fail_curation)
    result = invoke("update")
    assert result.exit_code == 1
    assert "refresh failed: forced curation error" in result.stdout
    assert f"still using snapshot {current}" in result.stdout
    assert snapshot.read_current(repo / "data") == current

    result = invoke("status")
    assert result.exit_code == 0
    assert f"snapshot {current}" in result.stdout
    assert "published 2026-11-30T12:00:00+00:00" in result.stdout
    assert "age 0.00 hours" in result.stdout
    assert "stale: yes (last refresh failed)" in result.stdout
    assert "last failure: 2026-11-30T12:00:00+00:00 forced curation error" in result.stdout


def test_rebuild_is_deterministic_and_offline(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_request(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"unexpected HTTP request: {request.url}")

    monkeypatch.setattr(
        cli,
        "make_client",
        lambda _: HttpClient(httpx.MockTransport(unexpected_request)),
        raising=False,
    )
    store = RawStore(repo / "data")
    store.write(
        "bitstamp", BITSTAMP, NOW, (FIXTURES / "bitstamp_2024-03-01_14d.json").read_bytes(), "json"
    )
    first = invoke("rebuild")
    assert first.exit_code == 0, first.output
    current = snapshot.read_current(repo / "data")
    assert current and f"published snapshot {current}" in first.stdout
    snapshot_dir = repo / "data/curated/snapshots" / current
    contents = {path.name: path.read_bytes() for path in snapshot_dir.iterdir()}

    second = invoke("rebuild")
    assert second.exit_code == 0, second.output
    assert f"published snapshot {current}" in second.stdout
    assert snapshot.read_current(repo / "data") == current
    assert {path.name: path.read_bytes() for path in snapshot_dir.iterdir()} == contents


def test_check_with_insufficient_overlap(repo: Path, mock_http: list[httpx.Request]) -> None:
    assert invoke("update").exit_code == 0
    result = invoke("check")
    assert result.exit_code == 0, result.output
    assert (
        f"{BITSTAMP} vs {COINBASE}: insufficient_overlap, 14 aligned closes, "
        "n/a within 0.50%, 0 exceptions"
    ) in result.stdout
    assert f"{BITSTAMP} 1d: 2024-03-01..2024-03-14" in result.stdout
    assert f"{BITSTAMP} single_source: 2024-03-01..2024-03-14 (14 days)" in result.stdout
    assert "cross_check: 1" in result.stdout


def test_check_lists_failed_pair_exceptions(repo: Path) -> None:
    store = RawStore(repo / "data")
    start = datetime(2024, 1, 1, tzinfo=UTC)
    bitstamp = []
    coinbase = []
    for offset in range(300):
        timestamp = int((start + timedelta(days=offset)).timestamp())
        close = 110 if offset < 4 else 100
        bitstamp.append(
            {
                "timestamp": timestamp,
                "open": 100,
                "high": 110,
                "low": 100,
                "close": close,
                "volume": 1,
            }
        )
        coinbase.append([timestamp, 100, 110, 100, 100, 1])
    store.write(
        "bitstamp", BITSTAMP, NOW, json.dumps({"data": {"ohlc": bitstamp}}).encode(), "json"
    )
    store.write("coinbase", COINBASE, NOW, json.dumps(coinbase).encode(), "json")
    snapshot.refresh(repo, repo / "data", lambda: NOW, command="rebuild")

    result = invoke("check")
    assert result.exit_code == 1, result.output
    assert (
        f"{BITSTAMP} vs {COINBASE}: fail, 300 aligned closes, 98.67% within 0.50%, 4 exceptions"
    ) in result.stdout
    assert [
        line.strip().split()
        for line in result.stdout.splitlines()
        if line.strip().startswith("2024-01-0")
    ] == [[f"2024-01-0{day}", "110.0", "100.0", "10.00%"] for day in range(1, 5)]


def test_status_without_snapshot(repo: Path) -> None:
    result = invoke("status")
    assert result.exit_code == 1
    assert result.stdout.strip() == "no snapshot yet"
