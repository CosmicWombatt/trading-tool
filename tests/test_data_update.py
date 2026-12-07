import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copytree

import httpx
import pytest
from test_cli_data import (
    CFTC_HOST,
    COINMETRICS_HOST,
    DUKASCOPY_HOST,
    FRED_HOST,
    YAHOO_HOST,
    recorded_response,
)
from worldbank_fixture import HOSTS, MONTHS, PAGE, WORKBOOK, pink_sheet, worldbank_response

from tt.config import load_config
from tt.sources.http import HttpClient
from tt.store.manifest import Manifest
from tt.store.raw import RawStore

RECORDED_HOSTS = {FRED_HOST, CFTC_HOST, COINMETRICS_HOST, YAHOO_HOST, DUKASCOPY_HOST, *HOSTS}
BTC_SERIES = ("BTC.spot.bitstamp", "BTC.spot.coinbase")
STORED_BAR = 1795910400  # 2026-11-29 00:00 UTC
HANDCHECKED = Path(__file__).parent / "fixtures/handchecked"


def test_fetch_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tt.data_update import fetch_all

    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    repo = tmp_path / "repo"
    copytree(Path(__file__).parents[1] / "config", repo / "config")
    data_root = repo / "data"
    config = load_config(repo)
    clock = datetime(2026, 11, 30, 12, tzinfo=UTC)
    bitstamp: list[httpx.QueryParams] = []
    coinbase: list[httpx.QueryParams] = []
    coinmetrics: list[httpx.QueryParams] = []
    clients = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == COINMETRICS_HOST:
            coinmetrics.append(request.url.params)
        if request.url.host in RECORDED_HOSTS:
            return recorded_response(request)
        if request.url.host == "www.bitstamp.net":
            params = request.url.params
            bitstamp.append(params)
            page_start = int(params["start"])
            page_end = page_start + int(params["limit"]) * 86400
            ohlc = []
            if page_start <= STORED_BAR < page_end:  # one stored bar on 2026-11-29
                ohlc = [
                    {
                        "timestamp": str(STORED_BAR),
                        "open": "1",
                        "high": "1",
                        "low": "1",
                        "close": "1",
                        "volume": "1",
                    }
                ]
            return httpx.Response(200, json={"data": {"pair": "BTC/USD", "ohlc": ohlc}})
        assert request.url.host == "api.exchange.coinbase.com"
        coinbase.append(request.url.params)
        return httpx.Response(200, json=[])

    def factory(intervals: dict[str, float]) -> HttpClient:
        clients.append(intervals)
        return HttpClient(
            httpx.MockTransport(respond), min_interval_s=intervals, sleep=lambda _: None
        )

    outcomes = fetch_all(repo, data_root, config, factory, lambda: clock)
    bar_series = [s for instrument in config.instruments.values() for s in instrument.series]
    assert [outcome.series_id for outcome in outcomes] == [
        *bar_series,
        *sorted(config.observations),
    ]
    payloads = {outcome.series_id: outcome.n_payloads for outcome in outcomes}
    assert [payloads[series_id] for series_id in (*BTC_SERIES, *config.observations)] == [
        len(bitstamp),
        len(coinbase),
        *([1] * len(config.observations)),
    ]
    assert all(outcome.ok and outcome.error is None for outcome in outcomes)
    assert len(clients) == 8  # one client per source
    assert [set(intervals) for intervals in clients[:2]] == [
        {"www.bitstamp.net"},
        {"api.exchange.coinbase.com"},
    ]
    assert bitstamp[0]["start"] == "1356998400"
    assert coinbase[0]["start"] == "2013-01-01T00:00:00Z"
    assert len(coinmetrics) == 1
    assert "start_time" not in coinmetrics[0]
    last = bitstamp[-1]
    last_day = datetime.fromtimestamp(int(last["start"]), UTC) + timedelta(
        days=int(last["limit"]) - 1
    )
    assert last_day.date() == clock.date()

    bitstamp.clear()
    coinbase.clear()
    coinmetrics.clear()
    clock += timedelta(days=1)
    outcomes = fetch_all(repo, data_root, config, factory, lambda: clock)
    assert all(outcome.ok for outcome in outcomes)
    # Resumes three days before the newest stored bar (2026-11-29), not the fetch time.
    assert len(bitstamp) == 1
    assert bitstamp[0]["start"] == "1795651200"
    assert bitstamp[0]["limit"] == "6"
    assert len(coinmetrics) == 1
    assert coinmetrics[0]["start_time"] == "2024-03-24"


def test_resumes_from_stored_data_not_fetch_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tt.data_update import fetch_all

    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    repo = tmp_path / "repo"
    copytree(Path(__file__).parents[1] / "config", repo / "config")
    data_root = repo / "data"
    config = load_config(repo)
    clock = datetime(2026, 11, 30, 12, tzinfo=UTC)
    # A successful fetch today whose stored data ends on 2015-06-01.
    bar = {
        "timestamp": "1433116800",
        "open": "1",
        "high": "1",
        "low": "1",
        "close": "1",
        "volume": "1",
    }
    content = json.dumps({"data": {"pair": "BTC/USD", "ohlc": [bar]}}).encode()
    raw_file = RawStore(data_root).write("bitstamp", "BTC.spot.bitstamp", clock, content, "json")
    Manifest(data_root / "tt.duckdb").record_ok(
        raw_file, "bitstamp", "BTC.spot.bitstamp", "https://www.bitstamp.net/api/v2/ohlc/btcusd/"
    )
    bitstamp: list[httpx.QueryParams] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host in RECORDED_HOSTS:
            return recorded_response(request)
        if request.url.host == "api.exchange.coinbase.com":
            return httpx.Response(200, json=[])
        bitstamp.append(request.url.params)
        return httpx.Response(200, json={"data": {"pair": "BTC/USD", "ohlc": []}})

    def factory(intervals: dict[str, float]) -> HttpClient:
        return HttpClient(
            httpx.MockTransport(respond), min_interval_s=intervals, sleep=lambda _: None
        )

    outcomes = fetch_all(repo, data_root, config, factory, lambda: clock + timedelta(hours=1))
    assert all(outcome.ok for outcome in outcomes)
    # 2015-05-29 (stored 2015-06-01 minus three days), not 2026-11-27: no hole.
    assert bitstamp[0]["start"] == "1432857600"


def test_fetch_error_redacts_url_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tt.data_update import fetch_all
    from tt.sources.http import FetchError

    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    repo = tmp_path / "repo"
    copytree(Path(__file__).parents[1] / "config", repo / "config")
    data_root = repo / "data"
    clock = datetime(2026, 11, 30, 12, tzinfo=UTC)
    original_get = HttpClient.get
    credential = "mock-credential-value"

    def get(self: HttpClient, url: str, *args, **kwargs):
        if "bitstamp" in url:
            raise FetchError(f"HTTP 500 for {url}?api_key={credential}")
        return original_get(self, url, *args, **kwargs)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host in RECORDED_HOSTS:
            return recorded_response(request)
        return httpx.Response(200, json=[])

    def factory(intervals: dict[str, float]) -> HttpClient:
        return HttpClient(
            httpx.MockTransport(respond),
            min_interval_s=intervals,
            sleep=lambda _: None,
        )

    monkeypatch.setattr(HttpClient, "get", get)
    config = load_config(repo)
    failed, succeeded, *others = fetch_all(repo, data_root, config, factory, lambda: clock)
    assert (failed.series_id, succeeded.series_id) == BTC_SERIES
    assert set(config.observations) <= {outcome.series_id for outcome in others}
    assert all(outcome.ok for outcome in others)
    assert not failed.ok and failed.n_payloads == 0
    assert failed.error and "api_key=***" in failed.error and credential not in failed.error
    assert succeeded.ok
    (row,) = Manifest(data_root / "tt.duckdb").rows(series_id=failed.series_id)
    assert row.status == "error"
    assert row.fetched_at == clock
    assert row.request_url_redacted.endswith("?api_key=***")
    assert row.error == failed.error


def test_resumes_observations_from_stored_vintage_or_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tt.data_update import fetch_all

    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    repo = tmp_path / "repo"
    copytree(Path(__file__).parents[1] / "config", repo / "config")
    data_root = repo / "data"
    now = datetime(2026, 11, 30, 12, tzinfo=UTC)
    store = RawStore(data_root)
    # The most recent raw file for CPI has older vintages.
    cpi_id = "US.macro.CPIAUCSL"
    for source, series_id, fetched_at, name in (
        ("fred", cpi_id, now - timedelta(days=2), "fred_CPIAUCSL_2025.json"),
        ("fred", cpi_id, now - timedelta(days=1), "fred_CPIAUCSL_1971-1973.json"),
        ("cftc", "XAU.positioning.cftc", now, "cftc_gold_2021-06.json"),
    ):
        store.write(source, series_id, fetched_at, (HANDCHECKED / name).read_bytes(), "json")
    cpi_requests: list[httpx.Request] = []
    gold_requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if request.url.host == FRED_HOST and params["series_id"] == "CPIAUCSL":
            cpi_requests.append(request)
        if request.url.host == CFTC_HOST and params["cftc_contract_market_code"] == "088691":
            gold_requests.append(request)
        return recorded_response(request)

    def factory(intervals: dict[str, float]) -> HttpClient:
        return HttpClient(
            httpx.MockTransport(respond), min_interval_s=intervals, sleep=lambda _: None
        )

    outcomes = fetch_all(repo, data_root, load_config(repo), factory, lambda: now)
    assert all(outcome.ok for outcome in outcomes)
    (cpi,) = cpi_requests
    assert cpi.url.path.endswith("/observations")
    assert cpi.url.params["realtime_start"] == "2026-02-13"
    (gold,) = gold_requests
    assert gold.url.params["$where"] == "report_date_as_yyyy_mm_dd >= '2021-06-01T00:00:00.000'"


def test_invalid_worldbank_workbook_is_recorded_without_raw_file(tmp_path: Path) -> None:
    from tt.data_update import fetch_all

    repo = Path(__file__).parents[1]
    config = load_config(repo)
    series_id = "XAU.monthly_context.worldbank"
    config = replace(
        config, instruments={}, observations={series_id: config.observations[series_id]}
    )
    data_root = tmp_path / "data"
    clock = datetime.fromisoformat("2024-04-10T12:00Z")

    def respond(request: httpx.Request) -> httpx.Response:
        return worldbank_response(request, b"PK\x03\x04garbage")

    (outcome,) = fetch_all(
        repo, data_root, config, lambda _: HttpClient(httpx.MockTransport(respond)), lambda: clock
    )
    assert not outcome.ok
    assert outcome.n_payloads == 0
    assert outcome.error == f"Invalid World Bank workbook for {WORKBOOK}"
    assert not list((data_root / "raw" / "worldbank").rglob("*"))
    (row,) = Manifest(data_root / "tt.duckdb").rows(series_id=series_id)
    assert row.status == "error"
    assert row.request_url_redacted == WORKBOOK
    assert row.error == outcome.error


def test_worldbank_resumes_from_latest_period_for_each_metal(tmp_path: Path) -> None:
    from tt.data_update import fetch_all

    repo = Path(__file__).parents[1]
    config = load_config(repo)
    gold = "XAU.monthly_context.worldbank"
    silver = "XAG.monthly_context.worldbank"
    config = replace(
        config,
        instruments={},
        observations={key: config.observations[key] for key in (gold, silver)},
    )
    data_root = tmp_path / "data"
    first_fetch = datetime.fromisoformat("2024-04-08T12:00Z")
    stored = pink_sheet((*MONTHS[:2], ("2024M03", "2158.37", None)))
    store = RawStore(data_root)
    for series_id in config.observations:
        store.write("worldbank", series_id, first_fetch, stored, "xlsx")
    requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return worldbank_response(request)

    now = datetime.fromisoformat("2024-04-30T12:00Z")
    outcomes = fetch_all(
        repo, data_root, config, lambda _: HttpClient(httpx.MockTransport(respond)), lambda: now
    )

    assert [(item.series_id, item.ok, item.n_payloads) for item in outcomes] == [
        (silver, True, 1),
        (gold, True, 0),
    ]
    assert requests == [PAGE, WORKBOOK]


@pytest.mark.parametrize("bad_body", [False, True], ids=["http-error", "invalid-body"])
def test_dukascopy_keeps_payloads_before_later_failure(tmp_path: Path, bad_body: bool) -> None:
    from tt.data_update import fetch_all

    repo = Path(__file__).parents[1]
    config = load_config(repo)
    instrument = config.instruments["BTC"]
    series = replace(
        instrument.series["BTC.spot.bitstamp"],
        id="XAU.spot.dukascopy",
        instrument="XAU",
        source="dukascopy",
        symbol="XAUUSD",
        weekend="fold",
    )
    instrument = replace(
        instrument,
        id="XAU",
        history_start=date(2025, 12, 20),
        series={series.id: series},
        cross_check=(),
        fill_series=series.id,
    )
    config = replace(config, instruments={"XAU": instrument}, observations={})
    data_root = tmp_path / "data"
    now = datetime(2026, 3, 1, 12, tzinfo=UTC)
    body = (HANDCHECKED.parent / "sources/dukascopy_XAUUSD_2025_day.bi5").read_bytes()
    requests: list[httpx.Request] = []
    store = RawStore(data_root)
    manifest = Manifest(data_root / "tt.duckdb")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "datafeed.dukascopy.com"
        requests.append(request)
        match len(requests):
            case 1:
                return httpx.Response(200, content=body)
            case 2:
                if bad_body:
                    assert len(store.list_files(series.source, series.id)) == 1
                    return httpx.Response(200, content=b"not lzma at all")
                return httpx.Response(200, content=b"")
            case 3:
                # The third request can already see the first two downloads on disk.
                assert len(store.list_files(series.source, series.id)) == 2
                assert [row.status for row in manifest.rows(series_id=series.id)] == ["ok", "ok"]
                return httpx.Response(400)
        pytest.fail(f"Unexpected request to {request.url}")

    def factory(intervals: dict[str, float]) -> HttpClient:
        return HttpClient(
            httpx.MockTransport(respond), min_interval_s=intervals, sleep=lambda _: None
        )

    (outcome,) = fetch_all(tmp_path, data_root, config, factory, lambda: now)
    assert not outcome.ok
    kept = 1 if bad_body else 2
    assert outcome.n_payloads == kept
    assert len(requests) == kept + 1
    failed_url = str(requests[kept].url)
    expected_error = (
        "Invalid Dukascopy file: Invalid Dukascopy LZMA payload" if bad_body else "HTTP 400"
    )
    assert outcome.error == f"{expected_error} for {failed_url}"
    files = store.list_files(series.source, series.id)
    assert len(files) == kept
    assert files[0].path.name.endswith(".XAUUSD.2025.day.bi5")
    assert files[0].path.read_bytes() == body
    if not bad_body:
        assert files[1].path.name.endswith(".XAUUSD.2026-01.hour.bi5")
        assert files[1].path.read_bytes() == b""
    rows = manifest.rows(series_id=series.id)
    assert sum(row.status == "ok" for row in rows) == kept
    (failure,) = [row for row in rows if row.status == "error"]
    assert failure.request_url_redacted == failed_url
    assert failure.error == outcome.error
