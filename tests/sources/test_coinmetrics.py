import json
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import polars as pl
import pytest

from tt.config import load_config
from tt.sources.base import OBSERVATIONS_RAW_SCHEMA, ParseError
from tt.sources.http import HttpClient
from tt.sources.registry import get_adapter, get_parser, min_interval_s

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests/fixtures/sources"
API_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
SERIES_ID = "BTC.onchain.coinmetrics"
START = date(2024, 3, 25)
END = date(2024, 3, 31)
FETCHED_AT = datetime(2024, 4, 1, 6, tzinfo=UTC)
ROW = {"asset": "btc", "time": "2024-03-29T00:00:00.000000000Z", "PriceUSD": "69917.04"}


def test_parse_seven_days() -> None:
    frame = get_parser("coinmetrics")(
        (FIXTURES / "coinmetrics_btc_2024-03-25_7d.json").read_bytes()
    )
    fields = {
        "PriceUSD",
        "CapMrktCurUSD",
        "CapMVRVCur",
        "AdrActCnt",
        "SplyCur",
        "CapRealUSD_derived",
        "PriceRealUSD_derived",
    }
    assert frame.schema == OBSERVATIONS_RAW_SCHEMA
    assert frame.height == 49
    assert frame["realtime_start"].null_count() == 49
    for day in range(25, 32):
        assert set(frame.filter(pl.col("period_date") == date(2024, 3, day))["field"]) == fields

    march_29 = frame.filter(pl.col("period_date") == date(2024, 3, 29))
    values = dict(march_29.select("field", "value").iter_rows())
    assert values["AdrActCnt"] == 847610.0
    assert values["CapMVRVCur"] == 2.50681430136
    assert values["CapMrktCurUSD"] == 1375119172323.9655
    assert values["SplyCur"] == 19667867.99301605
    cap = 1375119172323.96549292236876507 / 2.50681430136
    assert values["CapRealUSD_derived"] == pytest.approx(cap, rel=1e-12)
    assert values["PriceRealUSD_derived"] == pytest.approx(cap / 19667867.99301605, rel=1e-12)


@pytest.mark.parametrize(
    ("metrics", "derived"),
    [
        ({"CapMrktCurUSD": "100", "SplyCur": "5"}, {}),
        ({"CapMrktCurUSD": "100", "CapMVRVCur": "0", "SplyCur": "5"}, {}),
        ({"CapMrktCurUSD": "100", "CapMVRVCur": "2"}, {"CapRealUSD_derived": 50.0}),
        (
            {"CapMrktCurUSD": "100", "CapMVRVCur": "2", "SplyCur": "0"},
            {"CapRealUSD_derived": 50.0},
        ),
    ],
)
def test_derived_metrics_require_inputs_and_nonzero_divisor(
    metrics: dict[str, str], derived: dict[str, float]
) -> None:
    frame = get_parser("coinmetrics")(json.dumps({"data": [ROW | metrics]}).encode())
    assert dict(frame.select("field", "value").iter_rows()) == {
        "PriceUSD": 69917.04,
        **{name: float(value) for name, value in metrics.items()},
        **derived,
    }


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"data": {}},
        {"data": [ROW | {"time": "2024-03-29T01:00:00.000000000Z"}]},
        {"data": [ROW | {"time": "2024-03-29T00:00:00.000000001Z"}]},
        {"data": [ROW | {"time": "2024-03-29T00:00:00+01:00"}]},
        {"data": [ROW | {"PriceUSD": "missing"}]},
        {"data": [ROW, ROW]},
    ],
)
def test_invalid_page_raises_parse_error(body: object) -> None:
    parse = get_parser("coinmetrics")
    with pytest.raises(ParseError):
        parse(json.dumps(body).encode())


@pytest.mark.parametrize(("start", "start_time"), [(START, "2024-03-18"), (None, None)])
def test_request(start: date | None, start_time: str | None) -> None:
    series = load_config(ROOT).observations[SERIES_ID]
    expected = {
        "assets": "btc",
        "metrics": "PriceUSD,CapMrktCurUSD,CapMVRVCur,AdrActCnt,SplyCur",
        "frequency": "1d",
        "page_size": "10000",
        "end_time": "2024-03-31",
    }
    if start_time is not None:
        expected["start_time"] = start_time

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url.copy_with(query=None)) == API_URL
        assert dict(request.url.params) == expected
        return httpx.Response(200, json={"data": []})

    assert min_interval_s("coinmetrics") == {"community-api.coinmetrics.io": 1.0}
    with closing(HttpClient(httpx.MockTransport(respond))) as client:
        adapter = get_adapter("coinmetrics", client, lambda: FETCHED_AT)
        payloads = list(adapter.fetch(series, start, END))
    assert len(payloads) == 1


def test_follows_next_page_url_verbatim() -> None:
    series = load_config(ROOT).observations[SERIES_ID]
    first = (FIXTURES / "coinmetrics_btc_paged.json").read_bytes()
    last = b'{"data":[]}'
    pages = iter([first, last])
    requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(200, content=next(pages))

    stamps = iter([FETCHED_AT, FETCHED_AT.replace(hour=7)])
    with closing(HttpClient(httpx.MockTransport(respond))) as client:
        adapter = get_adapter("coinmetrics", client, lambda: next(stamps))
        payloads = list(adapter.fetch(series, START, END))
    assert len(requests) == len(payloads) == 2
    assert requests[1] == json.loads(first)["next_page_url"]
    assert [payload.content for payload in payloads] == [first, last]
    assert [payload.ext for payload in payloads] == ["json", "json"]
    assert [payload.fetched_at for payload in payloads] == [FETCHED_AT, FETCHED_AT.replace(hour=7)]


def test_null_metric_is_missing_for_that_day() -> None:
    # Coin Metrics reports null for metrics that did not exist yet (e.g. prices in 2009).
    body = {"data": [ROW | {"PriceUSD": None, "SplyCur": "0", "CapMVRVCur": None}]}
    frame = get_parser("coinmetrics")(json.dumps(body).encode())
    assert dict(frame.select("field", "value").iter_rows()) == {"SplyCur": 0.0}


def test_unparseable_page_is_a_fetch_error_and_not_returned() -> None:
    from tt.sources.http import FetchError

    series = load_config(ROOT).observations[SERIES_ID]

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [ROW | {"PriceUSD": "missing"}]})

    with closing(HttpClient(httpx.MockTransport(respond))) as client:
        adapter = get_adapter("coinmetrics", client, lambda: FETCHED_AT)
        with pytest.raises(FetchError, match="Invalid Coin Metrics page"):
            list(adapter.fetch(series, START, END))
