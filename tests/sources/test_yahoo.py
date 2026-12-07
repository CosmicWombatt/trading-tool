import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from tt.config import load_config
from tt.sources.base import DAILY_BARS_SCHEMA, ParseError
from tt.sources.http import FetchError, HttpClient
from tt.sources.registry import get_adapter, get_parser, min_interval_s

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests/fixtures"
GLD = FIXTURES / "handchecked/yahoo_GLD_2024-03-18_3w.json"
STW = FIXTURES / "sources/yahoo_STW_2025-10-20_null.json"
IAU = FIXTURES / "sources/yahoo_IAU_2021-05-17_split.json"
UNKNOWN = FIXTURES / "sources/yahoo_unknown.json"
FETCHED_AT = datetime(2024, 4, 10, tzinfo=UTC)
START = date(2024, 3, 18)
END = date(2024, 4, 5)


@pytest.fixture
def mock_yahoo() -> Iterator[Callable[..., tuple[HttpClient, list[httpx.Request]]]]:
    clients: list[HttpClient] = []

    def create(*bodies: bytes) -> tuple[HttpClient, list[httpx.Request]]:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = bodies[len(requests)]
            requests.append(request)
            return httpx.Response(200, content=body)

        client = HttpClient(transport=httpx.MockTransport(handler))
        clients.append(client)
        return client, requests

    yield create
    for client in clients:
        client.close()


def test_parse_gld() -> None:
    bars = get_parser("yahoo")(GLD.read_bytes())
    assert bars.schema == DAILY_BARS_SCHEMA
    assert bars.height == 14
    assert bars.row(0) == (
        datetime(2024, 3, 18, 13, 30, tzinfo=UTC),
        199.66000366210938,
        200.14999389648438,
        199.50999450683594,
        200.02999877929688,
        7206800.0,
    )
    assert date(2024, 3, 29) not in bars["bar_start"].dt.date().to_list()


def test_parse_stw_drops_holiday_placeholders() -> None:
    bars = get_parser("yahoo")(STW.read_bytes())
    assert bars.height == 5
    assert datetime(2025, 10, 23, 23, tzinfo=UTC) not in bars["bar_start"].to_list()


def _chart(timestamps: list[int], **fields: list[float | None]) -> bytes:
    quote: dict[str, list[float | None]] = {
        name: [1.0] * len(timestamps) for name in ("open", "high", "low", "close", "volume")
    }
    quote.update(fields)
    result = {"timestamp": timestamps, "indicators": {"quote": [quote]}}
    return json.dumps({"chart": {"result": [result], "error": None}}).encode()


def test_parse_null_volume() -> None:
    bars = get_parser("yahoo")(_chart([1710768600], volume=[None]))
    assert bars["volume"].to_list() == [0.0]


@pytest.mark.parametrize(
    "content",
    [
        b"not JSON",
        b'{"chart": {"result": null, "error": null}}',
        _chart([1710768600], close=[]),
        _chart([1710768600, 1710768600]),
        _chart([1710768600, 1710768600], open=[None, 1.0]),
    ],
)
def test_parse_invalid_chart(content: bytes) -> None:
    with pytest.raises(ParseError):
        get_parser("yahoo")(content)


@pytest.mark.parametrize(
    ("symbol", "encoded"),
    [
        ("GLD", b"GLD"),
        ("IAU", b"IAU"),
        ("SLV", b"SLV"),
        ("GC=F", b"GC%3DF"),
        ("SI=F", b"SI%3DF"),
        ("^AXJO", b"%5EAXJO"),
        ("STW.AX", b"STW.AX"),
    ],
)
def test_fetch_request(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]],
    caplog: pytest.LogCaptureFixture,
    symbol: str,
    encoded: bytes,
) -> None:
    caplog.set_level(logging.DEBUG)
    series = load_config(ROOT).instruments["BTC"].series["BTC.spot.bitstamp"]
    series = replace(series, source="yahoo", symbol=symbol)
    body = GLD.read_bytes()
    client, requests = mock_yahoo(body)
    payloads = get_adapter("yahoo", client, lambda: FETCHED_AT).fetch(series, START, END)

    assert min_interval_s("yahoo") == {"query1.finance.yahoo.com": 2.0}
    (request,) = requests
    assert request.method == "GET"
    assert request.url.scheme == "https"
    assert request.url.host == "query1.finance.yahoo.com"
    assert request.url.raw_path.partition(b"?")[0] == b"/v8/finance/chart/" + encoded
    assert dict(request.url.params) == {
        "period1": "1710720000",
        "period2": "1712361600",
        "interval": "1d",
        "events": "div,split",
    }
    assert request.headers["User-Agent"] == "Mozilla/5.0"
    (payload,) = payloads
    assert payload.content == body
    assert payload.request_url_redacted == str(request.url)
    assert payload.ext == "json"
    assert payload.fetched_at == FETCHED_AT
    assert "Mozilla/5.0" not in payload.request_url_redacted
    assert "Mozilla/5.0" not in caplog.text


@pytest.mark.parametrize("content", [UNKNOWN.read_bytes(), b"not JSON"])
def test_invalid_body_is_a_fetch_error(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]], content: bytes
) -> None:
    with pytest.raises(ParseError):
        get_parser("yahoo")(content)

    series = load_config(ROOT).instruments["BTC"].series["BTC.spot.bitstamp"]
    series = replace(series, source="yahoo", symbol="UNKNOWN")
    client, requests = mock_yahoo(content)
    with pytest.raises(FetchError):
        get_adapter("yahoo", client, lambda: FETCHED_AT).fetch(series, START, END)
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("start", "periods"), [(date(2021, 5, 17), ["1621209600", "0"]), (date(1970, 1, 1), ["0"])]
)
def test_fetch_split_history(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]],
    start: date,
    periods: list[str],
) -> None:
    series = load_config(ROOT).instruments["BTC"].series["BTC.spot.bitstamp"]
    series = replace(series, source="yahoo", symbol="IAU")
    window = IAU.read_bytes()
    # The full history also reports the split. Distinct bytes verify the return order.
    bodies = [window, window + b"\n"][: len(periods)]
    client, requests = mock_yahoo(*bodies)
    payloads = get_adapter("yahoo", client, lambda: FETCHED_AT).fetch(
        series, start, date(2021, 5, 28)
    )

    assert [request.url.params["period1"] for request in requests] == periods
    assert all(request.url.params["period2"] == "1622246400" for request in requests)
    assert [payload.content for payload in payloads] == bodies


def test_invalid_split_history_fails_the_fetch(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]],
) -> None:
    series = load_config(ROOT).instruments["BTC"].series["BTC.spot.bitstamp"]
    series = replace(series, source="yahoo", symbol="IAU")
    client, requests = mock_yahoo(IAU.read_bytes(), UNKNOWN.read_bytes())
    with pytest.raises(FetchError):
        get_adapter("yahoo", client, lambda: FETCHED_AT).fetch(
            series, date(2021, 5, 17), date(2021, 5, 28)
        )
    assert len(requests) == 2


def test_http_get_sends_headers_on_retry(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(429 if len(requests) == 1 else 200)

    client = HttpClient(transport=httpx.MockTransport(handler), sleep=lambda _: None)
    try:
        client.get("https://example.test", headers={"User-Agent": "Mozilla/5.0"})
    finally:
        client.close()

    assert [request.headers["User-Agent"] for request in requests] == ["Mozilla/5.0"] * 2
    assert "Mozilla/5.0" not in caplog.text
