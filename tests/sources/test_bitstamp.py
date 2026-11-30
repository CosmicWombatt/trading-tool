import json
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from tt.config import load_config
from tt.sources.base import DAILY_BARS_SCHEMA, ParseError
from tt.sources.bitstamp import BitstampAdapter
from tt.sources.http import HttpClient

FIXTURE = Path(__file__).parents[1] / "fixtures/sources/bitstamp_2024-03-01_14d.json"
FETCHED_AT = datetime(2026, 11, 30, 1, 0, tzinfo=UTC)


def test_parse_recorded_candles() -> None:
    bars = BitstampAdapter(Mock(spec=HttpClient), lambda: FETCHED_AT).parse(FIXTURE.read_bytes())
    assert bars.schema == DAILY_BARS_SCHEMA
    assert bars.height == 14
    assert bars.row(0) == (
        datetime(2024, 3, 1, tzinfo=UTC),
        61161.0,
        63265.0,
        60801.0,
        62444.0,
        2116.10682875,
    )
    march_9 = bars.filter(bars["bar_start"] == datetime(2024, 3, 9, tzinfo=UTC))
    assert march_9["close"].item() == 68463.0
    assert bars["bar_start"][-1] == datetime(2024, 3, 14, tzinfo=UTC)
    assert bars["close"][-1] == 71371.0


def test_fetch_pages() -> None:
    series = load_config(Path(__file__).parents[2]).instruments["BTC"].series["BTC.spot.bitstamp"]
    requests: list[httpx.Request] = []
    bodies = [b'{ "data": {"ohlc": []}}\n', b'{"data": {"ohlc": []}}']
    events: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = bodies[len(requests)]
        requests.append(request)
        events.append("response")
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    def now() -> datetime:
        events.append("now")
        return FETCHED_AT

    sleeps: list[float] = []
    client = HttpClient(
        transport=httpx.MockTransport(handler), clock=lambda: 100.0, sleep=sleeps.append
    )
    try:
        payloads = BitstampAdapter(client, now).fetch(series, date(2013, 1, 1), date(2015, 12, 31))
    finally:
        client.close()

    assert [dict(request.url.params) for request in requests] == [
        {"step": "86400", "start": "1356998400", "limit": "1000"},
        {"step": "86400", "start": "1443398400", "limit": "95"},
    ]
    for request in requests:
        assert request.method == "GET"
        assert request.url.scheme == "https"
        assert request.url.host == "www.bitstamp.net"
        assert request.url.path == "/api/v2/ohlc/btcusd/"
    assert [payload.content for payload in payloads] == bodies
    assert [payload.request_url_redacted for payload in payloads] == [
        str(request.url) for request in requests
    ]
    assert [payload.fetched_at for payload in payloads] == [FETCHED_AT, FETCHED_AT]
    assert [payload.ext for payload in payloads] == ["json", "json"]
    assert events == ["response", "now", "response", "now"]


_ROW = {
    "timestamp": "1709251200",
    "open": "61161.00",
    "high": "63265.00",
    "low": "60801.00",
    "close": "62444.00",
    "volume": "2116.10682875",
}


@pytest.mark.parametrize(
    "content",
    [
        b'{"errors": [{"field": "start", "message": "bad"}], "code": "API0001"}',
        json.dumps({"errors": [], "data": {"ohlc": []}}).encode(),
        json.dumps({"code": "API0001", "data": {"ohlc": []}}).encode(),
        json.dumps({"data": {"ohlc": [_ROW | {"close": "abc"}]}}).encode(),
        json.dumps({"data": {"ohlc": [_ROW | {"timestamp": "1709251201"}]}}).encode(),
        json.dumps({"data": {"ohlc": [_ROW, _ROW]}}).encode(),
        json.dumps({"data": {"ohlc": [{k: v for k, v in _ROW.items() if k != "close"}]}}).encode(),
    ],
)
def test_parse_invalid_candles(content: bytes) -> None:
    with pytest.raises(ParseError):
        BitstampAdapter(Mock(spec=HttpClient), lambda: FETCHED_AT).parse(content)
