from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from tt.config import load_config
from tt.sources.base import DAILY_BARS_SCHEMA, ParseError
from tt.sources.coinbase import CoinbaseAdapter
from tt.sources.http import HttpClient

FIXTURE = Path(__file__).parents[1] / "fixtures/sources/coinbase_2024-03-01_14d.json"
FETCHED_AT = datetime(2026, 11, 30, 1, 0, tzinfo=UTC)


def test_parse_recorded_candles() -> None:
    bars = CoinbaseAdapter(Mock(spec=HttpClient), lambda: FETCHED_AT).parse(FIXTURE.read_bytes())
    assert bars.schema == DAILY_BARS_SCHEMA
    assert bars.height == 14
    assert bars["bar_start"].is_sorted()
    assert bars.row(0)[:5] == (
        datetime(2024, 3, 1, tzinfo=UTC),
        61179.03,
        63267.18,
        60788.33,
        62436.72,
    )
    march_9 = bars.filter(bars["bar_start"] == datetime(2024, 3, 9, tzinfo=UTC))
    assert march_9["open"].item() == 68289.16
    assert march_9["close"].item() == 68480.0
    assert bars["bar_start"][-1] == datetime(2024, 3, 14, tzinfo=UTC)
    assert bars["close"][-1] == 71364.58
    assert bars["volume"][-1] == 34226.602618


def test_fetch_pages() -> None:
    series = load_config(Path(__file__).parents[2]).instruments["BTC"].series["BTC.spot.coinbase"]
    requests: list[httpx.Request] = []
    bodies = [b"[ ]\n", b"[]"]

    def handler(request: httpx.Request) -> httpx.Response:
        body = bodies[len(requests)]
        requests.append(request)
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    sleeps: list[float] = []
    client = HttpClient(
        transport=httpx.MockTransport(handler), clock=lambda: 100.0, sleep=sleeps.append
    )
    try:
        payloads = CoinbaseAdapter(client, lambda: FETCHED_AT).fetch(
            series, date(2024, 1, 1), date(2024, 12, 31)
        )
    finally:
        client.close()

    assert [dict(request.url.params) for request in requests] == [
        {"granularity": "86400", "start": "2024-01-01T00:00:00Z", "end": "2024-10-26T00:00:00Z"},
        {"granularity": "86400", "start": "2024-10-27T00:00:00Z", "end": "2024-12-31T00:00:00Z"},
    ]
    for request in requests:
        assert request.method == "GET"
        assert request.url.scheme == "https"
        assert request.url.host == "api.exchange.coinbase.com"
        assert request.url.path == "/products/BTC-USD/candles"
    assert [payload.content for payload in payloads] == bodies
    assert [payload.request_url_redacted for payload in payloads] == [
        str(request.url) for request in requests
    ]
    assert [payload.fetched_at for payload in payloads] == [FETCHED_AT, FETCHED_AT]
    assert [payload.ext for payload in payloads] == ["json", "json"]


@pytest.mark.parametrize(
    "content",
    [
        b'{"message": "NotFound"}',
        b"[[1709251200, 1, 2, 1, 2]]",
        b'[[1709251200, 1, 2, 1, "abc", 3]]',
        b"[[1709251200.1, 1, 2, 1, 2, 3]]",
        b"[[1709251200, 1, 2, 1, 2, 3], [1709251200, 1, 2, 1, 2, 3]]",
    ],
)
def test_parse_invalid_candles(content: bytes) -> None:
    with pytest.raises(ParseError):
        CoinbaseAdapter(Mock(spec=HttpClient), lambda: FETCHED_AT).parse(content)
