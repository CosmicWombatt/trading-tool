from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest
from polars.testing import assert_frame_equal

from tt.config import load_config
from tt.sources.bitstamp import BitstampAdapter
from tt.sources.coinbase import CoinbaseAdapter
from tt.sources.http import FetchError, HttpClient
from tt.sources.registry import get_adapter, get_parser, min_interval_s

FETCHED_AT = datetime(2026, 11, 30, 1, 0, tzinfo=UTC)


@pytest.fixture
def client() -> Iterator[HttpClient]:
    sleeps: list[float] = []
    client = HttpClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, text="<html>Blocked</html>", headers={"content-type": "text/html"}
            )
        ),
        clock=lambda: 100.0,
        sleep=sleeps.append,
    )
    yield client
    client.close()


def test_get_adapter(client: HttpClient) -> None:
    bitstamp = get_adapter("bitstamp", client, lambda: FETCHED_AT)
    coinbase = get_adapter("coinbase", client, lambda: FETCHED_AT)
    assert type(bitstamp) is BitstampAdapter
    assert bitstamp.name == "bitstamp"
    assert type(coinbase) is CoinbaseAdapter
    assert coinbase.name == "coinbase"


def test_get_parser(client: HttpClient) -> None:
    fixture = Path(__file__).parents[1] / "fixtures/sources/bitstamp_2024-03-01_14d.json"
    content = fixture.read_bytes()
    adapter = BitstampAdapter(client, lambda: FETCHED_AT)
    parser = get_parser("bitstamp")
    assert parser is BitstampAdapter.parse
    assert_frame_equal(parser(content), adapter.parse(content))


def test_get_unknown_adapter(client: HttpClient) -> None:
    with pytest.raises(KeyError, match="nosuch"):
        get_adapter("nosuch", client, lambda: FETCHED_AT)


def test_min_interval_s() -> None:
    assert min_interval_s("bitstamp") == {"www.bitstamp.net": 1.0}
    assert min_interval_s("coinbase") == {"api.exchange.coinbase.com": 0.5}


@pytest.mark.parametrize("source", ["bitstamp", "coinbase"])
def test_fetch_rejects_html(client: HttpClient, source: str) -> None:
    series = load_config(Path(__file__).parents[2]).instruments["BTC"].series[f"BTC.spot.{source}"]

    def now() -> datetime:
        pytest.fail("A failed response must not be stamped as a payload")

    adapter = get_adapter(source, client, now)
    with pytest.raises(FetchError, match="Received HTML while expecting json"):
        adapter.fetch(series, date(2024, 3, 1), date(2024, 3, 1))
