import json
import logging
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from tt.config import BarCalendar, Instrument, Series, Session
from tt.data_update import _payload_clock
from tt.sources.base import DAILY_BARS_SCHEMA, ParseError
from tt.sources.http import FetchError, HttpClient
from tt.sources.registry import get_adapter, get_parser, min_interval_s
from tt.store.curate import ParsedRaw, curate_bars

FIXTURES = Path(__file__).parents[1] / "fixtures"
GLD = FIXTURES / "handchecked/yahoo_GLD_2024-03-18_3w.json"
STW = FIXTURES / "sources/yahoo_STW_2025-10-20_null.json"
IAU = FIXTURES / "sources/yahoo_IAU_2021-05-17_split.json"
UNKNOWN = FIXTURES / "sources/yahoo_unknown.json"
FETCHED_AT = datetime(2024, 4, 10, tzinfo=UTC)
START = date(2024, 3, 18)
END = date(2024, 4, 5)
NYSE = Session(ZoneInfo("America/New_York"), time(9, 30), time(16))
SPLIT_DAY = date(2021, 5, 24)


def _series(symbol: str, session: Session = NYSE) -> Series:
    return Series(
        id=f"{symbol}.tradable.yahoo",
        instrument=symbol,
        type="tradable",
        source="yahoo",
        symbol=symbol,
        price="close",
        ccy="USD",
        units="shares",
        calendar="nyse",
        session=session,
        weekend="keep",
    )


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
    series = _series(symbol)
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

    series = _series("UNKNOWN")
    client, requests = mock_yahoo(content)
    with pytest.raises(FetchError):
        get_adapter("yahoo", client, lambda: FETCHED_AT).fetch(series, START, END)
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("stamps", "error"),
    [
        ([datetime(2024, 3, 26, tzinfo=UTC)], "outside its session"),
        (
            [datetime(2024, 3, 25, 13, 30, tzinfo=UTC), datetime(2024, 3, 25, 19, tzinfo=UTC)],
            "duplicate trading date",
        ),
    ],
)
def test_fetch_rejects_invalid_session_stamps(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]],
    stamps: list[datetime],
    error: str,
) -> None:
    content = _chart([int(stamp.timestamp()) for stamp in stamps])
    assert get_parser("yahoo")(content).height == len(stamps)
    client, requests = mock_yahoo(content)
    with pytest.raises(FetchError, match=error):
        get_adapter("yahoo", client, lambda: FETCHED_AT).fetch(_series("GLD"), START, END)
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("symbol", "session", "fixture"),
    [
        (
            "GC=F",
            Session(ZoneInfo("America/New_York"), time(18), time(17)),
            FIXTURES / "handchecked/yahoo_GC_2024-03-18_3w.json",
        ),
        (
            "^AXJO",
            Session(ZoneInfo("Australia/Sydney"), time(10), time(16, 15)),
            FIXTURES / "handchecked/yahoo_AXJO_2024-03-18_3w.json",
        ),
        ("STW.AX", Session(ZoneInfo("Australia/Sydney"), time(10), time(16, 15)), STW),
    ],
)
def test_fetch_accepts_fixture_session_stamps(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]],
    symbol: str,
    session: Session,
    fixture: Path,
) -> None:
    body = fixture.read_bytes()
    client, _ = mock_yahoo(body)
    (payload,) = get_adapter("yahoo", client, lambda: FETCHED_AT).fetch(
        _series(symbol, session), START, END
    )
    assert payload.content == body


@pytest.mark.parametrize(
    ("start", "periods"), [(date(2021, 5, 17), ["1621209600", "0"]), (date(1970, 1, 1), ["0"])]
)
def test_fetch_split_history(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]],
    start: date,
    periods: list[str],
) -> None:
    series = _series("IAU")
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


def test_full_history_close_wins_after_split(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]],
) -> None:
    series = _series("IAU")
    instrument = Instrument(
        id=series.instrument,
        calendar=series.calendar,
        session=series.session,
        timeframes=("1d",),
        history_start=None,
        series={series.id: series},
        cross_check=(),
        fill_series=series.id,
    )
    calendar = BarCalendar(frozenset(), frozenset(range(5)))
    window = IAU.read_bytes()
    history = json.loads(window)
    result = history["chart"]["result"][0]
    split_stamp = datetime(2021, 5, 24, 13, 30, tzinfo=UTC)
    index = result["timestamp"].index(int(split_stamp.timestamp()))
    closes = result["indicators"]["quote"][0]["close"]
    full_history_close = 35.9
    assert closes[index] != full_history_close
    closes[index] = full_history_close
    client, _ = mock_yahoo(window, json.dumps(history).encode())
    clock = _payload_clock(lambda: FETCHED_AT, None)
    payloads = get_adapter("yahoo", client, clock).fetch(
        series, date(2021, 5, 17), date(2021, 5, 28)
    )
    first, second = payloads
    assert first.fetched_at < second.fetched_at
    parse = get_parser("yahoo")
    raw = [
        ParsedRaw(payload.fetched_at, payload.request_url_redacted, parse(payload.content))
        for payload in payloads
    ]
    curated = curate_bars(series, instrument, calendar, delay_minutes=30, raw=raw)
    daily = curated.filter(timeframe="1d", label_date=SPLIT_DAY)
    assert daily["close"].item() == full_history_close


@pytest.mark.parametrize(
    "history_body",
    [UNKNOWN.read_bytes(), _chart([int(datetime(2021, 5, 25, tzinfo=UTC).timestamp())])],
)
def test_invalid_split_history_fails_the_fetch(
    mock_yahoo: Callable[..., tuple[HttpClient, list[httpx.Request]]],
    history_body: bytes,
) -> None:
    series = _series("IAU")
    client, requests = mock_yahoo(IAU.read_bytes(), history_body)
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


def test_live_quote_row_is_dropped() -> None:
    # Yahoo appends a row stamped with the last trade time (meta.regularMarketTime) after the
    # day's open-stamped bar; it is a live quote, not a daily bar (^AXJO, 2026-12-07).
    body = json.loads(_chart([1796338800, 1796598000, 1796625764]))
    body["chart"]["result"][0]["meta"] = {"regularMarketTime": 1796625764}
    bars = get_parser("yahoo")(json.dumps(body).encode())
    assert bars["bar_start"].to_list() == [
        datetime(2026, 12, 3, 23, tzinfo=UTC),
        datetime(2026, 12, 6, 23, tzinfo=UTC),
    ]


def test_row_is_kept_when_regular_market_time_is_not_last() -> None:
    body = json.loads(_chart([1796338800, 1796598000]))
    body["chart"]["result"][0]["meta"] = {"regularMarketTime": 1796338800}
    assert get_parser("yahoo")(json.dumps(body).encode()).height == 2
