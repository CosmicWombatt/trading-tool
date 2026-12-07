import lzma
import struct
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from tt.config import Series, Session
from tt.sources.base import DAILY_BARS_SCHEMA, ParseError
from tt.sources.http import FetchError, HttpClient
from tt.sources.registry import get_adapter, get_parser, min_interval_s

FIXTURES = Path(__file__).parents[1] / "fixtures/sources"
HOST = "datafeed.dukascopy.com"
FETCHED_AT = datetime(2026, 12, 7, tzinfo=UTC)
MAY_4 = (3239.195, 3252.115, 3236.745, 3247.745, 4.115220069885254)
MAY_5 = (3247.775, 3337.495, 3240.885, 3333.765, 37.56769943237305)
RECORD = struct.Struct(">5if")


@pytest.mark.parametrize(
    ("period", "kind", "count", "first", "last", "checks"),
    [
        ("2025", "day", 312, None, None, {4: MAY_4, 5: MAY_5}),
        ("2025-05", "hour", 26, date(2025, 5, 1), date(2025, 5, 30), {4: MAY_4, 5: MAY_5}),
        ("2025-05-05", "min", 1, date(2025, 5, 5), date(2025, 5, 5), {5: MAY_5}),
    ],
)
def test_parse_candles(
    period: str,
    kind: str,
    count: int,
    first: date | None,
    last: date | None,
    checks: dict[int, tuple[float, float, float, float, float]],
) -> None:
    body = (FIXTURES / f"dukascopy_XAUUSD_{period}_{kind}.bi5").read_bytes()
    bars = get_parser("dukascopy")(body, name=f"20260101T000000000000Z.XAUUSD.{period}.{kind}.bi5")

    assert bars.schema == DAILY_BARS_SCHEMA
    assert bars.height == count
    stamps = bars["bar_start"].to_list()
    assert datetime(2025, 5, 3, tzinfo=UTC) not in stamps
    if first is not None and last is not None:
        assert stamps[0] == datetime.combine(first, time.min, UTC)
        assert stamps[-1] == datetime.combine(last, time.min, UTC)
    for day, expected in checks.items():
        (_, open_, high, low, close, volume) = bars.filter(
            bar_start=datetime(2025, 5, day, tzinfo=UTC)
        ).row(0)
        assert (open_, high, low, close) == expected[:4]
        if kind == "day":
            assert volume == expected[4]
        else:
            assert volume == pytest.approx(expected[4], rel=0, abs=1e-6)


def test_empty_body() -> None:
    bars = get_parser("dukascopy")(b"", "asset.XAGUSD.2025.day.bi5")
    assert bars.schema == DAILY_BARS_SCHEMA
    assert bars.is_empty()


@pytest.mark.parametrize("symbol", ["XAUUSD", "XAGUSD"])
def test_parse_prices_from_both_symbols(symbol: str) -> None:
    trade = RECORD.pack(0, 1001, 1002, 1000, 1003, 0)
    placeholders = b"".join(RECORD.pack(day * 86400, 1, 1, 1, 1, 0) for day in range(1, 366))
    body = lzma.compress(trade + placeholders, format=lzma.FORMAT_ALONE)
    bars = get_parser("dukascopy")(body, f"{symbol}.2024.day.bi5")
    assert bars.rows() == [(datetime(2024, 1, 1, tzinfo=UTC), 1.001, 1.003, 1.0, 1.002, 0.0)]


@pytest.mark.parametrize(
    ("body", "name"),
    [
        (b"x" * 25, "asset.XAUUSD.2025.day.bi5"),
        (lzma.compress(b"x" * 25, format=lzma.FORMAT_ALONE), "asset.XAUUSD.2025.day.bi5"),
        (b"", ""),
        (b"", "asset.XAUUSD.day.bi5"),
        (b"", "asset.XAUUSD.2025.hour.bi5"),
        (b"", "asset.XAUUSD.2025-02-29.min.bi5"),
        (b"", "asset.EURUSD.2025.day.bi5"),
    ],
)
def test_invalid_file(body: bytes, name: str) -> None:
    with pytest.raises(ParseError):
        get_parser("dukascopy")(body, name)


@pytest.mark.parametrize(
    ("period", "limit"),
    [("2024.day", 366 * 86400), ("2024-02.hour", 29 * 86400), ("2025-05-05.min", 86400)],
)
def test_single_out_of_period_record_rejected(period: str, limit: int) -> None:
    parse = get_parser("dukascopy")
    for offset in (-1, limit):
        body = lzma.compress(struct.pack(">5if", offset, 1, 1, 1, 1, 0), format=lzma.FORMAT_ALONE)
        with pytest.raises(ParseError):
            parse(body, f"XAUUSD.{period}.bi5")


@pytest.mark.parametrize(
    ("period", "kind", "count"),
    [("2025-05-05", "min", 600), ("2025-05", "hour", 700), ("2025", "day", 334)],
)
def test_truncated_records(period: str, kind: str, count: int) -> None:
    fixture = FIXTURES / f"dukascopy_XAUUSD_{period}_{kind}.bi5"
    records = lzma.decompress(fixture.read_bytes(), format=lzma.FORMAT_ALONE)
    body = lzma.compress(records[: count * RECORD.size], format=lzma.FORMAT_ALONE)
    with pytest.raises(ParseError):
        get_parser("dukascopy")(body, f"XAUUSD.{period}.{kind}.bi5")


def _minute_file_with_offset(offset: int) -> bytes:
    fixture = FIXTURES / "dukascopy_XAUUSD_2025-05-05_min.bi5"
    records = bytearray(lzma.decompress(fixture.read_bytes(), format=lzma.FORMAT_ALONE))
    struct.pack_into(">i", records, RECORD.size, offset)
    return lzma.compress(records, format=lzma.FORMAT_ALONE)


@pytest.mark.parametrize("offset", [0, 30], ids=["duplicate", "off-step"])
def test_bad_slot_offset(offset: int) -> None:
    with pytest.raises(ParseError):
        get_parser("dukascopy")(_minute_file_with_offset(offset), "XAUUSD.2025-05-05.min.bi5")


type MockFeed = Callable[[list[str]], tuple[HttpClient, list[httpx.Request], list[float]]]


@pytest.fixture
def mock_feed() -> Iterator[MockFeed]:
    clients: list[HttpClient] = []

    def make(missing: list[str]) -> tuple[HttpClient, list[httpx.Request], list[float]]:
        requests: list[httpx.Request] = []
        times: list[float] = []
        now = 0.0

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            times.append(now)
            return httpx.Response(404 if request.url.path in missing else 200)

        def sleep(seconds: float) -> None:
            nonlocal now
            now += seconds

        client = HttpClient(
            httpx.MockTransport(respond),
            min_interval_s=min_interval_s("dukascopy"),
            sleep=sleep,
            clock=lambda: now,
        )
        clients.append(client)
        return client, requests, times

    yield make
    for client in clients:
        client.close()


SERIES = Series(
    id="XAU.spot.dukascopy",
    instrument="XAU",
    type="spot",
    source="dukascopy",
    symbol="XAUUSD",
    price="bid",
    ccy="USD",
    units="USD/oz",
    calendar="metals",
    session=Session(ZoneInfo("UTC"), time.min, None),
    weekend="fold",
)
YEAR = "BID_candles_day_1.bi5"
MONTH = "BID_candles_hour_1.bi5"
DAY = "BID_candles_min_1.bi5"


@pytest.mark.parametrize(
    ("start", "end", "paths", "exts"),
    [
        (
            date(2024, 12, 28),
            date(2026, 12, 7),
            [f"{year}/{YEAR}" for year in (2024, 2025)]
            + [f"2026/{month:02}/{MONTH}" for month in range(11)]
            + [f"2026/11/{day:02}/{DAY}" for day in (1, 2, 3, 4, 6)],
            ["2024.day", "2025.day"]
            + [f"2026-{month:02}.hour" for month in range(1, 12)]
            + [f"2026-12-{day:02}.min" for day in (1, 2, 3, 4, 6)],
        ),
        (
            date(2026, 12, 3),
            date(2026, 12, 7),
            [f"2026/11/{day:02}/{DAY}" for day in (3, 4, 6)],
            [f"2026-12-{day:02}.min" for day in (3, 4, 6)],
        ),
        (
            date(2026, 11, 29),
            date(2026, 12, 2),
            [f"2026/10/{MONTH}", f"2026/11/01/{DAY}"],
            ["2026-11.hour", "2026-12-01.min"],
        ),
    ],
)
def test_fetch_plan(
    mock_feed: MockFeed,
    start: date,
    end: date,
    paths: list[str],
    exts: list[str],
) -> None:
    client, requests, times = mock_feed([])
    payloads = list(get_adapter("dukascopy", client, lambda: FETCHED_AT).fetch(SERIES, start, end))

    urls = [f"https://{HOST}/datafeed/XAUUSD/{path}" for path in paths]
    assert min_interval_s("dukascopy") == {HOST: 20.0}
    assert [str(request.url) for request in requests] == urls
    assert [payload.request_url_redacted for payload in payloads] == urls
    assert [payload.ext for payload in payloads] == [f"XAUUSD.{ext}.bi5" for ext in exts]
    assert all(payload.content == b"" and payload.fetched_at == FETCHED_AT for payload in payloads)
    assert times == [20.0 * i for i in range(len(urls))]


def test_previous_year_fallback(
    mock_feed: MockFeed,
) -> None:
    prefix = "/datafeed/XAGUSD/"
    missing = prefix + f"2025/{YEAR}"
    client, requests, _ = mock_feed([missing])
    series = replace(SERIES, symbol="XAGUSD")
    payloads = list(
        get_adapter("dukascopy", client, lambda: FETCHED_AT).fetch(
            series, date(2025, 12, 20), date(2026, 1, 5)
        )
    )

    days = (1, 2, 4)
    assert [request.url.path for request in requests] == (
        [missing]
        + [prefix + f"2025/{month:02}/{MONTH}" for month in range(12)]
        + [prefix + f"2026/00/{day:02}/{DAY}" for day in days]
    )
    assert [payload.ext for payload in payloads] == (
        [f"XAGUSD.2025-{month:02}.hour.bi5" for month in range(1, 13)]
        + [f"XAGUSD.2026-01-{day:02}.min.bi5" for day in days]
    )


def test_previous_year_and_december_fallback(mock_feed: MockFeed) -> None:
    prefix = "/datafeed/XAUUSD/"
    missing_year = prefix + f"2025/{YEAR}"
    missing_month = prefix + f"2025/11/{MONTH}"
    client, requests, _ = mock_feed([missing_year, missing_month])
    payloads = list(
        get_adapter("dukascopy", client, lambda: FETCHED_AT).fetch(
            SERIES, date(2025, 12, 20), date(2026, 1, 5)
        )
    )

    december = [day for day in range(20, 32) if day not in (20, 27)]
    january = (1, 2, 4)
    assert [request.url.path for request in requests] == (
        [missing_year]
        + [prefix + f"2025/{month:02}/{MONTH}" for month in range(11)]
        + [missing_month]
        + [prefix + f"2025/11/{day:02}/{DAY}" for day in december]
        + [prefix + f"2026/00/{day:02}/{DAY}" for day in january]
    )
    assert [payload.ext for payload in payloads] == (
        [f"XAUUSD.2025-{month:02}.hour.bi5" for month in range(1, 12)]
        + [f"XAUUSD.2025-12-{day:02}.min.bi5" for day in december]
        + [f"XAUUSD.2026-01-{day:02}.min.bi5" for day in january]
    )


def test_previous_month_fallback(mock_feed: MockFeed) -> None:
    prefix = "/datafeed/XAUUSD/"
    missing = prefix + f"2026/00/{MONTH}"
    client, requests, _ = mock_feed([missing])
    payloads = list(
        get_adapter("dukascopy", client, lambda: FETCHED_AT).fetch(
            SERIES, date(2026, 1, 15), date(2026, 2, 3)
        )
    )

    january = [day for day in range(15, 32) if day not in (17, 24, 31)]
    assert [request.url.path for request in requests] == (
        [missing]
        + [prefix + f"2026/00/{day:02}/{DAY}" for day in january]
        + [prefix + f"2026/01/{day:02}/{DAY}" for day in (1, 2)]
    )
    assert [payload.ext for payload in payloads] == (
        [f"XAUUSD.2026-01-{day:02}.min.bi5" for day in january]
        + ["XAUUSD.2026-02-01.min.bi5", "XAUUSD.2026-02-02.min.bi5"]
    )


def test_fetch_end_is_capped_at_current_utc_day(mock_feed: MockFeed) -> None:
    client, requests, _ = mock_feed([])
    now = datetime(2026, 12, 7, 1, tzinfo=UTC)
    payloads = list(
        get_adapter("dukascopy", client, lambda: now).fetch(
            SERIES, date(2026, 12, 3), date(2026, 12, 9)
        )
    )
    assert [request.url.path for request in requests] == [
        f"/datafeed/XAUUSD/2026/11/{day:02}/{DAY}" for day in (3, 4, 6)
    ]
    assert [payload.ext for payload in payloads] == [
        f"XAUUSD.2026-12-{day:02}.min.bi5" for day in (3, 4, 6)
    ]


@pytest.mark.parametrize(
    "content",
    [
        b"not lzma at all",
        lzma.compress(b"x" * 25, format=lzma.FORMAT_ALONE),
        _minute_file_with_offset(90000),
    ],
    ids=["garbage", "partial-record", "out-of-range-offset"],
)
def test_fetch_rejects_invalid_download(content: bytes) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"https://{HOST}/datafeed/XAUUSD/2026/11/01/{DAY}"
        return httpx.Response(200, content=content)

    with closing(HttpClient(httpx.MockTransport(respond))) as client:
        adapter = get_adapter("dukascopy", client, lambda: FETCHED_AT)
        payloads = iter(adapter.fetch(SERIES, date(2026, 12, 1), date(2026, 12, 2)))
        with pytest.raises(FetchError, match="^Invalid Dukascopy file: ") as failure:
            next(payloads)
        assert str(failure.value).endswith(f" for https://{HOST}/datafeed/XAUUSD/2026/11/01/{DAY}")


@pytest.mark.parametrize(
    ("start", "missing"),
    [
        (date(2024, 1, 1), f"2024/{YEAR}"),
        (date(2026, 1, 1), f"2026/00/{MONTH}"),
        (date(2026, 12, 1), f"2026/11/01/{DAY}"),
    ],
)
def test_other_404_propagates(
    mock_feed: MockFeed,
    start: date,
    missing: str,
) -> None:
    path = f"/datafeed/XAUUSD/{missing}"
    client, requests, _ = mock_feed([path])
    with pytest.raises(FetchError, match="HTTP 404"):
        list(
            get_adapter("dukascopy", client, lambda: FETCHED_AT).fetch(
                SERIES, start, date(2026, 12, 7)
            )
        )
    assert [request.url.path for request in requests] == [path]


def test_unknown_symbol(
    mock_feed: MockFeed,
) -> None:
    client, requests, _ = mock_feed([])
    with pytest.raises(ValueError, match="EURUSD"):
        list(
            get_adapter("dukascopy", client, lambda: FETCHED_AT).fetch(
                replace(SERIES, symbol="EURUSD"), date(2026, 12, 1), date(2026, 12, 7)
            )
        )
    assert requests == []


def test_throttled_request_waits_a_minute_before_retrying() -> None:
    answers = iter([httpx.Response(503), httpx.Response(429), httpx.Response(200)])
    sleeps: list[float] = []
    client = HttpClient(
        httpx.MockTransport(lambda _: next(answers)), sleep=sleeps.append, clock=lambda: 0.0
    )
    with closing(client):
        adapter = get_adapter("dukascopy", client, lambda: FETCHED_AT)
        payloads = list(adapter.fetch(SERIES, date(2026, 12, 3), date(2026, 12, 4)))
    assert len(payloads) == 1
    assert sleeps == [60, 120]
