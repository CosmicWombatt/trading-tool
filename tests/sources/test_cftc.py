import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import polars as pl
import pytest

from tt.config import ObservationSeries, load_config
from tt.sources import cftc
from tt.sources.base import OBSERVATIONS_RAW_SCHEMA, ParseError, RawPayload
from tt.sources.cftc import CftcAdapter
from tt.sources.http import HttpClient

ROOT = Path(__file__).parents[2]
GOLD_FIXTURE = ROOT / "tests/fixtures/handchecked/cftc_gold_2021-06.json"
FETCHED_AT = datetime(2026, 11, 30, 1, 0, tzinfo=UTC)
END = date(2026, 11, 30)
REPORT_DATE = "report_date_as_yyyy_mm_dd"
REPORT = {REPORT_DATE: "2021-06-15T00:00:00.000", "open_interest_all": "480127"}

type AdapterFactory = Callable[[Callable[[httpx.Request], httpx.Response]], CftcAdapter]


@pytest.fixture
def gold() -> ObservationSeries:
    return load_config(ROOT).observations["XAU.positioning.cftc"]


@pytest.fixture
def make_adapter() -> Iterator[AdapterFactory]:
    clients: list[HttpClient] = []

    def make(handler: Callable[[httpx.Request], httpx.Response]) -> CftcAdapter:
        def check_request(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.scheme == "https"
            assert request.url.host == "publicreporting.cftc.gov"
            assert request.url.path == "/resource/72hh-3qpy.json"
            return handler(request)

        client = HttpClient(transport=httpx.MockTransport(check_request), max_retries=0)
        clients.append(client)
        return CftcAdapter(client, lambda: FETCHED_AT)

    yield make
    for client in clients:
        client.close()


def test_parse_recorded_gold(gold: ObservationSeries) -> None:
    content = GOLD_FIXTURE.read_bytes()
    frame = CftcAdapter.parse(content)
    dates = [date(2021, 6, day) for day in (1, 8, 15, 22, 29)]
    expected_fields = set(gold.fields.values())

    assert frame.schema == OBSERVATIONS_RAW_SCHEMA
    assert frame["period_date"].unique(maintain_order=True).to_list() == dates
    assert len(expected_fields) == 14
    for period_date in dates:
        fields = frame.filter(pl.col("period_date") == period_date)["field"].to_list()
        assert expected_fields.issubset(fields)
    assert "market_and_exchange_names" not in frame["field"].to_list()
    assert frame["realtime_start"].null_count() == frame.height
    assert frame.equals(frame.sort("period_date", "field"))

    for period_date, fields in [
        (
            date(2021, 6, 15),
            {
                "open_interest_all": 480127.0,
                "m_money_positions_long_all": 138546.0,
                "m_money_positions_short_all": 41754.0,
            },
        ),
        (
            date(2021, 6, 22),
            {
                "m_money_positions_long_all": 110038.0,
                "m_money_positions_short_all": 47502.0,
            },
        ),
    ]:
        rows = frame.filter(
            (pl.col("period_date") == period_date) & pl.col("field").is_in(list(fields))
        )
        assert rows.select("field", "value").rows() == sorted(fields.items())

    assert CftcAdapter.parse(json.dumps(json.loads(content)[::-1]).encode()).equals(frame)


def test_parse_only_finite_numeric_strings() -> None:
    report = REPORT | {
        "cftc_contract_market_code": "088691",
        "negative": "-1.5",
        "scientific": "2.5e2",
        "nan": "NaN",
        "infinite": "inf",
        "overflow": "1e999",
        "json_number": 42,
        "null": None,
    }
    frame = CftcAdapter.parse(json.dumps([report]).encode())
    assert frame.select("field", "value").rows() == [
        ("cftc_contract_market_code", 88691.0),
        ("negative", -1.5),
        ("open_interest_all", 480127.0),
        ("scientific", 250.0),
    ]


def test_parse_empty() -> None:
    frame = CftcAdapter.parse(b"[]")
    assert frame.is_empty()
    assert frame.schema == OBSERVATIONS_RAW_SCHEMA


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"not JSON", id="non-json"),
        pytest.param(b"{}", id="non-list"),
        pytest.param(b"[1]", id="non-object-row"),
        pytest.param(b'[{"open_interest_all":"480127"}]', id="missing-date"),
        *[
            pytest.param(json.dumps([REPORT | {REPORT_DATE: value}]).encode(), id=case)
            for case, value in [
                ("non-midnight", "2021-06-15T12:00:00.000"),
                ("nonzero-fraction", "2021-06-15T00:00:00.0000001"),
                ("invalid-date", "2021-02-30T00:00:00.000"),
                ("date-only", "2021-06-15"),
                ("non-string-date", 20210615),
            ]
        ],
        pytest.param(
            json.dumps([REPORT, REPORT | {"open_interest_all": "1"}]).encode(),
            id="duplicate-date",
        ),
    ],
)
def test_parse_invalid_reports(content: bytes) -> None:
    with pytest.raises(ParseError):
        CftcAdapter.parse(content)


def test_fetch_backfill(make_adapter: AdapterFactory, gold: ObservationSeries) -> None:
    requests: list[httpx.Request] = []
    body = GOLD_FIXTURE.read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert dict(request.url.params) == {
            "cftc_contract_market_code": "088691",
            "$order": REPORT_DATE,
            "$limit": "50000",
            "$offset": "0",
        }
        return httpx.Response(200, content=body)

    payloads = make_adapter(handler).fetch(gold, None, END)

    assert len(requests) == 1
    assert payloads == [RawPayload(body, str(requests[0].url), "json", FETCHED_AT)]


def test_fetch_incremental(make_adapter: AdapterFactory, gold: ObservationSeries) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert dict(request.url.params) == {
            "cftc_contract_market_code": "088691",
            "$order": REPORT_DATE,
            "$limit": "50000",
            "$offset": "0",
            "$where": "report_date_as_yyyy_mm_dd >= '2026-10-20T00:00:00.000'",
        }
        return httpx.Response(200, json=[REPORT])

    assert len(make_adapter(handler).fetch(gold, date(2026, 11, 17), END)) == 1
    assert len(requests) == 1


def test_fetch_paging(
    make_adapter: AdapterFactory, gold: ObservationSeries, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cftc, "PAGE_SIZE", 2)
    reports = json.loads(GOLD_FIXTURE.read_bytes())
    bodies = [json.dumps(reports[offset : offset + 2]).encode() for offset in (0, 2, 4)]
    offsets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        assert params["$limit"] == "2"
        offset = int(params["$offset"])
        offsets.append(offset)
        assert len(offsets) <= len(bodies)
        return httpx.Response(200, content=bodies[offset // 2])

    payloads = make_adapter(handler).fetch(gold, None, END)

    assert offsets == [0, 2, 4]
    assert [payload.content for payload in payloads] == bodies


def test_fetch_missing_dataset(make_adapter: AdapterFactory, gold: ObservationSeries) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        pytest.fail("CFTC received a request without a dataset")

    with pytest.raises(ValueError, match="dataset"):
        make_adapter(handler).fetch(replace(gold, dataset=None), None, END)
