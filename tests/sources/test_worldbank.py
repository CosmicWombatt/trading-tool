from datetime import date, datetime
from pathlib import Path

import httpx
import pytest
from worldbank_fixture import MONTHS, PAGE, WORKBOOK, pink_sheet, worldbank_response

from tt.config import ObservationSeries, load_config
from tt.sources.base import OBSERVATIONS_RAW_SCHEMA, ParseError, RawPayload
from tt.sources.http import FetchError, HttpClient
from tt.sources.registry import get_adapter, get_parser, min_interval_s

FETCHED_AT = datetime.fromisoformat("2024-04-10T12:00Z")


@pytest.fixture
def gold() -> ObservationSeries:
    return load_config(Path(__file__).parents[2]).observations["XAU.monthly_context.worldbank"]


def test_parse_monthly_prices() -> None:
    frame = get_parser("worldbank")(pink_sheet())
    assert frame.schema == OBSERVATIONS_RAW_SCHEMA
    assert frame.rows() == [
        (date(2024, 1, 1), "Gold", 2034.48, None),
        (date(2024, 1, 1), "Silver", 23.08, None),
        (date(2024, 2, 1), "Gold", 2023.27, None),
        (date(2024, 3, 1), "Gold", 2158.37, None),
        (date(2024, 3, 1), "Silver", 24.64, None),
    ]


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (pink_sheet(sheet_name="Other Prices"), "Monthly Prices"),
        (pink_sheet([]), "no data rows"),
        (pink_sheet([("2024M13", "2158.37", None)]), "period"),
        (pink_sheet(gold_name="Silver"), "Duplicate.*commodity"),
        (pink_sheet((*MONTHS, MONTHS[-1])), "Duplicate.*period"),
    ],
    ids=["missing-sheet", "empty-sheet", "malformed-period", "duplicate-name", "duplicate-period"],
)
def test_invalid_workbook(content: bytes, error: str) -> None:
    with pytest.raises(ParseError, match=error):
        get_parser("worldbank")(content)


@pytest.mark.parametrize(
    ("start", "end", "should_fetch"),
    [
        (None, date(2024, 4, 10), True),
        (date(2024, 3, 1), date(2024, 4, 30), False),
        (date(2024, 3, 1), date(2024, 5, 1), True),
        (date(2024, 11, 1), date(2024, 12, 31), False),
        (date(2024, 11, 1), date(2025, 1, 1), True),
    ],
)
def test_fetch_uses_first_workbook_link(
    gold: ObservationSeries, start: date | None, end: date, should_fetch: bool
) -> None:
    assert min_interval_s("worldbank") == {"www.worldbank.org": 2.0, "thedocs.worldbank.org": 2.0}
    requests: list[str] = []
    workbook = pink_sheet()

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return worldbank_response(request, workbook)

    client = HttpClient(httpx.MockTransport(respond))
    try:
        adapter = get_adapter("worldbank", client, lambda: FETCHED_AT)
        payloads = list(adapter.fetch(gold, start, end))
    finally:
        client.close()

    if should_fetch:
        assert requests == [PAGE, WORKBOOK]
        assert payloads == [RawPayload(workbook, WORKBOOK, "xlsx", FETCHED_AT)]
    else:
        assert requests == []
        assert payloads == []


def test_fetch_missing_workbook_link_raises(gold: ObservationSeries) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == PAGE
        return httpx.Response(200, html="<html>No workbook</html>")

    client = HttpClient(httpx.MockTransport(respond))
    try:
        adapter = get_adapter("worldbank", client, lambda: FETCHED_AT)
        with pytest.raises(FetchError, match="link"):
            list(adapter.fetch(gold, None, FETCHED_AT.date()))
    finally:
        client.close()


@pytest.mark.parametrize(
    ("workbook", "error"),
    [
        (b"PK\x03\x04garbage", f"Invalid World Bank workbook for {WORKBOOK}"),
        (pink_sheet(gold_name="Gold, LBMA"), f"Missing World Bank symbol 'Gold' for {WORKBOOK}"),
    ],
    ids=["corrupt-workbook", "missing-symbol"],
)
def test_fetch_rejects_unusable_workbook(
    gold: ObservationSeries, workbook: bytes, error: str
) -> None:
    client = HttpClient(httpx.MockTransport(lambda request: worldbank_response(request, workbook)))
    try:
        adapter = get_adapter("worldbank", client, lambda: FETCHED_AT)
        with pytest.raises(FetchError) as failure:
            list(adapter.fetch(gold, None, FETCHED_AT.date()))
        assert str(failure.value) == error
    finally:
        client.close()
