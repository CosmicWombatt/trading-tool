"""CFTC Commitments of Traders reports for one contract market."""

import re
from collections.abc import Callable
from datetime import date, datetime, timedelta

import polars as pl

from tt.config import ObservationSeries, Secrets
from tt.sources.base import (
    OBSERVATIONS_RAW_SCHEMA,
    ParseError,
    RawPayload,
    parse_json,
    parse_number,
)
from tt.sources.http import FetchError, HttpClient

MIN_INTERVAL_S = {"publicreporting.cftc.gov": 0.5}
PAGE_SIZE = 50_000

_API_URL = "https://publicreporting.cftc.gov/resource"
_REPORT_DATE = "report_date_as_yyyy_mm_dd"
_MIDNIGHT = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})T00:00:00(?:\.0+)?")


def _reports(content: bytes) -> list[object]:
    body = parse_json(content)
    if not isinstance(body, list):
        raise ParseError("Expected a CFTC report list")
    return body


def _period_date(value: object) -> date:
    match = _MIDNIGHT.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ParseError(f"CFTC {_REPORT_DATE} must be a midnight timestamp")
    try:
        return date.fromisoformat(match[1])
    except ValueError as error:
        raise ParseError(f"Invalid CFTC {_REPORT_DATE}") from error


class CftcAdapter:
    name = "cftc"

    def __init__(
        self, client: HttpClient, now: Callable[[], datetime], secrets: Secrets | None = None
    ) -> None:
        self._client = client
        self._now = now

    def fetch(self, series: ObservationSeries, start: date | None, end: date) -> list[RawPayload]:
        if series.dataset is None:
            raise ValueError("CFTC series requires a dataset")
        params: dict[str, str | int] = {
            "cftc_contract_market_code": series.symbol,
            "$order": _REPORT_DATE,
            "$limit": PAGE_SIZE,
        }
        if start is not None:
            since = start - timedelta(days=28)
            params["$where"] = f"{_REPORT_DATE} >= '{since.isoformat()}T00:00:00.000'"

        payloads: list[RawPayload] = []
        offset = 0
        while True:
            response = self._client.get(
                f"{_API_URL}/{series.dataset}.json",
                params=params | {"$offset": offset},
                expect="json",
            )
            try:
                page_length = len(_reports(response.content))
            except ParseError as error:
                raise FetchError(f"Invalid CFTC report page for {response.url_redacted}") from error
            payloads.append(
                RawPayload(response.content, response.url_redacted, "json", self._now())
            )
            if page_length < PAGE_SIZE:
                return payloads
            offset += PAGE_SIZE

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame:
        rows: list[tuple[date, str, float, None]] = []
        dates: set[date] = set()
        for report in _reports(content):
            if not isinstance(report, dict):
                raise ParseError("Expected a CFTC report object")
            period_date = _period_date(report.get(_REPORT_DATE))
            if period_date in dates:
                raise ParseError(f"Duplicate CFTC report date {period_date}")
            dates.add(period_date)

            for field, raw_value in report.items():
                if field == _REPORT_DATE or not isinstance(raw_value, str):
                    continue
                try:
                    value = parse_number(raw_value, field)
                except ParseError:
                    continue
                rows.append((period_date, field, value, None))

        return pl.DataFrame(rows, schema=OBSERVATIONS_RAW_SCHEMA, orient="row").sort(
            "period_date", "field"
        )


ADAPTER = CftcAdapter
