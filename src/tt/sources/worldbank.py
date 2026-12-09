"""Monthly commodity prices from the World Bank Pink Sheet."""

import re
from collections.abc import Callable
from datetime import date, datetime
from io import BytesIO
from posixpath import join, normpath
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import polars as pl

from tt.config import ObservationSeries, Secrets
from tt.sources.base import OBSERVATIONS_RAW_SCHEMA, ParseError, RawPayload, parse_number
from tt.sources.http import FetchError, HttpClient

MIN_INTERVAL_S = {"www.worldbank.org": 2.0, "thedocs.worldbank.org": 2.0}

_PAGE_URL = "https://www.worldbank.org/en/research/commodity-markets"
_WORKBOOK_URL = re.compile(
    r"""https://thedocs\.worldbank\.org/[^"'\s<>]*CMO-Historical-Data-Monthly\.xlsx"""
)
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_PERIOD = re.compile(r"([0-9]{4})M([0-9]{2})")


def _monthly_sheet(archive: ZipFile) -> ET.Element:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    sheet = workbook.find("{*}sheets/{*}sheet[@name='Monthly Prices']")
    if sheet is None:
        raise ParseError("World Bank workbook has no Monthly Prices sheet")
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    relationship = relationships.find(f"{{*}}Relationship[@Id='{sheet.get(_REL_ID)}']")
    target = relationship.get("Target") if relationship is not None else None
    if not target:
        raise ParseError("World Bank workbook has no Monthly Prices sheet target")
    return ET.fromstring(archive.read(normpath(join("xl", target)).lstrip("/")))


def _cell_text(cell: ET.Element, strings: list[str]) -> str:
    value = cell.findtext("{*}v", "").strip()
    if cell.get("t") != "s" or not value:
        return value
    try:
        index = int(value)
        if index < 0:
            raise ValueError
        return strings[index].strip()
    except (IndexError, ValueError) as error:
        raise ParseError("Invalid World Bank shared string index") from error


def _period_date(value: str) -> date:
    match = _PERIOD.fullmatch(value)
    if match is not None:
        try:
            return date(int(match[1]), int(match[2]), 1)
        except ValueError as error:
            raise ParseError(f"Invalid World Bank period {value!r}") from error
    raise ParseError(f"Invalid World Bank period {value!r}")


class WorldBankAdapter:
    name = "worldbank"

    def __init__(
        self, client: HttpClient, now: Callable[[], datetime], secrets: Secrets | None = None
    ) -> None:
        self._client = client
        self._now = now

    def fetch(self, series: ObservationSeries, start: date | None, end: date) -> list[RawPayload]:
        if start is not None and end.year * 12 + end.month < start.year * 12 + start.month + 2:
            return []
        page = self._client.get(_PAGE_URL, expect="html")
        match = _WORKBOOK_URL.search(page.content.decode(errors="replace"))
        if match is None:
            raise FetchError(f"No monthly World Bank workbook link for {page.url_redacted}")
        workbook = self._client.get(match[0], expect="xlsx")
        fetched_at = self._now()
        try:
            frame = self.parse(workbook.content)
        except ParseError as error:
            raise FetchError(f"Invalid World Bank workbook for {workbook.url_redacted}") from error
        if frame.filter(pl.col("field") == series.symbol).is_empty():
            raise FetchError(
                f"Missing World Bank symbol {series.symbol!r} for {workbook.url_redacted}"
            )
        return [RawPayload(workbook.content, workbook.url_redacted, "xlsx", fetched_at)]

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame:
        try:
            with ZipFile(BytesIO(content)) as archive:
                sheet = _monthly_sheet(archive)
                shared = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        except (BadZipFile, ET.ParseError, KeyError) as error:
            raise ParseError("Invalid World Bank monthly workbook") from error

        strings = [
            "".join(text.text or "" for text in node.findall(".//{*}t"))
            for node in shared.iterfind("{*}si")
        ]
        fields: dict[str, str] = {}
        rows: list[tuple[date, str, float, None]] = []
        seen_periods: set[date] = set()
        for row in sheet.iterfind("{*}sheetData/{*}row"):
            number = row.get("r", "")
            cells = {
                cell.get("r", "").rstrip("0123456789"): cell
                for cell in row.iterfind("{*}c")
                if cell.findtext("{*}v", "").strip()
            }
            if number == "5":
                fields = {
                    column: _cell_text(cell, strings)
                    for column, cell in cells.items()
                    if column != "A"
                }
                names = [field for field in fields.values() if field]
                if len(names) != len(set(names)):
                    raise ParseError("Duplicate World Bank commodity names")
            if not number.isdecimal() or int(number) < 7 or not cells:
                continue
            period = _period_date(_cell_text(cells["A"], strings) if "A" in cells else "")
            if period in seen_periods:
                raise ParseError(f"Duplicate World Bank period {period}")
            seen_periods.add(period)
            for column, cell in cells.items():
                field = fields.get(column)
                value = cell.findtext("{*}v", "").strip()
                if field and cell.get("t", "n") == "n" and value != "…":
                    rows.append((period, field, parse_number(value, field), None))
        if not seen_periods:
            raise ParseError("World Bank Monthly Prices sheet has no data rows")
        if not fields:
            raise ParseError("World Bank Monthly Prices sheet has no commodity names")
        return pl.DataFrame(rows, schema=OBSERVATIONS_RAW_SCHEMA, orient="row").sort(
            "period_date", "field"
        )


ADAPTER = WorldBankAdapter
