"""The source adapter contract and shared parsing helpers."""

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

import polars as pl

from tt.config import ObservationSeries, Series

SECONDS_PER_DAY = 86_400
DAILY_BARS_SCHEMA = pl.Schema(
    {
        "bar_start": pl.Datetime("us", "UTC"),
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Float64,
    }
)
OBSERVATIONS_RAW_SCHEMA = pl.Schema(
    {
        "period_date": pl.Date,
        "field": pl.Utf8,
        "value": pl.Float64,
        "realtime_start": pl.Date,
    }
)

type DailyBar = tuple[datetime, float, float, float, float, float]


@dataclass(frozen=True)
class RawPayload:
    content: bytes
    request_url_redacted: str
    ext: str
    fetched_at: datetime


class ParseError(ValueError):
    """A source payload could not be parsed."""


class SourceAdapter(Protocol):
    name: str

    def fetch(
        self, series: Series | ObservationSeries, start: date | None, end: date
    ) -> Iterable[RawPayload]: ...

    def parse(self, content: bytes, name: str = "") -> pl.DataFrame: ...


def daily_pages(start: date, end: date, page_size: int) -> Iterator[tuple[date, int]]:
    """Yield each page's first day and inclusive day count."""
    days = (end - start).days + 1
    for offset in range(0, days, page_size):
        yield start + timedelta(days=offset), min(page_size, days - offset)


def parse_json(content: bytes) -> object:
    try:
        return json.loads(content)
    except ValueError as error:
        raise ParseError("Expected a JSON payload") from error


def parse_bar_start(value: object) -> datetime:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ParseError("Expected a numeric timestamp")
    if isinstance(value, float) and not value.is_integer():
        raise ParseError("Expected a whole-second timestamp")
    try:
        seconds = int(value)
        start = datetime.fromtimestamp(seconds, UTC)
    except (ValueError, OverflowError, OSError) as error:
        raise ParseError("Invalid Unix timestamp") from error
    if seconds % SECONDS_PER_DAY:
        raise ParseError("Bar timestamp must be at midnight UTC")
    return start


def parse_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ParseError(f"Expected a number for {field}")
    try:
        number = float(value)
    except (ValueError, OverflowError) as error:
        raise ParseError(f"Invalid number for {field}") from error
    if not math.isfinite(number):
        raise ParseError(f"Expected a finite number for {field}")
    return number


def daily_bars_frame(rows: list[DailyBar]) -> pl.DataFrame:
    bars = pl.DataFrame(rows, schema=DAILY_BARS_SCHEMA, orient="row")
    if bars["bar_start"].is_duplicated().any():
        raise ParseError("Duplicate bar_start")
    return bars.sort("bar_start")
