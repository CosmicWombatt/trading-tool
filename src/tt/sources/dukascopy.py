"""Dukascopy bid candles for spot gold and silver, aggregated into UTC days."""

import lzma
import re
from calendar import isleap, monthrange
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, time, timedelta
from struct import Struct

import polars as pl

from tt.config import Secrets, Series
from tt.sources.base import SECONDS_PER_DAY, DailyBar, ParseError, RawPayload, daily_bars_frame
from tt.sources.http import FetchError, HttpClient

_HOST = "datafeed.dukascopy.com"
MIN_INTERVAL_S = {_HOST: 20.0}
_SYMBOLS = {"XAUUSD", "XAGUSD"}
_NAME = re.compile(r"(?:^|\.)([A-Z]+)\.([0-9]{4}(?:-[0-9]{2}){0,2})\.(day|hour|min)\.bi5\Z")
_DATE_SUFFIX = {"day": "-01-01", "hour": "-01", "min": ""}
_STEP_SECONDS = {"day": SECONDS_PER_DAY, "hour": 3600, "min": 60}
_RECORD = Struct(">5if")


def _file_period(name: str) -> tuple[date, int, int]:
    match = _NAME.search(name)
    if match is None or match[1] not in _SYMBOLS:
        raise ParseError(f"Invalid Dukascopy raw filename: {name!r}")
    period, kind = match[2], match[3]
    try:
        start = date.fromisoformat(period + _DATE_SUFFIX[kind])
    except ValueError as error:
        raise ParseError(f"Invalid Dukascopy period in {name!r}") from error

    if kind == "day":
        days = 365 + isleap(start.year)
    elif kind == "hour":
        days = monthrange(start.year, start.month)[1]
    else:
        days = 1
    return start, days * SECONDS_PER_DAY, _STEP_SECONDS[kind]


class DukascopyAdapter:
    name = "dukascopy"

    def __init__(
        self, client: HttpClient, now: Callable[[], datetime], *, secrets: Secrets | None = None
    ) -> None:
        self._client = client
        self._now = now

    def fetch(self, series: Series, start: date, end: date) -> Iterator[RawPayload]:
        symbol = series.symbol
        if symbol not in _SYMBOLS:
            raise ValueError(f"Unknown Dukascopy symbol: {symbol}")
        end = min(end, self._now().astimezone(UTC).date())
        if start >= end:
            return

        for year in range(start.year, end.year):
            try:
                yield self._download(symbol, date(year, 1, 1), "day")
            except FetchError as error:
                if error.status_code != 404 or year != end.year - 1:
                    raise
                for month in range(1, 13):
                    fallback_end = date(end.year, 1, 1) if month == 12 else None
                    yield from self._fetch_month(symbol, date(year, month, 1), start, fallback_end)

        first_month = start.month if start.year == end.year else 1
        current_month = end.replace(day=1)
        for month in range(first_month, end.month):
            month_start = date(end.year, month, 1)
            fallback_end = current_month if month == end.month - 1 else None
            yield from self._fetch_month(symbol, month_start, start, fallback_end)

        yield from self._fetch_days(symbol, max(start, current_month), end)

    def _fetch_month(
        self, symbol: str, month_start: date, start: date, fallback_end: date | None
    ) -> Iterator[RawPayload]:
        try:
            yield self._download(symbol, month_start, "hour")
        except FetchError as error:
            if error.status_code != 404 or fallback_end is None:
                raise
            yield from self._fetch_days(symbol, max(start, month_start), fallback_end)

    def _fetch_days(self, symbol: str, start: date, end: date) -> Iterator[RawPayload]:
        for offset in range((end - start).days):
            day = start + timedelta(days=offset)
            if day.weekday() != 5:
                yield self._download(symbol, day, "min")

    def _download(self, symbol: str, start: date, kind: str) -> RawPayload:
        year = f"{start.year:04d}"
        month_path = f"{year}/{start.month - 1:02d}"
        if kind == "day":
            period, path = year, year
        elif kind == "hour":
            period, path = f"{year}-{start.month:02d}", month_path
        else:
            period, path = start.isoformat(), f"{month_path}/{start.day:02d}"

        url = f"https://{_HOST}/datafeed/{symbol}/{path}/BID_candles_{kind}_1.bi5"
        # Dukascopy throttles bursts for a minute or more: wait 60, 120, then 240 s between retries.
        response = self._client.get(url, retry_delay_s=60.0)
        ext = f"{symbol}.{period}.{kind}.bi5"
        try:
            self.parse(response.content, ext)
        except ParseError as error:
            raise FetchError(
                f"Invalid Dukascopy file: {error} for {response.url_redacted}"
            ) from error
        return RawPayload(response.content, response.url_redacted, ext, self._now())

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame:
        start, period_seconds, step = _file_period(name)
        if not content:
            return daily_bars_frame([])
        try:
            records = lzma.decompress(content, format=lzma.FORMAT_ALONE)
        except lzma.LZMAError as error:
            raise ParseError("Invalid Dukascopy LZMA payload") from error
        if len(records) % _RECORD.size:
            raise ParseError("Incomplete Dukascopy candle record")
        count = len(records) // _RECORD.size
        expected_count = period_seconds // step
        if count != expected_count:
            raise ParseError(f"Expected {expected_count} Dukascopy candle records, got {count}")

        bars: dict[int, DailyBar] = {}
        for index, (offset, open_, close, low, high, volume) in enumerate(
            _RECORD.iter_unpack(records)
        ):
            expected_offset = index * step
            if offset != expected_offset:
                raise ParseError(
                    f"Expected Dukascopy candle offset {expected_offset}, got {offset}"
                )
            if volume == 0 and open_ == close == low == high:
                continue

            day = offset // SECONDS_PER_DAY
            previous = bars.get(day)
            if previous is None:
                stamp = datetime.combine(start + timedelta(days=day), time.min, UTC)
                bars[day] = (stamp, open_ / 1000, high / 1000, low / 1000, close / 1000, volume)
            else:
                stamp, first_open, max_high, min_low, _, total_volume = previous
                bars[day] = (
                    stamp,
                    first_open,
                    max(max_high, high / 1000),
                    min(min_low, low / 1000),
                    close / 1000,
                    total_volume + volume,
                )
        return daily_bars_frame(list(bars.values()))


ADAPTER = DukascopyAdapter
