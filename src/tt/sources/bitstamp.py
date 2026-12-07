"""Bitstamp daily OHLC candles."""

from collections.abc import Callable
from datetime import UTC, date, datetime, time

import polars as pl

from tt.config import Secrets, Series
from tt.sources.base import (
    SECONDS_PER_DAY,
    DailyBar,
    ParseError,
    RawPayload,
    daily_bars_frame,
    daily_pages,
    parse_bar_start,
    parse_json,
    parse_number,
)
from tt.sources.http import HttpClient

MIN_INTERVAL_S = {"www.bitstamp.net": 1.0}


class BitstampAdapter:
    name = "bitstamp"

    def __init__(
        self, client: HttpClient, now: Callable[[], datetime], *, secrets: Secrets | None = None
    ) -> None:
        self._client = client
        self._now = now

    def fetch(self, series: Series, start: date, end: date) -> list[RawPayload]:
        url = f"https://www.bitstamp.net/api/v2/ohlc/{series.symbol}/"
        payloads = []
        for page_start, days in daily_pages(start, end, page_size=1_000):
            start_seconds = int(datetime.combine(page_start, time.min, UTC).timestamp())
            response = self._client.get(
                url,
                params={"step": SECONDS_PER_DAY, "start": start_seconds, "limit": days},
                expect="json",
            )
            payloads.append(
                RawPayload(response.content, response.url_redacted, "json", self._now())
            )
        return payloads

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame:
        body = parse_json(content)
        if not isinstance(body, dict) or "errors" in body or "code" in body:
            raise ParseError("Expected a Bitstamp candles response")
        data = body.get("data")
        if not isinstance(data, dict) or not isinstance(ohlc := data.get("ohlc"), list):
            raise ParseError("Missing Bitstamp data.ohlc list")

        rows: list[DailyBar] = []
        for row in ohlc:
            if not isinstance(row, dict):
                raise ParseError("Expected a Bitstamp candle object")
            try:
                rows.append(
                    (
                        parse_bar_start(row["timestamp"]),
                        parse_number(row["open"], "open"),
                        parse_number(row["high"], "high"),
                        parse_number(row["low"], "low"),
                        parse_number(row["close"], "close"),
                        parse_number(row["volume"], "volume"),
                    )
                )
            except KeyError as error:
                raise ParseError(f"Missing Bitstamp candle field {error}") from error
        return daily_bars_frame(rows)


ADAPTER = BitstampAdapter
