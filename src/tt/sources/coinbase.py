"""Coinbase Exchange daily candles."""

from collections.abc import Callable
from datetime import date, datetime, timedelta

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

MIN_INTERVAL_S = {"api.exchange.coinbase.com": 0.5}


class CoinbaseAdapter:
    name = "coinbase"

    def __init__(
        self, client: HttpClient, now: Callable[[], datetime], *, secrets: Secrets | None = None
    ) -> None:
        self._client = client
        self._now = now

    def fetch(self, series: Series, start: date, end: date) -> list[RawPayload]:
        url = f"https://api.exchange.coinbase.com/products/{series.symbol}/candles"
        payloads = []
        for page_start, days in daily_pages(start, end, page_size=300):
            page_end = page_start + timedelta(days=days - 1)
            response = self._client.get(
                url,
                params={
                    "granularity": SECONDS_PER_DAY,
                    "start": f"{page_start.isoformat()}T00:00:00Z",
                    "end": f"{page_end.isoformat()}T00:00:00Z",
                },
                expect="json",
            )
            payloads.append(
                RawPayload(response.content, response.url_redacted, "json", self._now())
            )
        return payloads

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame:
        body = parse_json(content)
        if not isinstance(body, list):
            raise ParseError("Expected a Coinbase candles list")

        rows: list[DailyBar] = []
        for row in body:
            if not isinstance(row, list) or len(row) != 6:
                raise ParseError("Expected a Coinbase candle with six fields")
            timestamp, low, high, open_price, close, volume = row
            rows.append(
                (
                    parse_bar_start(timestamp),
                    parse_number(open_price, "open"),
                    parse_number(high, "high"),
                    parse_number(low, "low"),
                    parse_number(close, "close"),
                    parse_number(volume, "volume"),
                )
            )
        return daily_bars_frame(rows)


ADAPTER = CoinbaseAdapter
