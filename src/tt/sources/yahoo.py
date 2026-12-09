"""Yahoo Finance daily chart bars."""

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from urllib.parse import quote

import polars as pl

from tt.calendar import check_session_stamp, trading_date
from tt.config import Secrets, Series, Session
from tt.sources.base import (
    DailyBar,
    ParseError,
    RawPayload,
    daily_bars_frame,
    parse_json,
    parse_number,
)
from tt.sources.http import FetchError, HttpClient

MIN_INTERVAL_S = {"query1.finance.yahoo.com": 2.0}
_FIELDS = ("open", "high", "low", "close", "volume")


def _chart_result(body: object) -> dict[str, object]:
    chart = body.get("chart") if isinstance(body, dict) else None
    if not isinstance(chart, dict) or chart.get("error") is not None:
        raise ParseError("Expected a successful Yahoo chart response")
    results = chart.get("result")
    if not isinstance(results, list) or not results or not isinstance(results[0], dict):
        raise ParseError("Missing Yahoo chart result")
    return results[0]


def _source_timestamp(value: object) -> datetime:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParseError("Expected a whole-second Yahoo timestamp")
    try:
        return datetime.fromtimestamp(value, UTC)
    except (ValueError, OverflowError, OSError) as error:
        raise ParseError("Invalid Yahoo Unix timestamp") from error


def _parse_bars(result: dict[str, object]) -> pl.DataFrame:
    timestamps = result.get("timestamp")
    if not isinstance(timestamps, list):
        raise ParseError("Missing Yahoo timestamp list")
    indicators = result.get("indicators")
    quotes = indicators.get("quote") if isinstance(indicators, dict) else None
    if not isinstance(quotes, list) or not quotes or not isinstance(quotes[0], dict):
        raise ParseError("Missing Yahoo quote object")

    columns: list[list[object]] = []
    for field in _FIELDS:
        values = quotes[0].get(field)
        if not isinstance(values, list) or len(values) != len(timestamps):
            raise ParseError(f"Yahoo {field} list must match the timestamp list")
        columns.append(values)

    # Yahoo appends a live-quote row stamped with the last trade time; it is not a daily bar.
    meta = result.get("meta")
    live = meta.get("regularMarketTime") if isinstance(meta, dict) else None
    if timestamps and isinstance(live, int) and timestamps[-1] == live:
        timestamps = timestamps[:-1]
        columns = [values[:-1] for values in columns]

    starts = [_source_timestamp(value) for value in timestamps]
    if len(set(starts)) != len(starts):
        raise ParseError("Duplicate Yahoo timestamp")

    rows: list[DailyBar] = []
    for start, (open_, high, low, close, volume) in zip(
        starts, zip(*columns, strict=True), strict=True
    ):
        if None in (open_, high, low, close):
            continue
        rows.append(
            (
                start,
                parse_number(open_, "open"),
                parse_number(high, "high"),
                parse_number(low, "low"),
                parse_number(close, "close"),
                0.0 if volume is None else parse_number(volume, "volume"),
            )
        )
    return daily_bars_frame(rows)


class YahooAdapter:
    name = "yahoo"
    ext = "json"

    def __init__(
        self, client: HttpClient, now: Callable[[], datetime], *, secrets: Secrets | None = None
    ) -> None:
        self._client = client
        self._now = now

    def fetch(self, series: Series, start: date, end: date) -> list[RawPayload]:
        symbol = quote(series.symbol, safe="")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        period1 = int(datetime.combine(start, time.min, UTC).timestamp())
        period2 = int(datetime.combine(end + timedelta(days=1), time.min, UTC).timestamp())

        payload, has_splits = self._fetch_chart(url, period1, period2, series.session)
        # Yahoo adjusts closes for splits across the entire history.
        if has_splits and period1 != 0:
            history, _ = self._fetch_chart(url, 0, period2, series.session)
            return [payload, history]
        return [payload]

    def _fetch_chart(
        self, url: str, period1: int, period2: int, session: Session
    ) -> tuple[RawPayload, bool]:
        response = self._client.get(
            url,
            params={
                "period1": period1,
                "period2": period2,
                "interval": "1d",
                "events": "div,split",
            },
            expect="json",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        try:
            result = _chart_result(parse_json(response.content))
            bars = _parse_bars(result)
            dates: set[date] = set()
            for stamp in bars["bar_start"]:
                day = trading_date(stamp, session)
                check_session_stamp(stamp, day, session)
                if day in dates:
                    raise ValueError(f"duplicate trading date {day}")
                dates.add(day)
        except (ValueError, OverflowError) as error:
            raise FetchError(f"Invalid Yahoo chart: {error} for {response.url_redacted}") from error

        events = result.get("events")
        has_splits = isinstance(events, dict) and bool(events.get("splits"))
        payload = RawPayload(response.content, response.url_redacted, self.ext, self._now())
        return payload, has_splits

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame:
        return _parse_bars(_chart_result(parse_json(content)))


ADAPTER = YahooAdapter
