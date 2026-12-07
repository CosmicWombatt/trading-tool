"""Daily on-chain observations from the Coin Metrics Community API."""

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

MIN_INTERVAL_S = {"community-api.coinmetrics.io": 1.0}

_API_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
_MIDNIGHT = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})T00:00:00(?:\.0+)?Z")


def _page(content: bytes) -> tuple[list[object], str | None]:
    body = parse_json(content)
    if not isinstance(body, dict) or not isinstance(data := body.get("data"), list):
        raise ParseError("Expected a Coin Metrics data list")
    next_url = body.get("next_page_url")
    if next_url is not None and (not isinstance(next_url, str) or not next_url):
        raise ParseError("Invalid Coin Metrics next_page_url")
    return data, next_url


def _period_date(value: object) -> date:
    # Check the full timestamp so nonzero nanoseconds cannot be truncated to midnight.
    match = _MIDNIGHT.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ParseError("Coin Metrics time must be at midnight UTC")
    try:
        return date.fromisoformat(match[1])
    except ValueError as error:
        raise ParseError("Invalid Coin Metrics time") from error


class CoinMetricsAdapter:
    name = "coinmetrics"

    def __init__(
        self, client: HttpClient, now: Callable[[], datetime], secrets: Secrets | None = None
    ) -> None:
        self._client = client
        self._now = now

    def fetch(self, series: ObservationSeries, start: date | None, end: date) -> list[RawPayload]:
        metrics = (field for field in series.fields.values() if not field.endswith("_derived"))
        params: dict[str, str | int] | None = {
            "assets": series.symbol,
            "metrics": ",".join(metrics),
            "frequency": "1d",
            "page_size": 10_000,
            "end_time": end.isoformat(),
        }
        if start is not None:
            params["start_time"] = (start - timedelta(days=7)).isoformat()

        payloads: list[RawPayload] = []
        url: str | None = _API_URL
        while url is not None:
            response = self._client.get(url, params=params, expect="json")
            try:
                _, url = _page(response.content)
                self.parse(response.content)
            except ParseError as error:
                raise FetchError(
                    f"Invalid Coin Metrics page for {response.url_redacted}"
                ) from error
            payloads.append(
                RawPayload(response.content, response.url_redacted, "json", self._now())
            )
            params = None  # Pagination URLs already contain the full query.
        return payloads

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame:
        data, _ = _page(content)
        rows: list[tuple[date, str, float, None]] = []
        for observation in data:
            if not isinstance(observation, dict):
                raise ParseError("Expected a Coin Metrics observation object")
            period = _period_date(observation.get("time"))
            values = {
                field: parse_number(value, field)
                for field, value in observation.items()
                # null: the metric did not exist yet that day (e.g. prices in 2009).
                if field not in ("asset", "time") and value is not None
            }
            market_cap = values.get("CapMrktCurUSD")
            mvrv = values.get("CapMVRVCur")
            supply = values.get("SplyCur")
            rows.extend((period, field, value, None) for field, value in values.items())
            if market_cap is not None and mvrv is not None and mvrv != 0:
                realised_cap = market_cap / mvrv
                rows.append((period, "CapRealUSD_derived", realised_cap, None))
                if supply is not None and supply != 0:
                    rows.append((period, "PriceRealUSD_derived", realised_cap / supply, None))

        frame = pl.DataFrame(rows, schema=OBSERVATIONS_RAW_SCHEMA, orient="row")
        if frame.select("period_date", "field").is_duplicated().any():
            raise ParseError("Duplicate Coin Metrics observation date and metric")
        return frame.sort("period_date", "field")


ADAPTER = CoinMetricsAdapter
