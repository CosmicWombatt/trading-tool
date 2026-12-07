"""FRED observations with ALFRED vintages where available."""

from collections.abc import Callable
from datetime import date, datetime, timedelta
from itertools import pairwise

import polars as pl

from tt.config import ObservationSeries, Secret, Secrets
from tt.sources.base import (
    OBSERVATIONS_RAW_SCHEMA,
    ParseError,
    RawPayload,
    parse_json,
    parse_number,
)
from tt.sources.http import FetchError, HttpClient

MIN_INTERVAL_S = {"api.stlouisfed.org": 0.6}

_API_URL = "https://api.stlouisfed.org/fred/series"
_VINTAGE_PAGE_SIZE = 10_000
_OBSERVATION_PAGE_SIZE = 100_000
_VINTAGES_PER_WINDOW = 1_900

type _Params = dict[str, str | int | Secret]


def _body(content: bytes) -> dict[str, object]:
    body = parse_json(content)
    if not isinstance(body, dict) or "error_code" in body:
        raise ParseError("Expected a FRED response object")
    return body


def _rows(body: dict[str, object], field: str) -> list[object]:
    rows = body.get(field)
    if not isinstance(rows, list):
        raise ParseError(f"Expected a FRED {field} list")
    return rows


def _date(value: object, field: str) -> date:
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ParseError(f"Invalid FRED date for {field}")


def _page(content: bytes, field: str, url_redacted: str) -> tuple[int, list[object]]:
    try:
        body = _body(content)
        count = body.get("count")
        if type(count) is not int or count < 0:
            raise ParseError("Invalid FRED count")
        return count, _rows(body, field)
    except ParseError as error:
        raise FetchError(f"Invalid FRED {field} page for {url_redacted}") from error


class FredAdapter:
    name = "fred"

    def __init__(
        self, client: HttpClient, now: Callable[[], datetime], secrets: Secrets | None = None
    ) -> None:
        self._client = client
        self._now = now
        self._api_key = secrets.fred_api_key if secrets is not None else None

    def _vintage_dates(self, params: _Params) -> list[date]:
        dates: list[date] = []
        while True:
            response = self._client.get(
                f"{_API_URL}/vintagedates",
                params=params | {"limit": _VINTAGE_PAGE_SIZE, "offset": len(dates)},
                expect="json",
            )
            count, rows = _page(response.content, "vintage_dates", response.url_redacted)
            if not rows and len(dates) < count:
                raise FetchError("FRED vintage pagination ended before reaching the reported count")
            try:
                dates.extend(_date(row, "vintage_dates") for row in rows)
            except ParseError as error:
                raise FetchError("Invalid FRED vintage date") from error
            if len(dates) >= count:
                break

        if not dates:
            raise FetchError("FRED series has no vintage dates")
        if any(first >= second for first, second in pairwise(dates)):
            raise FetchError("FRED vintage dates must be strictly ascending")
        return dates

    def _echoes_key(self, content: bytes) -> bool:
        # Reveal the key only here, so it never sits in fetch's frame locals.
        return self._api_key is not None and self._api_key.reveal().encode() in content

    def fetch(self, series: ObservationSeries, start: date | None, end: date) -> list[RawPayload]:
        if self._api_key is None:
            raise FetchError("FRED_API_KEY is not set")
        params: _Params = {
            "series_id": series.symbol,
            "api_key": self._api_key,
            "file_type": "json",
        }

        if start is not None:
            # BLS revises five calendar years of seasonally adjusted data each February.
            if series.alfred and series.frequency == "monthly":
                observation_start = date(start.year - 6, 1, 1)
            else:
                observation_start = start - timedelta(days=90)
            params["observation_start"] = observation_start.isoformat()

        windows: list[_Params] = [{}]
        if series.alfred:
            starts = (
                self._vintage_dates(params)[::_VINTAGES_PER_WINDOW] if start is None else [start]
            )
            ends = [next_start - timedelta(days=1) for next_start in starts[1:]] + [date.max]
            windows = [
                {"realtime_start": window_start.isoformat(), "realtime_end": window_end.isoformat()}
                for window_start, window_end in zip(starts, ends, strict=True)
            ]

        payloads: list[RawPayload] = []
        for window in windows:
            window_params = params | window | {"limit": _OBSERVATION_PAGE_SIZE}
            offset = 0
            while True:
                response = self._client.get(
                    f"{_API_URL}/observations",
                    params=window_params | {"offset": offset},
                    expect="json",
                )
                # Preserve response bytes verbatim only when they contain no credential.
                if self._echoes_key(response.content):
                    raise FetchError("FRED observations response contained the API key")
                count, _ = _page(response.content, "observations", response.url_redacted)
                payloads.append(
                    RawPayload(response.content, response.url_redacted, "json", self._now())
                )
                offset += _OBSERVATION_PAGE_SIZE
                if offset >= count:
                    break
        return payloads

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame:
        observations = _rows(_body(content), "observations")
        rows: list[tuple[date, str, float | None, date]] = []
        for observation in observations:
            if not isinstance(observation, dict):
                raise ParseError("Expected a FRED observation object")
            try:
                period_date = _date(observation["date"], "date")
                realtime_start = _date(observation["realtime_start"], "realtime_start")
                _date(observation["realtime_end"], "realtime_end")
                raw_value = observation["value"]
            except KeyError as error:
                raise ParseError(f"Missing FRED observation field {error}") from error
            value = None if raw_value == "." else parse_number(raw_value, "value")
            rows.append((period_date, "value", value, realtime_start))

        frame = pl.DataFrame(rows, schema=OBSERVATIONS_RAW_SCHEMA, orient="row")
        if frame.select("period_date", "realtime_start").is_duplicated().any():
            raise ParseError("Duplicate FRED observation date and realtime_start")
        return frame.sort("period_date", "realtime_start")


ADAPTER = FredAdapter
