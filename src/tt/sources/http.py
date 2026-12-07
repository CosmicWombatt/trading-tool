"""Shared HTTP downloads with retry, throttling and credential redaction."""

import math
import re
import time
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from threading import Lock
from typing import Literal
from urllib.parse import unquote_plus

import httpx

from tt import logs
from tt.config import Secret

_CREDENTIAL_NAMES = frozenset({"api_key", "apikey", "key", "token", "access_token", "secret"})
_URL_IN_TEXT = re.compile(r"""https?://[^\s<>"'`]+""", re.IGNORECASE)

type _Primitive = str | int | float | bool | None
type _Params = (
    Mapping[str, _Primitive | Sequence[_Primitive] | Secret]
    | list[tuple[str, _Primitive]]
    | tuple[tuple[str, _Primitive], ...]
    | httpx.QueryParams
    | str
    | bytes
)


def _redact_url(url: str, names: Set[str]) -> str:
    base, fragment_separator, fragment = url.partition("#")
    prefix, query_separator, query = base.partition("?")
    parts = []
    for parameter in query.split("&"):
        name, separator, _ = parameter.partition("=")
        if separator and unquote_plus(name).casefold() in names:
            parameter = f"{name}=***"
        parts.append(parameter)
    return prefix + query_separator + "&".join(parts) + fragment_separator + fragment


def redact_url(url: str) -> str:
    """Mask credential query values while preserving the rest of the URL verbatim."""
    return _redact_url(url, _CREDENTIAL_NAMES)


def redact_error(error: str) -> str:
    """Redact credential query parameters in URLs embedded in an error message."""
    return _URL_IN_TEXT.sub(lambda match: redact_url(match.group()), error)


class FetchError(RuntimeError):
    """A download failed."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class FetchResult:
    status_code: int
    content: bytes
    content_type: str
    url_redacted: str


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    fallback = 2 ** (attempt + 1)
    try:
        delay = float(response.headers.get("retry-after", ""))
    except ValueError:
        return fallback
    return delay if math.isfinite(delay) and delay >= 0 else fallback


class HttpClient:
    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        min_interval_s: dict[str, float] | None = None,
        max_retries: int = 3,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        logs.configure()
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        # FRED vintage windows and full CFTC histories take several seconds; httpx defaults to 5.
        self._client = httpx.Client(transport=transport, timeout=httpx.Timeout(120.0, connect=10.0))
        self._min_interval_s = dict(min_interval_s or {})
        self._max_retries = max_retries
        self._clock = clock
        self._sleep = sleep
        self._last_request: dict[str, float] = {}
        self._host_locks = {
            host: Lock() for host, interval in self._min_interval_s.items() if interval > 0
        }

    def close(self) -> None:
        self._client.close()

    def _send(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        lock = self._host_locks.get(host)
        if lock is None:
            return self._client.send(request)
        with lock:
            now = self._clock()
            last = self._last_request.get(host)
            if last is not None:
                delay = self._min_interval_s[host] - (now - last)
                if delay > 0:
                    self._sleep(delay)
                    now = self._clock()
            self._last_request[host] = now
            return self._client.send(request)

    def get(
        self,
        url: str,
        params: _Params | None = None,
        expect: Literal["json", "csv", "binary", "xlsx", "html"] = "binary",
        *,
        headers: Mapping[str, str] | None = None,
        retry_delay_s: float = 0.0,
    ) -> FetchResult:
        """Fetch a URL. retry_delay_s sets a minimum wait, doubling per attempt, between retries."""
        names = set(_CREDENTIAL_NAMES)
        url_redacted = redact_url(url)
        failure = "Invalid request"
        try:
            request_url = httpx.URL(url)
            if isinstance(params, Mapping) and not isinstance(params, httpx.QueryParams):
                names.update(
                    name.casefold() for name, value in params.items() if isinstance(value, Secret)
                )
                request_url = request_url.copy_merge_params(
                    {
                        name: value.reveal() if isinstance(value, Secret) else value
                        for name, value in params.items()
                    }
                )
            elif params:
                request_url = request_url.copy_merge_params(params)
            url_redacted = _redact_url(str(request_url), names)
            request = self._client.build_request("GET", request_url, headers=headers)

            for attempt in range(self._max_retries + 1):
                try:
                    response = self._send(request)
                except httpx.TransportError as error:
                    # Only the type name: the message may quote the URL with its credentials.
                    failure = f"Transport failure ({type(error).__name__})"
                    if attempt == self._max_retries:
                        break
                    self._sleep(max(2 ** (attempt + 1), retry_delay_s * 2**attempt))
                    continue
                status = response.status_code
                if response.is_success:
                    content_type = response.headers.get("content-type", "")
                    media_type = content_type.partition(";")[0].strip().lower()
                    prefix = response.content.lstrip()[:9].lower()
                    if expect != "html" and (
                        media_type == "text/html" or prefix.startswith((b"<!doctype", b"<html"))
                    ):
                        failure = f"Received HTML while expecting {expect}"
                        break
                    return FetchResult(status, response.content, content_type, url_redacted)

                failure = f"HTTP {status}"
                if attempt == self._max_retries or not (status == 429 or 500 <= status < 600):
                    raise FetchError(f"{failure} for {url_redacted}", status_code=status)
                self._sleep(max(_retry_delay(response, attempt), retry_delay_s * 2**attempt))
        except (httpx.InvalidURL, httpx.RequestError):
            # HTTPX exceptions may carry the original request and its credentials.
            pass
        raise FetchError(f"{failure} for {url_redacted}")
