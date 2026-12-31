"""Deliver one notification without exposing its private ntfy topic."""

import re

import httpx

from tt import logs
from tt.config import Secret


class NtfyError(RuntimeError):
    """A delivery failed, described by its HTTP status or exception type only."""

    def __init__(self, detail: str, *, certain: bool) -> None:
        super().__init__(detail)
        self.certain = certain


def send(
    topic: Secret,
    title: str,
    message: str,
    *,
    transport: httpx.BaseTransport | None = None,
) -> None:
    """Post once, with the topic in the JSON body."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", topic.reveal()):
        raise NtfyError("ValueError", certain=True)

    logs.configure()
    try:
        with (
            httpx.Client(
                transport=transport, timeout=10.0, follow_redirects=False, trust_env=False
            ) as client,
            client.stream(
                "POST",
                "https://ntfy.sh/",
                json={"topic": topic.reveal(), "title": title, "message": message},
            ) as response,
        ):
            if response.is_success:
                return
            failure = f"HTTP {response.status_code}"
            certain = response.is_error and response.status_code not in (502, 504)
    except Exception as error:
        failure = type(error).__name__
        certain = isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
    # Transport errors may quote the request, including its body.
    raise NtfyError(failure, certain=certain)
