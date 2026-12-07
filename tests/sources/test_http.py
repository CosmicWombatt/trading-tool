import logging
from collections.abc import Callable, Iterator
from typing import Literal

import httpx
import pytest

from tt.config import Secret
from tt.sources.http import FetchError, HttpClient, redact_url

URL = "https://x.org/a"
KEYED_URL = f"{URL}?api_key=SECRET123"


def test_redact_fred_url() -> None:
    url = (
        "https://api.stlouisfed.org/fred/series/observations"
        "?series_id=CPIAUCSL&api_key=SECRET123&file_type=json"
    )
    assert redact_url(url) == (
        "https://api.stlouisfed.org/fred/series/observations"
        "?series_id=CPIAUCSL&api_key=***&file_type=json"
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (f"{URL}?API_KEY=x", f"{URL}?API_KEY=***"),
        (f"{URL}?token=a&b=1", f"{URL}?token=***&b=1"),
        (URL, URL),
        (f"{URL}?keyword=gold", f"{URL}?keyword=gold"),
        (
            f"{URL}?q=a%20b&api%5Fkey=x&key=y&q=%2f&SECRET=z#frag",
            f"{URL}?q=a%20b&api%5Fkey=***&key=***&q=%2f&SECRET=***#frag",
        ),
    ],
)
def test_redact_url(url: str, expected: str) -> None:
    assert redact_url(url) == expected


@pytest.fixture
def mock_client() -> Iterator[Callable[..., HttpClient]]:
    clients: list[HttpClient] = []

    def create(
        handler: Callable[[httpx.Request], httpx.Response],
        *,
        min_interval_s: dict[str, float] | None = None,
        max_retries: int = 3,
        sleep: Callable[[float], None] = lambda _: None,
    ) -> HttpClient:
        client = HttpClient(
            transport=httpx.MockTransport(handler),
            min_interval_s=min_interval_s,
            max_retries=max_retries,
            clock=lambda: 100.0,
            sleep=sleep,
        )
        clients.append(client)
        return client

    yield create
    for client in clients:
        client.close()


def test_fetch_json_bytes(mock_client: Callable[..., HttpClient]) -> None:
    content = b'{ "value": 1 }\n'

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["api_key"] == "SECRET123"
        return httpx.Response(200, content=content, headers={"content-type": "application/json"})

    result = mock_client(handler).get(URL, params={"api_key": Secret("SECRET123")}, expect="json")
    assert result.status_code == 200
    assert result.content == content
    assert result.content_type == "application/json"
    assert result.url_redacted == f"{URL}?api_key=***"


def test_fetch_html_bytes(mock_client: Callable[..., HttpClient]) -> None:
    content = b"<!DOCTYPE html><html></html>"
    client = mock_client(
        lambda _: httpx.Response(200, headers={"content-type": "text/html"}, content=content)
    )
    assert client.get(URL, expect="html").content == content


@pytest.mark.parametrize("expect", ["json", "csv", "binary", "xlsx"])
@pytest.mark.parametrize(
    ("content_type", "content"),
    [
        ("text/html", b"blocked"),
        ("application/json", b"\n  <!DOCTYPE html><html>"),
    ],
)
def test_html_is_fetch_error(
    mock_client: Callable[..., HttpClient],
    content_type: str,
    content: bytes,
    expect: Literal["json", "csv", "binary", "xlsx"],
) -> None:
    client = mock_client(
        lambda _: httpx.Response(200, headers={"content-type": content_type}, content=content)
    )
    with pytest.raises(FetchError, match="HTML"):
        client.get(URL, expect=expect)


@pytest.mark.parametrize(
    ("responses", "expected_sleeps", "succeeds"),
    [
        ([(429, {"Retry-After": "7"}), (200, {})], [7], True),
        ([(503, {}), (503, {}), (200, {})], [2, 4], True),
        ([(404, {})], [], False),
        ([(500, {})] * 4, [2, 4, 8], False),
        ([(429, {"Retry-After": "tomorrow"}), (200, {})], [2], True),
    ],
)
def test_retry_policy(
    mock_client: Callable[..., HttpClient],
    responses: list[tuple[int, dict[str, str]]],
    expected_sleeps: list[int],
    succeeds: bool,
) -> None:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status, headers = responses[len(requests)]
        requests.append(request)
        return httpx.Response(status, headers=headers)

    client = mock_client(handler, max_retries=3, sleep=sleeps.append)
    if succeeds:
        assert client.get(URL, expect="json").status_code == 200
    else:
        with pytest.raises(FetchError, match=str(responses[-1][0])):
            client.get(URL, expect="json")
    assert len(requests) == len(responses)
    assert sleeps == expected_sleeps


def test_throttle_is_per_host(mock_client: Callable[..., HttpClient]) -> None:
    sleeps: list[float] = []
    client = mock_client(
        lambda _: httpx.Response(200), min_interval_s={"x.org": 60}, sleep=sleeps.append
    )
    client.get(URL, expect="json")
    assert sleeps == []
    client.get(f"{URL}/second", expect="json")
    assert sleeps == [60]
    client.get("https://y.org/a", expect="json")
    assert sleeps == [60]


def test_key_does_not_reach_errors_or_logs(
    mock_client: Callable[..., HttpClient], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    with pytest.raises(FetchError) as error:
        mock_client(handler).get(KEYED_URL, expect="json")

    assert len(requests) == 4
    assert "api_key=***" in str(error.value)
    assert "SECRET123" not in str(error.value)
    assert all("SECRET123" not in record.getMessage() for record in caplog.records)


def test_transport_error_does_not_expose_its_message(
    mock_client: Callable[..., HttpClient],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed to connect to {request.url}", request=request)

    with pytest.raises(FetchError) as error:
        mock_client(handler).get(KEYED_URL, expect="json")
    assert "api_key=***" in str(error.value)
    assert error.value.__context__ is None


@pytest.mark.parametrize(
    ("timeouts", "expected_sleeps", "succeeds"),
    [(2, [2, 4], True), (4, [2, 4, 8], False)],
)
def test_transport_errors_are_retried(
    mock_client: Callable[..., HttpClient],
    timeouts: int,
    expected_sleeps: list[int],
    succeeds: bool,
) -> None:
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) <= timeouts:
            raise httpx.ReadTimeout(f"timed out reading {request.url}", request=request)
        return httpx.Response(200)

    client = mock_client(handler, max_retries=3, sleep=sleeps.append)
    if succeeds:
        assert client.get(KEYED_URL, expect="json").status_code == 200
    else:
        with pytest.raises(FetchError) as error:
            client.get(KEYED_URL, expect="json")
        assert str(error.value).startswith("Transport failure (ReadTimeout) for ")
        assert "SECRET123" not in str(error.value)
        assert error.value.__context__ is None
    assert len(requests) == min(timeouts + 1, 4)
    assert sleeps == expected_sleeps


def test_timeouts_allow_large_responses() -> None:
    client = HttpClient()
    try:
        timeout = client._client.timeout  # pyright: ignore[reportPrivateUsage]
        assert (timeout.connect, timeout.read) == (10.0, 120.0)
    finally:
        client.close()


@pytest.mark.parametrize(
    ("responses", "expected_sleeps"),
    [
        ([503, 429, 200], [60, 120]),
        ([500, 500, 500, 500], [60, 120, 240]),
        (["transport", 200], [60]),
    ],
)
def test_minimum_retry_delay(
    mock_client: Callable[..., HttpClient], responses: list[int | str], expected_sleeps: list[int]
) -> None:
    # A host that throttles for minutes (Dukascopy) asks for a longer wait between retries.
    sleeps: list[float] = []
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        answer = responses[len(calls)]
        calls.append(1)
        if answer == "transport":
            raise httpx.ConnectTimeout("timed out", request=request)
        assert isinstance(answer, int)
        return httpx.Response(answer, headers={"Retry-After": "1"})

    client = mock_client(handler, sleep=sleeps.append)
    if responses[-1] == 200:
        client.get(URL, retry_delay_s=60)
    else:
        with pytest.raises(FetchError):
            client.get(URL, retry_delay_s=60)
    assert sleeps == expected_sleeps
