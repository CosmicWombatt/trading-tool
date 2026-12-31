import json
import logging

import httpx
import pytest

from tt.alerts import ntfy
from tt.config import Secret


def test_ntfy_posts_only_the_expected_json() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    ntfy.send(Secret("A" * 64), "Title", "Message", transport=httpx.MockTransport(respond))
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "https://ntfy.sh/"
    assert "A" * 64 not in str(request.headers)
    assert json.loads(request.content) == {
        "topic": "A" * 64,
        "title": "Title",
        "message": "Message",
    }
    assert request.extensions["timeout"] == dict.fromkeys(
        ("connect", "read", "write", "pool"), 10.0
    )


@pytest.mark.parametrize("topic", ["", "a/b", "a b", "a\n", "é", "a" * 65])
def test_invalid_topic_never_opens_a_request(topic: str) -> None:
    def respond(_: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid topic reached the transport")

    with pytest.raises(ntfy.NtfyError, match="^ValueError$"):
        ntfy.send(Secret(topic), "Title", "Message", transport=httpx.MockTransport(respond))


@pytest.mark.parametrize("status", [302, 500, None])
@pytest.mark.parametrize("topic", ["zQ9_x", "fake-ntfy-credential-987654321"])
def test_error_is_safe_and_never_retried(
    status: int | None, topic: str, caplog: pytest.LogCaptureFixture
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if status is None:
            raise httpx.ConnectTimeout(f"quoted request: {request.content!r}", request=request)
        return httpx.Response(status, headers={"Location": f"https://example.test/{topic}"})

    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(ntfy.NtfyError) as raised,
    ):
        ntfy.send(Secret(topic), "Title", "Message", transport=httpx.MockTransport(respond))

    assert len(requests) == 1
    assert str(raised.value) == ("ConnectTimeout" if status is None else f"HTTP {status}")
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert topic not in caplog.text


@pytest.mark.parametrize(
    "failure,certain",
    [
        (400, True),
        (500, True),
        (502, False),
        (504, False),
        (302, False),
        (httpx.ConnectError, True),
        (httpx.ConnectTimeout, True),
        (httpx.PoolTimeout, True),
        (httpx.ReadError, False),
        (httpx.ReadTimeout, False),
        (httpx.WriteTimeout, False),
        (httpx.RemoteProtocolError, False),
        (RuntimeError, False),
    ],
)
def test_delivery_failure_certainty(failure: int | type[Exception], certain: bool) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if isinstance(failure, int):
            return httpx.Response(failure)
        raise failure(f"quoted body {request.content!r}")

    with pytest.raises(ntfy.NtfyError) as raised:
        ntfy.send(Secret("zQ9_x"), "Title", "Message", transport=httpx.MockTransport(respond))
    assert raised.value.certain is certain
    assert "zQ9_x" not in str(raised.value)
