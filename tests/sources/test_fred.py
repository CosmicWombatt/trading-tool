import json
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from tt.config import ObservationSeries, Secret, Secrets, load_config
from tt.sources.base import OBSERVATIONS_RAW_SCHEMA, ParseError
from tt.sources.fred import FredAdapter
from tt.sources.http import FetchError, HttpClient

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests/fixtures/handchecked"
FETCHED_AT = datetime(2026, 11, 30, 1, 0, tzinfo=UTC)
API_KEY = "0123456789abcdef0123456789abcdef"
SECRETS = Secrets(fred_api_key=Secret(API_KEY))
OBSERVATION = {
    "date": "2025-09-01",
    "realtime_start": "2025-10-24",
    "realtime_end": "9999-12-31",
    "value": "324.368",
}

type AdapterFactory = Callable[
    [Callable[[httpx.Request], httpx.Response], Secrets | None], FredAdapter
]


def _series(frequency: str = "daily") -> ObservationSeries:
    symbol = {"daily": "DGS10", "weekly": "WALCL", "monthly": "CPIAUCSL"}[frequency]
    return ObservationSeries(
        id=f"US.macro.{symbol}",
        instrument="US",
        type="macro",
        source="fred",
        symbol=symbol,
        frequency=frequency,
        units="index",
        dataset=None,
        fields={},
    )


@pytest.fixture
def make_adapter() -> Iterator[AdapterFactory]:
    clients: list[HttpClient] = []

    def make(
        handler: Callable[[httpx.Request], httpx.Response], secrets: Secrets | None
    ) -> FredAdapter:
        def check_request(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.scheme == "https"
            assert request.url.host == "api.stlouisfed.org"
            assert request.url.params["file_type"] == "json"
            assert request.url.params["api_key"] == API_KEY
            return handler(request)

        client = HttpClient(transport=httpx.MockTransport(check_request), max_retries=0)
        clients.append(client)
        return FredAdapter(client, lambda: FETCHED_AT, secrets)

    yield make
    for client in clients:
        client.close()


def test_parse_recorded_2025_cpi() -> None:
    frame = FredAdapter.parse((FIXTURES / "fred_CPIAUCSL_2025.json").read_bytes())

    assert frame.height == 13
    assert frame.schema == OBSERVATIONS_RAW_SCHEMA
    assert frame["field"].to_list() == ["value"] * 13
    vintages = frame.select("period_date", "realtime_start", "value")
    assert vintages.filter(frame["period_date"] == date(2025, 9, 1)).rows() == [
        (date(2025, 9, 1), date(2025, 10, 24), 324.368),
        (date(2025, 9, 1), date(2026, 2, 13), 324.245),
    ]
    assert vintages.filter(frame["period_date"] == date(2025, 10, 1)).rows() == [
        (date(2025, 10, 1), date(2025, 12, 18), None),
    ]


def test_parse_recorded_1971_to_1973_cpi() -> None:
    content = (FIXTURES / "fred_CPIAUCSL_1971-1973.json").read_bytes()
    frame = FredAdapter.parse(content)

    assert frame.height == 65
    assert frame.filter(frame["period_date"] == date(1971, 10, 1)).select(
        "realtime_start", "value"
    ).rows() == [
        (date(1972, 7, 21), 122.39),
        (date(1973, 5, 22), 122.4),
        (date(1973, 6, 21), None),
        (date(1994, 2, 17), 40.9),
    ]
    body = json.loads(content)
    body["observations"].reverse()
    assert FredAdapter.parse(json.dumps(body).encode()).equals(
        frame.sort("period_date", "realtime_start")
    )


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"not JSON", id="non-json"),
        pytest.param(b'{"error_code":400,"error_message":"Bad Request."}', id="fred-error"),
        pytest.param(b"{}", id="missing-observations"),
        pytest.param(b'{"observations":{}}', id="invalid-observations"),
        pytest.param(b'{"observations":[null]}', id="invalid-row"),
        *[
            pytest.param(
                json.dumps(
                    {
                        "observations": [
                            {key: value for key, value in OBSERVATION.items() if key != field}
                        ]
                    }
                ).encode(),
                id=f"missing-{field}",
            )
            for field in OBSERVATION
        ],
        *[
            pytest.param(
                json.dumps({"observations": [OBSERVATION | {field: value}]}).encode(),
                id=f"invalid-{field}-{value}",
            )
            for field, value in [
                ("date", "2025-02-30"),
                ("realtime_start", "yesterday"),
                ("realtime_end", "tomorrow"),
                ("value", "unknown"),
                ("value", "NaN"),
                ("value", "inf"),
                ("value", "-inf"),
            ]
        ],
        pytest.param(
            json.dumps({"observations": [OBSERVATION, OBSERVATION | {"value": "1"}]}).encode(),
            id="duplicate-vintage",
        ),
    ],
)
def test_parse_invalid_observations(content: bytes) -> None:
    with pytest.raises(ParseError):
        FredAdapter.parse(content)


@pytest.mark.parametrize(("page_cap", "offsets"), [(10000, [0]), (2000, [0, 2000])])
def test_backfill_windows(make_adapter: AdapterFactory, page_cap: int, offsets: list[int]) -> None:
    dates = [date(2000, 1, 1) + timedelta(days=i) for i in range(3850)]
    vintage_offsets: list[int] = []
    requests: list[httpx.QueryParams] = []
    bodies: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        assert params["series_id"] == "DGS10"
        if request.url.path == "/fred/series/vintagedates":
            offset = int(params["offset"])
            vintage_offsets.append(offset)
            assert params["limit"] == "10000"
            limit = min(page_cap, int(params["limit"]))
            return httpx.Response(
                200,
                json={
                    "count": len(dates),
                    "vintage_dates": [day.isoformat() for day in dates[offset : offset + limit]],
                },
            )
        assert request.url.path == "/fred/series/observations"
        requests.append(params)
        body = json.dumps({"count": 0, "observations": []}, indent=len(requests)).encode()
        bodies.append(body)
        return httpx.Response(200, content=body)

    adapter = make_adapter(handler, SECRETS)
    payloads = adapter.fetch(_series(), None, date(2026, 11, 30))

    assert vintage_offsets == offsets
    assert all("observation_start" not in params for params in requests)
    assert [(params["limit"], params["offset"]) for params in requests] == [("100000", "0")] * 3
    starts = dates[::1900]
    ends = [start - timedelta(days=1) for start in starts[1:]] + [date.max]
    windows = [(params["realtime_start"], params["realtime_end"]) for params in requests]
    assert windows == [
        (start.isoformat(), end.isoformat()) for start, end in zip(starts, ends, strict=True)
    ]
    assert windows == [
        ("2000-01-01", "2005-03-14"),
        ("2005-03-15", "2010-05-27"),
        ("2010-05-28", "9999-12-31"),
    ]
    assert [payload.content for payload in payloads] == bodies
    for payload in payloads:
        assert payload.ext == "json"
        assert payload.fetched_at == FETCHED_AT
        assert "api_key=***" in payload.request_url_redacted
        assert API_KEY not in repr(payload)
    assert API_KEY not in repr(adapter)
    assert all(API_KEY not in repr(value) for value in vars(adapter).values())


def test_empty_vintage_list(make_adapter: AdapterFactory) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/fred/series/vintagedates"
        return httpx.Response(200, json={"count": 0, "vintage_dates": []})

    with pytest.raises(FetchError):
        make_adapter(handler, SECRETS).fetch(_series(), None, date(2026, 11, 30))


def test_observation_paging(make_adapter: AdapterFactory) -> None:
    offsets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/fred/series/observations"
        params = request.url.params
        assert params["limit"] == "100000"
        offset = int(params["offset"])
        offsets.append(offset)
        assert len(offsets) <= 2
        return httpx.Response(
            200, json={"count": 150000, "offset": offset, "limit": 100000, "observations": []}
        )

    adapter = make_adapter(handler, SECRETS)
    payloads = adapter.fetch(_series(), date(2026, 11, 20), date(2026, 11, 30))
    assert offsets == [0, 100000]
    assert [json.loads(payload.content)["offset"] for payload in payloads] == offsets


@pytest.mark.parametrize(
    ("frequency", "observation_start"),
    [
        ("daily", "2026-08-22"),
        ("weekly", "2026-08-22"),
        ("monthly", "2020-01-01"),
    ],
)
def test_incremental_lookback(
    make_adapter: AdapterFactory, frequency: str, observation_start: str
) -> None:
    requests: list[httpx.Request] = []
    series = _series(frequency)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/fred/series/observations"
        requests.append(request)
        assert dict(request.url.params) == {
            "series_id": series.symbol,
            "api_key": API_KEY,
            "file_type": "json",
            "realtime_start": "2026-11-20",
            "realtime_end": "9999-12-31",
            "observation_start": observation_start,
            "limit": "100000",
            "offset": "0",
        }
        return httpx.Response(200, json={"count": 1, "observations": [OBSERVATION]})

    adapter = make_adapter(handler, SECRETS)
    assert len(adapter.fetch(series, date(2026, 11, 20), date(2026, 11, 30))) == 1
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("start", "lookback"),
    [
        pytest.param(None, {}, id="backfill"),
        pytest.param(date(2026, 11, 30), {"observation_start": "2026-09-01"}, id="incremental"),
    ],
)
def test_spx_fetches_current_observations_only(
    make_adapter: AdapterFactory, start: date | None, lookback: dict[str, str]
) -> None:
    series = load_config(REPO_ROOT).observations["SPX.spot.fred"]
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.path == "/fred/series/observations"
        assert dict(request.url.params) == {
            "series_id": "SP500",
            "api_key": API_KEY,
            "file_type": "json",
            "limit": "100000",
            "offset": "0",
            **lookback,
        }
        return httpx.Response(
            200,
            json={
                "count": 1,
                "observations": [
                    {
                        "date": "2016-12-01",
                        "realtime_start": "2026-11-30",
                        "realtime_end": "2026-11-30",
                        "value": "2191.08",
                    }
                ],
            },
        )

    payloads = make_adapter(handler, SECRETS).fetch(series, start, date(2026, 11, 30))

    assert len(requests) == len(payloads) == 1


def test_http_error_redacts_key(
    make_adapter: AdapterFactory, caplog: pytest.LogCaptureFixture
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=API_KEY)

    adapter = make_adapter(handler, SECRETS)
    with caplog.at_level("INFO"):
        with pytest.raises(FetchError, match="HTTP 500") as raised:
            adapter.fetch(_series(), date(2026, 11, 20), date(2026, 11, 30))
    assert API_KEY not in str(raised.value)
    assert API_KEY not in caplog.text


def test_response_containing_key_is_rejected(make_adapter: AdapterFactory) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 0, "observations": [], "api_key": API_KEY})

    adapter = make_adapter(handler, SECRETS)
    with pytest.raises(FetchError) as raised:
        adapter.fetch(_series(), date(2026, 11, 20), date(2026, 11, 30))
    assert API_KEY not in str(raised.value)


@pytest.mark.parametrize("secrets", [None, Secrets(fred_api_key=None)])
def test_missing_key(make_adapter: AdapterFactory, secrets: Secrets | None) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        pytest.fail("FRED received a request without credentials")

    adapter = make_adapter(handler, secrets)
    with pytest.raises(FetchError, match="^FRED_API_KEY is not set$"):
        adapter.fetch(_series(), None, date(2026, 11, 30))
