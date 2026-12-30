from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tt.config import Config, load_config
from tt.engine.fills import FillError, fill_indices, is_synthetic

UNTIL = datetime(2022, 1, 1, tzinfo=UTC)
BAR_ENDS = {
    "GLD": tuple(
        datetime(2021, 12, day, 21, tzinfo=UTC) for day in (17, 20, 21, 22, 23, 27, 28, 29, 30, 31)
    ),
    "STW": tuple(
        datetime(2021, 12, day, 5, 15, tzinfo=UTC) for day in (17, 20, 21, 22, 23, 24, 29, 30, 31)
    ),
    "BTC": tuple(datetime(2021, 12, 18, tzinfo=UTC) + timedelta(days=day) for day in range(15)),
}


@pytest.mark.parametrize(
    ("series", "decision", "delay_minutes", "expected"),
    [
        ("GLD", "2021-12-17T22:00Z", 0, "2021-12-20T21:00Z"),
        ("GLD", "2021-12-23T22:00Z", 0, "2021-12-27T21:00Z"),
        ("STW", "2021-12-24T06:15Z", 0, "2021-12-29T05:15Z"),
        ("BTC", "2021-12-18T00:05Z", 0, "2021-12-19T00:00Z"),
        ("BTC", "2021-12-20T00:05Z", 0, "2021-12-21T00:00Z"),
        ("GLD", "2021-12-20T21:00:00Z", 0, "2021-12-21T21:00Z"),
        ("GLD", "2021-12-20T20:59:59.999999Z", 0, "2021-12-20T21:00Z"),
        ("BTC", "2021-12-21T00:00Z", 0, "2021-12-22T00:00Z"),
        ("GLD", "2021-12-20T20:00Z", 60, "2021-12-21T21:00Z"),
        ("GLD", "2021-12-20T20:00Z", 59, "2021-12-20T21:00Z"),
        ("GLD", "2021-12-31T22:00Z", 0, None),
        ("BTC", "2021-12-31T23:00Z", 0, "2022-01-01T00:00Z"),
    ],
)
def test_fill_at_first_eligible_close(
    series: str, decision: str, delay_minutes: int, expected: str | None
) -> None:
    bar_ends = BAR_ENDS[series]
    index = None if expected is None else bar_ends.index(datetime.fromisoformat(expected))
    assert fill_indices(
        bar_ends, [datetime.fromisoformat(decision)], UNTIL, timedelta(minutes=delay_minutes)
    ) == [index]


def test_fill_indices_preserve_decision_order() -> None:
    decisions = [
        datetime(2021, 12, 31, 22, tzinfo=UTC),
        datetime(2021, 12, 17, 22, tzinfo=UTC),
        datetime(2021, 12, 20, 20, tzinfo=UTC),
    ]
    assert fill_indices(BAR_ENDS["GLD"], decisions, UNTIL, timedelta()) == [None, 1, 1]


def test_fill_wait_at_seven_day_boundary() -> None:
    bar_ends = [datetime(2021, 12, day, 21, tzinfo=UTC) for day in (1, 20)]
    until = datetime(2021, 12, 31, tzinfo=UTC)
    boundary = datetime(2021, 12, 13, 21, tzinfo=UTC)
    early = datetime(2021, 12, 13, 20, 59, tzinfo=UTC)
    assert fill_indices(bar_ends, [boundary], until, timedelta()) == [1]
    assert fill_indices(bar_ends, [early], until, timedelta(minutes=1)) == [1]
    with pytest.raises(FillError, match="2021-12-13.*20:59"):
        fill_indices(bar_ends, [early], until, timedelta())


@pytest.mark.parametrize("decision", ["2021-12-10T00:00Z", "2021-12-23T23:59Z"])
def test_missing_close_raises_when_window_extends_past_seven_days(decision: str) -> None:
    with pytest.raises(FillError, match=decision[:10] + ".*" + decision[11:16]):
        fill_indices(
            [datetime(2021, 12, 1, 21, tzinfo=UTC)],
            [datetime.fromisoformat(decision)],
            datetime(2021, 12, 31, tzinfo=UTC),
            timedelta(),
        )


def test_missing_close_at_end_of_seven_day_window_is_unfilled() -> None:
    assert fill_indices(
        [datetime(2021, 12, 1, 21, tzinfo=UTC)],
        [datetime(2021, 12, 24, tzinfo=UTC)],
        datetime(2021, 12, 31, tzinfo=UTC),
        timedelta(),
    ) == [None]


@pytest.mark.parametrize("field", ["bar_ends", "decisions", "until"])
def test_fill_rejects_naive_datetimes(field: str) -> None:
    close = datetime(2021, 12, 20, 21, tzinfo=UTC)
    decision = datetime(2021, 12, 20, 20, tzinfo=UTC)
    with pytest.raises(FillError, match=field):
        fill_indices(
            [close.replace(tzinfo=None) if field == "bar_ends" else close],
            [decision.replace(tzinfo=None) if field == "decisions" else decision],
            UNTIL.replace(tzinfo=None) if field == "until" else UNTIL,
            timedelta(),
        )


@pytest.mark.parametrize(
    "bar_ends",
    [
        [BAR_ENDS["GLD"][1], BAR_ENDS["GLD"][0]],
        [BAR_ENDS["GLD"][0]] * 2,
        [UNTIL + timedelta(days=1)],
    ],
    ids=["unsorted", "duplicate", "past-until"],
)
def test_fill_rejects_invalid_bar_ends(bar_ends: list[datetime]) -> None:
    with pytest.raises(FillError, match="bar_ends"):
        fill_indices(bar_ends, [], UNTIL, timedelta())


def test_fill_rejects_negative_delay() -> None:
    with pytest.raises(FillError, match="delay"):
        fill_indices(BAR_ENDS["GLD"], [], UNTIL, timedelta(minutes=-1))


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(Path(__file__).resolve().parents[2])


@pytest.mark.parametrize(
    ("series_id", "synthetic"),
    [
        ("XAU.tradable.GLD", False),
        ("ASX200.tradable.STW", False),
        ("BTC.spot.bitstamp", False),
        ("BTC.spot.coinbase", False),
        ("XAU.spot.dukascopy", True),
        ("ASX200.spot.yahoo", True),
    ],
)
def test_configured_series_synthetic_flag(config: Config, series_id: str, synthetic: bool) -> None:
    instrument = config.instruments[series_id.split(".")[0]]
    assert is_synthetic(instrument.series[series_id]) is synthetic


def test_benchmark_fill_is_synthetic(config: Config) -> None:
    series = config.instruments["BTC"].series["BTC.spot.bitstamp"]
    assert is_synthetic(replace(series, type="benchmark")) is True


def test_futures_fill_raises(config: Config) -> None:
    with pytest.raises(FillError, match=r"XAU\.futures\.GC"):
        is_synthetic(config.instruments["XAU"].series["XAU.futures.GC"])


def test_monthly_context_fill_raises(config: Config) -> None:
    series = config.instruments["XAU"].series["XAU.spot.dukascopy"]
    with pytest.raises(FillError, match="monthly_context"):
        is_synthetic(replace(series, type="monthly_context"))
