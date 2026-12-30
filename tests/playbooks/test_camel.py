from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import tt.playbooks  # noqa: F401
from tt.access import DataAccess
from tt.config import load_config
from tt.detect import DETECTORS
from tt.registry.families import Family
from tt.signals import SIGNALS, SignalError, compute_signal
from tt.validate.timing import compare_windows

type Publish = Callable[[Sequence[tuple[date, float, float, float]], str], DataAccess]

KEY = "camel.cycle_low_window@1"
DETECTOR = "cycle.low_15d@1"
SERIES = "BTC.spot.bitstamp"
START = datetime(2017, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
PAST_LOWS = (20, 40, 70, 110, 160)
PARAMS: dict[object, object] = {
    "lower_percentile": 25,
    "upper_percentile": 75,
    "min_past_cycles": 4,
    "max_window_bar": 90,
}


def _publish_bars(publish: Publish, count: int, lows: tuple[int, ...]) -> DataAccess:
    return publish(
        [
            ((START + i * DAY).date(), 101.0, 90.0 if i in lows else 100.0, 100.0)
            for i in range(count)
        ],
        SERIES,
    )


@pytest.fixture
def bars(publish: Publish) -> pl.DataFrame:
    return _publish_bars(publish, 215, (*PAST_LOWS, 195)).bars(SERIES, "1d").sort("bar_end")


@pytest.mark.parametrize(
    ("lower", "upper", "minimum", "maximum", "expected_windows"),
    [
        (25, 75, 4, 90, [(175, 12, 28), (210, 15, 25)]),
        (15, 85, 4, 90, [(175, 9, 31), (210, 11, 29)]),
        (25, 75, 4, 20, [(175, 12, 20), (210, 15, 20)]),
        (25, 75, 4, 10, [(175, 10, 10), (210, 10, 10)]),
        (25, 75, 6, 90, []),
    ],
)
def test_cycle_low_windows(
    bars: pl.DataFrame,
    lower: int,
    upper: int,
    minimum: int,
    maximum: int,
    expected_windows: list[tuple[int, int, int]],
) -> None:
    signal = SIGNALS[KEY](
        {
            "lower_percentile": lower,
            "upper_percentile": upper,
            "min_past_cycles": minimum,
            "max_window_bar": maximum,
        },
        SERIES,
        "1d",
    )
    expected = pl.DataFrame(
        [(bars[i, "available_at"], True, left, right) for i, left, right in expected_windows],
        schema={
            "available_at": pl.Datetime("us", "UTC"),
            "value": pl.Boolean,
            "window_from": pl.Int64,
            "window_to": pl.Int64,
        },
        orient="row",
    )
    assert_frame_equal(compute_signal(signal, {SERIES: bars}), expected, check_exact=True)


def test_whole_number_percentile_is_not_rounded_up(publish: Publish) -> None:
    # The 85th percentile is exactly 61; floating point gives 61.00000000000001.
    lows = (20, 37, 57, 77, 97, 118, 141, 204, 272)
    bars = _publish_bars(publish, 288, lows).bars(SERIES, "1d").sort("bar_end")
    params = {**PARAMS, "lower_percentile": 15, "upper_percentile": 85, "min_past_cycles": 8}
    result = compute_signal(SIGNALS[KEY](params, SERIES, "1d"), {SERIES: bars})
    assert result.rows() == [(bars[287, "available_at"], True, 5, 46)]


def test_shuffled_bars_give_the_same_windows(bars: pl.DataFrame) -> None:
    indices = [*range(1, bars.height, 2), *range(0, bars.height, 2)]
    signal = SIGNALS[KEY](PARAMS, SERIES, "1d")
    expected = compute_signal(signal, {SERIES: bars})
    assert expected.height == 2
    assert_frame_equal(compute_signal(signal, {SERIES: bars[indices]}), expected, check_exact=True)


def test_signal_declaration() -> None:
    spec = SIGNALS[KEY](PARAMS, SERIES, "1d").spec
    assert f"{spec.name}@{spec.version}" == KEY
    assert spec.kind == "window"
    assert spec.timeframe == "1d"
    assert spec.inputs == [SERIES]
    assert spec.params == PARAMS
    assert spec.price_link == "linked"
    assert "approximation" in spec.source_note
    assert "Camel Finance's cycle-low windows" in spec.source_note


@pytest.mark.parametrize(("cycle_length", "hit"), [(26, 0), (27, 1), (43, 1), (44, 0)])
def test_window_numbering_in_comparator(publish: Publish, cycle_length: int, hit: int) -> None:
    access = _publish_bars(publish, 281, (*PAST_LOWS, 160 + cycle_length))
    bars = access.bars(SERIES, "1d").sort("bar_end")
    signal = SIGNALS[KEY](PARAMS, SERIES, "1d")
    windows = compute_signal(signal, {SERIES: bars}).head(1)
    turns = DETECTORS[DETECTOR](bars, "low")
    family = Family(
        id="F0002",
        question="Does the cycle-low window contain the next low?",
        claim_type="timing_window",
        instrument="BTC",
        timeframe="1d",
        signal=KEY,
        variants=(),
        outcome={
            "kind": "turn_in_window",
            "series": SERIES,
            "direction": "low",
            "detector": DETECTOR,
            "span": {"from_bars": 1, "to_bars": 90},
            "confirm_within_bars": 15,
        },
        comparator={"kind": "same_window_other_dates", "draws": 1000},
        minimum_worthwhile_effect=0.1,
        evidence_required={"min_independent_events": 1},
        registered_at=START.date(),
    )

    # Bar 175 confirms the low at 160. The first bar ending after the issue is bar 176.
    assert windows.row(0) == (bars[175, "available_at"], True, 12, 28)
    result = compare_windows(
        access,
        load_config(Path(__file__).parents[2]),
        family,
        windows,
        turns,
        START,
        bars[-1, "available_at"],
        42,
    )
    assert result.n_independent == 1
    assert result.details["turns_found"] == 1
    assert result.details["observed"] == hit


@pytest.mark.parametrize("name", list(PARAMS))
@pytest.mark.parametrize("value", [0, True, 4.0])
def test_bad_parameter_value(name: str, value: object) -> None:
    with pytest.raises(SignalError):
        SIGNALS[KEY]({**PARAMS, name: value}, SERIES, "1d")


@pytest.mark.parametrize("name", list(PARAMS))
def test_missing_parameter(name: str) -> None:
    params = PARAMS.copy()
    del params[name]
    with pytest.raises(SignalError):
        SIGNALS[KEY](params, SERIES, "1d")


def test_extra_parameter() -> None:
    with pytest.raises(SignalError):
        SIGNALS[KEY]({**PARAMS, "extra": 1}, SERIES, "1d")


@pytest.mark.parametrize(("lower", "upper"), [(75, 75), (76, 75), (25, 100)])
def test_bad_percentile_bounds(lower: int, upper: int) -> None:
    with pytest.raises(SignalError):
        SIGNALS[KEY]({**PARAMS, "lower_percentile": lower, "upper_percentile": upper}, SERIES, "1d")


def test_only_daily_timeframe() -> None:
    with pytest.raises(SignalError):
        SIGNALS[KEY](PARAMS, SERIES, "1w")
