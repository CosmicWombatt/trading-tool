import random
from collections.abc import Callable, Mapping
from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tt.access import DataAccess
from tt.config import Config
from tt.signals import SignalSpec, load_inputs

from .lookahead import assert_informative, assert_no_lookahead, example_times

SERIES = "BTC.spot.bitstamp"
type Compute = Callable[[Mapping[str, pl.DataFrame]], pl.DataFrame]


@pytest.fixture
def bars(
    publish: Callable[[list[tuple[date, float, float, float]], str], DataAccess],
    config: Config,
) -> pl.DataFrame:
    closes = [7.0, 2.0, 10.0, 3.0, 9.0, 5.0, 11.0, 1.0] * 5
    rows = [
        (date(2021, 1, 1) + timedelta(days=i), close, close, close)
        for i, close in enumerate(closes)
    ]
    spec = SignalSpec(
        name="test.mean",
        version="1",
        inputs=[SERIES],
        timeframe="1d",
        params={},
        kind="state",
        source_note="Synthetic rolling mean",
    )
    return load_inputs(publish(rows, SERIES), config, spec)[SERIES]


def _signal(value: pl.Expr, known_at: str = "available_at") -> Compute:
    def compute(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return data[SERIES].select(pl.col(known_at).alias("available_at"), value.alias("value"))

    return compute


def test_trailing_mean_is_causal(bars: pl.DataFrame) -> None:
    close = pl.col("close")
    compute = _signal(close > close.rolling_mean(5))
    assert_no_lookahead(compute, {SERIES: bars}, bars["available_at"].to_list(), "available_at")


@pytest.mark.parametrize(
    "compute",
    [
        _signal(pl.col("close") > pl.col("close").rolling_mean(5, center=True)),
        _signal(pl.col("close").shift(-1)),
        _signal(pl.col("close") / pl.col("close").mean()),
        _signal(pl.col("close") > pl.col("close").rolling_mean(5), "bar_end"),
    ],
    ids=["centered_mean", "next_bar", "whole_history_mean", "premature_stamp"],
)
def test_signal_lookahead_fails(bars: pl.DataFrame, compute: Compute) -> None:
    times = sorted(bars["bar_end"].to_list() + bars["available_at"].to_list())
    with pytest.raises(AssertionError):
        assert_no_lookahead(compute, {SERIES: bars}, times, "available_at")


def _swing_low(early_stamp: bool) -> Compute:
    def compute(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        low = pl.col("low")
        is_low = (low < low.shift(-1)) & (low < low.shift(-2))
        confirmed_at = pl.col("bar_end") if early_stamp else pl.col("available_at").shift(-2)
        return (
            data[SERIES]
            .select("bar_end", confirmed_at=confirmed_at, is_low=is_low)
            .filter("is_low")
            .drop("is_low")
        )

    return compute


def test_detector_can_confirm_two_bars_later(bars: pl.DataFrame) -> None:
    compute = _swing_low(early_stamp=False)
    assert not compute({SERIES: bars}).is_empty()
    assert_no_lookahead(compute, {SERIES: bars}, bars["available_at"].to_list(), "confirmed_at")


def test_detector_cannot_backdate_confirmation(bars: pl.DataFrame) -> None:
    compute = _swing_low(early_stamp=True)
    with pytest.raises(AssertionError):
        assert_no_lookahead(compute, {SERIES: bars}, bars["available_at"].to_list(), "confirmed_at")


def test_each_compute_gets_fresh_frames(bars: pl.DataFrame) -> None:
    original = bars.clone()
    frames: list[pl.DataFrame] = []

    def compute(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        frame = data[SERIES]
        assert frame is not bars
        assert all(frame is not previous for previous in frames)
        frames.append(frame)
        frame.drop_in_place("open")
        return frame.select("available_at", "close")

    times = bars["available_at"].tail(5).to_list()
    assert_no_lookahead(compute, {SERIES: bars}, times, "available_at")
    assert_frame_equal(bars, original, check_exact=True)


@pytest.mark.parametrize(
    "changes",
    [
        lambda frame: frame.reverse(),
        lambda frame: frame.with_columns(pl.col("value").cast(pl.Float32)),
        lambda frame: frame.with_columns(value=pl.lit(None, dtype=pl.Float64)),
        lambda frame: frame.with_columns(value=pl.col("value") + 0.00000000001),
        lambda frame: frame.select("value", "available_at"),
        lambda frame: frame.with_columns(extra=pl.lit(1)),
    ],
    ids=["row_order", "dtype", "nulls", "float_precision", "column_order", "extra_column"],
)
def test_prefix_must_match_exactly(
    bars: pl.DataFrame, changes: Callable[[pl.DataFrame], pl.DataFrame]
) -> None:
    def compute(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        frame = data[SERIES].select("available_at", value=pl.col("close"))
        return changes(frame) if frame.height < bars.height else frame

    with pytest.raises(AssertionError):
        assert_no_lookahead(compute, {SERIES: bars}, [bars["available_at"][-2]], "available_at")


def test_output_cannot_emit_a_row_after_cutoff(bars: pl.DataFrame) -> None:
    def compute(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return data[SERIES].select(available_at=pl.col("available_at") + timedelta(minutes=1))

    with pytest.raises(AssertionError):
        assert_no_lookahead(compute, {SERIES: bars}, [bars["available_at"][-2]], "available_at")


def test_output_can_be_later_by_a_nanosecond(bars: pl.DataFrame) -> None:
    def compute(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return data[SERIES].select(
            available_at=pl.col("available_at").dt.cast_time_unit("ns") + pl.duration(nanoseconds=1)
        )

    with pytest.raises(AssertionError, match="after"):
        assert_no_lookahead(compute, {SERIES: bars}, [bars["available_at"][-2]], "available_at")


def test_filters_every_input_without_reordering(bars: pl.DataFrame) -> None:
    data = {
        "bars": bars.reverse(),
        "observations": bars.select("available_at", "label_date", value="close"),
    }
    cutoff = bars["available_at"][-2]
    expected_inputs = iter(
        [
            data,
            {name: frame.filter(pl.col("available_at") <= cutoff) for name, frame in data.items()},
        ]
    )

    def compute(inputs: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        for name, expected in next(expected_inputs).items():
            assert_frame_equal(inputs[name], expected, check_exact=True)
        return inputs["bars"].select("available_at", "close")

    assert_no_lookahead(compute, data, [cutoff], "available_at")


def test_example_times_include_exact_publications_for_each_input(
    bars: pl.DataFrame, config: Config
) -> None:
    observations = bars.select(
        available_at=pl.col("available_at") + timedelta(hours=2),
        period_date="label_date",
        value="close",
    )
    data = {"bars": bars.reverse(), "observations": observations}
    seed = config.settings.seed
    times = example_times(data, seed)
    published = bars["available_at"].to_list() + observations["available_at"].to_list()
    required = published + [stamp - timedelta(microseconds=1) for stamp in published]
    assert set(required) <= set(times)
    assert len(set(times) - set(required)) >= 25
    assert times == example_times(data, seed)


CLOSE = pl.col("close")
BREAKOUT = CLOSE > CLOSE.shift(1).rolling_max(20)


def _sparse(event: pl.Expr, stamp: str, known_at: str = "available_at") -> Compute:
    def compute(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        rows = data[SERIES].filter(event)
        return rows.select(pl.col(stamp).alias(known_at), value=pl.lit(True))

    return compute


@pytest.mark.parametrize("history", range(3))
@pytest.mark.parametrize(
    ("compute", "known_at", "causal"),
    [
        (_sparse(BREAKOUT, "available_at"), "available_at", True),
        (_sparse(BREAKOUT & (CLOSE.shift(-1) > CLOSE), "available_at"), "available_at", False),
        (_sparse(BREAKOUT, "bar_end"), "available_at", False),
        (
            _sparse(BREAKOUT & (CLOSE.shift(-2) < CLOSE), "bar_end", "confirmed_at"),
            "confirmed_at",
            False,
        ),
    ],
    ids=["causal", "next_bar_filter", "bar_end_stamp", "early_turn"],
)
def test_registered_times_catch_rare_events(
    publish: Callable[[list[tuple[date, float, float, float]], str], DataAccess],
    compute: Compute,
    known_at: str,
    causal: bool,
    history: int,
) -> None:
    rng, close, rows = random.Random(history), 100.0, []
    for day in range(250):
        close *= 1 + rng.gauss(0, 0.03)
        rows.append((date(2020, 1, 1) + timedelta(days=day), close, close, close))
    data = {SERIES: publish(rows, SERIES).bars(SERIES, "1d")}
    assert compute(data).height >= 3
    times = example_times(data, history)
    if causal:
        assert_no_lookahead(compute, data, times, known_at)
    else:
        with pytest.raises(AssertionError):
            assert_no_lookahead(compute, data, times, known_at)


@pytest.mark.parametrize(
    ("kind", "values", "informative"),
    [
        ("event", [], False),
        ("event", [False] * 9, False),
        ("event", [True] * 2, False),
        ("event", [True] * 3, True),
        ("window", [None] * 9, False),
        ("window", [True] * 3, True),
        ("state", [True] * 9, False),
        ("state", [True, None], False),
        ("state", [True, False], True),
        ("score", [0.5] * 9, False),
        ("score", [0.5, 1.0], True),
        ("turn", [], False),
        ("turn", [None] * 3, True),
    ],
)
def test_example_output_must_be_informative(kind: str, values: list, informative: bool) -> None:
    output = pl.DataFrame({"value": values})
    if informative:
        assert_informative(output, kind)
    else:
        with pytest.raises(AssertionError, match="example"):
            assert_informative(output, kind)
