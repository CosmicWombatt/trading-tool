from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from random import Random
from typing import TypedDict

import polars as pl
import pytest

import tt.playbooks  # noqa: F401
from tt.config import Config
from tt.detect import DETECTORS
from tt.signals import SIGNALS, compute_signal

from .lookahead import assert_informative, assert_no_lookahead, example_times


@dataclass(frozen=True)
class SignalExample:
    params: Mapping[object, object]
    outcome_series: str
    timeframe: str
    data: dict[str, pl.DataFrame]


@dataclass(frozen=True)
class DetectorExample:
    bars: pl.DataFrame
    direction: str


class Examples(TypedDict):
    signals: dict[str, list[SignalExample]]
    detectors: dict[str, list[DetectorExample]]


def _random_walk(seed: int, count: int, step: timedelta) -> pl.DataFrame:
    rng = Random(seed)
    first = datetime(2010, 1, 4, tzinfo=UTC)
    close = 100.0
    rows = []
    for i in range(count):
        start = first + i * step
        end = start + step
        close *= 1 + rng.uniform(-0.1, 0.1)
        rows.append(
            {
                "bar_start": start,
                "bar_end": end,
                "label_date": start.date(),
                "available_at": end + timedelta(minutes=15),
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
            }
        )
    return pl.DataFrame(rows)


@pytest.fixture
def examples(config: Config) -> Examples:
    # Supply input frames in the order returned by load_inputs. Give one example for each set of
    # parameters that changes which bars are used, and every supported detector direction.
    series = "BTC.spot.bitstamp"
    weekly = _random_walk(config.settings.seed, 256, timedelta(weeks=1))
    daily = _random_walk(config.settings.seed, 1024, timedelta(days=1))
    return {
        "signals": {
            "donalt.range_reclaim@1": [
                SignalExample(
                    {"range_weeks": range_weeks, "reclaim_within_weeks": 8},
                    series,
                    "1w",
                    {series: weekly},
                )
                for range_weeks in (6, 8)
            ],
            "camel.cycle_low_window@1": [
                SignalExample(
                    {
                        "lower_percentile": lower,
                        "upper_percentile": upper,
                        "min_past_cycles": 10,
                        "max_window_bar": 90,
                    },
                    series,
                    "1d",
                    {series: daily},
                )
                for lower, upper in ((25, 75), (15, 85))
            ],
        },
        # The cycle-low detector only defines the low direction.
        "detectors": {"cycle.low_15d@1": [DetectorExample(daily, "low")]},
    }


def test_all_registrations_have_examples(examples: Examples) -> None:
    assert set(SIGNALS) == {"donalt.range_reclaim@1", "camel.cycle_low_window@1"}
    assert set(DETECTORS) == {"cycle.low_15d@1"}
    missing_signals = sorted(name for name in SIGNALS if not examples["signals"].get(name))
    missing_detectors = sorted(name for name in DETECTORS if not examples["detectors"].get(name))
    assert not (missing_signals or missing_detectors), (
        f"Missing look-ahead examples for signals {missing_signals} "
        f"or detectors {missing_detectors}"
    )


@pytest.mark.parametrize("name", sorted(SIGNALS))
def test_registered_signal_is_causal(name: str, config: Config, examples: Examples) -> None:
    factory = SIGNALS[name]
    for example in examples["signals"][name]:
        signal = factory(example.params, example.outcome_series, example.timeframe)
        assert example.data.keys() == set(signal.spec.inputs)

        def compute(
            data: Mapping[str, pl.DataFrame], example: SignalExample = example
        ) -> pl.DataFrame:
            fresh = factory(example.params, example.outcome_series, example.timeframe)
            return compute_signal(fresh, data)

        assert_informative(compute(example.data), signal.spec.kind)
        times = example_times(example.data, config.settings.seed)
        assert_no_lookahead(compute, example.data, times, "available_at")


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_registered_detector_is_causal(name: str, config: Config, examples: Examples) -> None:
    detector = DETECTORS[name]
    for example in examples["detectors"][name]:
        data = {"bars": example.bars}

        def compute(
            inputs: Mapping[str, pl.DataFrame], direction: str = example.direction
        ) -> pl.DataFrame:
            return detector(inputs["bars"], direction)

        assert_informative(compute(data), "turn")
        times = example_times(data, config.settings.seed)
        assert_no_lookahead(compute, data, times, "confirmed_at")
