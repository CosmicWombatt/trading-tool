from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

import polars as pl
import pytest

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


# Supply input frames in the order returned by load_inputs. Give one example for each set of
# parameters that changes which bars are used, and both directions for a detector.
EXAMPLES: Examples = {"signals": {}, "detectors": {}}


def test_all_registrations_have_examples() -> None:
    missing_signals = sorted(name for name in SIGNALS if not EXAMPLES["signals"].get(name))
    missing_detectors = sorted(name for name in DETECTORS if not EXAMPLES["detectors"].get(name))
    assert not (missing_signals or missing_detectors), (
        f"Missing look-ahead examples for signals {missing_signals} "
        f"or detectors {missing_detectors}"
    )


@pytest.mark.parametrize("name", sorted(SIGNALS))
def test_registered_signal_is_causal(name: str, config: Config) -> None:
    factory = SIGNALS[name]
    for example in EXAMPLES["signals"][name]:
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
def test_registered_detector_is_causal(name: str, config: Config) -> None:
    detector = DETECTORS[name]
    for example in EXAMPLES["detectors"][name]:
        data = {"bars": example.bars}

        def compute(
            inputs: Mapping[str, pl.DataFrame], direction: str = example.direction
        ) -> pl.DataFrame:
            return detector(inputs["bars"], direction)

        assert_informative(compute(data), "turn")
        times = example_times(data, config.settings.seed)
        assert_no_lookahead(compute, data, times, "confirmed_at")
