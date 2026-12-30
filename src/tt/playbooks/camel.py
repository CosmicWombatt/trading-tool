"""Prospective cycle-low windows based on confirmed cycle lengths."""

from bisect import insort
from collections.abc import Mapping
from dataclasses import dataclass

import polars as pl

from tt.detect.cycle import CONFIRMATION_BARS, cycle_low_15d
from tt.signals import SignalError, SignalSpec

_PARAMETERS = ("lower_percentile", "upper_percentile", "min_past_cycles", "max_window_bar")


def _percentile_hundredths(lengths: list[int], percentile: int) -> int:
    index, fraction = divmod((len(lengths) - 1) * percentile, 100)
    value = lengths[index] * (100 - fraction)
    if fraction:
        value += lengths[index + 1] * fraction
    return value


@dataclass
class _CycleLowWindow:
    spec: SignalSpec
    lower_percentile: int
    upper_percentile: int
    min_past_cycles: int
    max_window_bar: int

    def compute(self, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        bars = data[self.spec.inputs[0]]
        turns = cycle_low_15d(bars, "low")
        bar_ends = bars["bar_end"].sort()
        low_positions = bar_ends.search_sorted(turns["bar_end"])
        cycle_lengths: list[int] = low_positions.diff().drop_nulls().to_list()

        past_lengths: list[int] = []
        window_from: list[int] = []
        window_to: list[int] = []
        for length in cycle_lengths:
            insort(past_lengths, length)
            if len(past_lengths) < self.min_past_cycles:
                continue

            # Round outward, then count bars from confirmation instead of the low itself.
            lower = _percentile_hundredths(past_lengths, self.lower_percentile) // 100
            upper = (_percentile_hundredths(past_lengths, self.upper_percentile) + 99) // 100
            window_from.append(min(lower - CONFIRMATION_BARS, self.max_window_bar))
            window_to.append(min(upper - CONFIRMATION_BARS, self.max_window_bar))

        return (
            turns.select(available_at="confirmed_at")
            .tail(len(window_from))
            .with_columns(
                value=pl.lit(True),
                window_from=pl.Series(window_from, dtype=pl.Int64),
                window_to=pl.Series(window_to, dtype=pl.Int64),
            )
        )


def cycle_low_window(
    params: Mapping[object, object], outcome_series: str, timeframe: str
) -> _CycleLowWindow:
    if timeframe != "1d":
        raise SignalError("camel.cycle_low_window@1: timeframe must be 1d")
    if params.keys() != set(_PARAMETERS):
        raise SignalError(f"camel.cycle_low_window@1: expected {', '.join(_PARAMETERS)}")

    values: dict[str, int] = {}
    for name in _PARAMETERS:
        value = params[name]
        if type(value) is not int or value < 1:
            raise SignalError(f"camel.cycle_low_window@1: {name} must be a positive integer")
        values[name] = value
    lower = values["lower_percentile"]
    upper = values["upper_percentile"]
    if not lower < upper < 100:
        raise SignalError(
            "camel.cycle_low_window@1: require lower_percentile < upper_percentile < 100"
        )

    spec = SignalSpec(
        name="camel.cycle_low_window",
        version="1",
        inputs=[outcome_series],
        timeframe=timeframe,
        params=dict(params),
        kind="window",
        source_note="A mechanical approximation of Camel Finance's cycle-low windows.",
    )
    return _CycleLowWindow(spec, lower, upper, values["min_past_cycles"], values["max_window_bar"])
