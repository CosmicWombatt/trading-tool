"""Mechanical signals based on DonAlt's market calls."""

from collections.abc import Mapping
from dataclasses import dataclass

import polars as pl

from tt.signals import SignalError, SignalSpec


@dataclass
class _RangeReclaim:
    spec: SignalSpec
    range_weeks: int
    reclaim_within_weeks: int

    def compute(self, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        # Curated bars of one series publish in bar-end order, including tied publication times.
        bars = data[self.spec.inputs[0]].sort("bar_end")
        events = [False] * bars.height
        targets: list[float | None] = [None] * bars.height
        invalidations: list[float | None] = [None] * bars.height
        if bars.height > self.range_weeks:
            levels = bars.select(
                "close",
                "low",
                prior_low=pl.col("low").rolling_min(self.range_weeks).shift(1),
                prior_high=pl.col("high").rolling_max(self.range_weeks).shift(1),
            )
            active: tuple[int, float, float] | None = None
            for i, (close, low, prior_low, prior_high) in enumerate(levels.iter_rows()):
                if prior_low is not None and close < prior_low:
                    active = (i + self.reclaim_within_weeks, prior_low, prior_high)
                elif active is not None:
                    deadline, range_low, range_high = active
                    if i > deadline:
                        active = None
                    elif close > range_low:
                        events[i] = True
                        targets[i] = range_high
                        invalidations[i] = low
                        active = None

        return bars.select("available_at").with_columns(
            pl.Series("value", events, dtype=pl.Boolean),
            pl.Series("range_high", targets, dtype=pl.Float64),
            pl.Series("reclaim_bar_low", invalidations, dtype=pl.Float64),
        )


def range_reclaim(
    params: Mapping[object, object], outcome_series: str, timeframe: str
) -> _RangeReclaim:
    if timeframe != "1w":
        raise SignalError("donalt.range_reclaim@1: timeframe must be 1w")
    if params.keys() != {"range_weeks", "reclaim_within_weeks"}:
        raise SignalError("donalt.range_reclaim@1: expected range_weeks and reclaim_within_weeks")

    range_weeks = params["range_weeks"]
    reclaim_within_weeks = params["reclaim_within_weeks"]
    if type(range_weeks) is not int or range_weeks < 1:
        raise SignalError("donalt.range_reclaim@1: range_weeks must be a positive integer")
    if type(reclaim_within_weeks) is not int or reclaim_within_weeks < 1:
        raise SignalError("donalt.range_reclaim@1: reclaim_within_weeks must be a positive integer")

    spec = SignalSpec(
        name="donalt.range_reclaim",
        version="1",
        inputs=[outcome_series],
        timeframe=timeframe,
        params=dict(params),
        kind="event",
        source_note="A mechanical approximation of DonAlt's level-reclaim calls.",
    )
    return _RangeReclaim(spec, range_weeks, reclaim_within_weeks)
