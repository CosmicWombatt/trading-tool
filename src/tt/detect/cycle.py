"""Frozen daily cycle-low detector."""

import polars as pl

from tt.detect import DetectorError

CONFIRMATION_BARS = 15


def cycle_low_15d(bars: pl.DataFrame, direction: str) -> pl.DataFrame:
    """Return lows confirmed once all 15 following bars are available."""
    if direction != "low":
        raise DetectorError("cycle.low_15d@1: direction must be low")

    low = pl.col("low")
    rolling_low = low.rolling_min(CONFIRMATION_BARS)
    # Curated daily bars publish in bar-end order, so the last right-hand bar confirms the turn.
    return (
        bars.sort("bar_end")
        .select(
            "bar_end",
            confirmed_at=pl.col("available_at").shift(-CONFIRMATION_BARS),
            is_low=(low < rolling_low.shift(1)) & (low <= rolling_low.shift(-CONFIRMATION_BARS)),
        )
        .filter("is_low")
        .select("bar_end", "confirmed_at")
    )
