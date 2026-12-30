"""As-of trend and volatility states for matched comparisons."""

from bisect import bisect_right
from collections.abc import Sequence
from datetime import datetime

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tt.access import DataAccess
from tt.validate.outcomes import _ordered_times, _price_column

_TREND_DAYS = 200
_VOL_DAYS = 60
_MIN_VOLS = 250


def match_states(
    access: DataAccess, series_id: str, decisions: Sequence[datetime]
) -> list[tuple[str, str] | None]:
    """Label each decision using only the daily history available at that time."""
    bars = access.bars(series_id, "1d")
    _ordered_times(bars, "bar_end")
    available_at = _ordered_times(bars, "available_at")
    closes = _price_column(bars, "close")
    if len(closes) < _VOL_DAYS + _MIN_VOLS:
        return [None] * len(decisions)

    log_returns = np.diff(np.log(closes))
    windows = sliding_window_view(log_returns, _VOL_DAYS)
    # Each window uses its own mean and variance so identical windows stay tied.
    volatility = windows.std(axis=1, ddof=1)

    states: list[tuple[str, str] | None] = []
    for decision in decisions:
        last = bisect_right(available_at, decision) - 1
        n = last - _VOL_DAYS + 1
        if n < _MIN_VOLS:
            states.append(None)
            continue

        recent = closes[last - _TREND_DAYS + 1 : last + 1]
        # Center on the latest close so a window averaging exactly that close stays a tie.
        difference = np.sum(recent - closes[last])
        trend = "up" if difference < 0 else "down"
        count = int(np.count_nonzero(volatility[:n] <= volatility[n - 1]))
        if 3 * count <= n:
            tercile = "low"
        elif 3 * count > 2 * n:
            tercile = "high"
        else:
            tercile = "mid"
        states.append((trend, tercile))
    return states
