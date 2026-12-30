"""Price histories a signal cannot predict, on the original bar calendar."""

from collections.abc import Iterator

import numpy as np
import polars as pl
from arch.bootstrap import StationaryBootstrap
from numpy.random import Generator
from numpy.typing import NDArray

from tt.validate.families import ComparatorError

_OHLC = ("open", "high", "low", "close")

type _Prices = NDArray[np.float64]
type _Indices = NDArray[np.intp]
type _Flips = NDArray[np.bool_]


class DailyResampler:
    """Chain redrawn daily price ratios from the last close known before the window."""

    def __init__(self, daily: pl.DataFrame, prior_close: float | None) -> None:
        prices = daily.select(_OHLC).to_numpy()
        if not np.all(np.isfinite(prices) & (prices > 0)):
            raise ComparatorError("daily OHLC must be finite and above 0 for resampling")
        if prior_close is not None and (not np.isfinite(prior_close) or prior_close <= 0):
            raise ComparatorError("prior daily close must be finite and above 0 for resampling")
        if prior_close is None:
            self._fixed = prices[:1]
            self._anchor = prices[0, 3] if len(prices) else 1.0
            self._ratios = prices[1:] / prices[:-1, 3, None]
        else:
            self._fixed = prices[:0]
            self._anchor = prior_close
            previous = np.r_[prior_close, prices[:, 3]][:-1]
            self._ratios = prices / previous[:, None]
        # A mirrored high comes from the low, and the other way round.
        average = np.log(self._ratios[:, 3]).mean() if len(self._ratios) else 0.0
        self._mirrored = np.exp(2 * average) / self._ratios[:, [0, 2, 1, 3]]

    def indices(self, draws: int, rng: Generator, mean_block: float) -> Iterator[_Indices]:
        """Draw days in blocks with the given mean length."""
        n = len(self._ratios)
        indices = np.arange(n)
        if not n:
            for _ in range(draws):
                yield indices
            return
        # arch accepts fractional mean block lengths.
        block = max(1.0, min(mean_block, n / 5))
        bootstrap = StationaryBootstrap(block, indices, seed=rng)  # pyright: ignore[reportArgumentType]
        for (sample,), _ in bootstrap.bootstrap(draws):
            yield np.asarray(sample, dtype=np.intp)

    def _chain(self, close_ratios: _Prices) -> _Prices:
        chain = np.empty(len(close_ratios) + 1)
        chain[0] = self._anchor
        chain[1:] = close_ratios
        return np.cumprod(chain, out=chain)

    def closes(self, indices: _Indices) -> _Prices:
        """Return one close for each original day in the outcome window."""
        if not len(indices):
            return self._fixed[:, 3]
        chain = self._chain(self._ratios[indices, 3])
        return chain[1 - len(self._fixed) :]

    def flips(self, draws: int, rng: Generator) -> Iterator[_Flips]:
        """Choose at random which days move the other way."""
        for _ in range(draws):
            yield rng.random(len(self._ratios)) < 0.5

    def flipped(self, flip: _Flips) -> _Prices:
        """Return OHLC prices with the chosen days mirrored around the average daily move.

        Each day keeps the size of its move, so spells of high volatility stay where they were.
        """
        ratios = np.where(flip[:, None], self._mirrored, self._ratios)
        chain = self._chain(ratios[:, 3])
        rebuilt = np.empty((len(self._fixed) + len(flip), len(_OHLC)))
        rebuilt[: len(self._fixed)] = self._fixed
        rebuilt[len(self._fixed) :, :3] = chain[:-1, None] * ratios[:, :3]
        rebuilt[len(self._fixed) :, 3] = chain[1:]
        return rebuilt


class FamilyResampler:
    """Precompute which daily bars build each family bar touched by the outcome window."""

    def __init__(self, family: pl.DataFrame, history: pl.DataFrame, window: pl.DataFrame) -> None:
        self.real_bars = family.with_columns(
            pl.lit(None, dtype=family.schema["volume"]).alias("volume")
        )
        self._columns = [family.get_column_index(column) for column in _OHLC]
        self._real_prices = family.select(_OHLC).to_numpy()
        self._history = history.select(_OHLC).to_numpy()
        daily_starts = np.concatenate(
            (history["bar_start"].to_numpy(), window["bar_start"].to_numpy())
        )
        daily_ends = np.concatenate((history["bar_end"].to_numpy(), window["bar_end"].to_numpy()))
        if np.any(daily_starts[1:] <= daily_starts[:-1]) or np.any(
            daily_ends[1:] <= daily_ends[:-1]
        ):
            raise ComparatorError("daily bars must be ordered and unique for resampling")
        first = np.searchsorted(daily_starts, family["bar_start"].to_numpy(), side="left")
        stop = np.searchsorted(daily_ends, family["bar_end"].to_numpy(), side="right")
        in_window = slice(0, 0)
        if window.height:
            window_start = daily_starts[history.height]
            in_window = np.asarray(family["bar_end"].to_numpy() > window_start)
        if np.any(first[in_window] >= stop[in_window]):
            raise ComparatorError("a family bar in the window has no daily bars")
        self._rows = np.flatnonzero((first < stop) & (stop > history.height))
        self._first = first[self._rows]
        self._last = stop[self._rows] - 1
        lengths = self._last - self._first + 1
        self._offsets = np.cumsum(lengths) - lengths
        self._members = (
            np.concatenate(
                [np.arange(a, b + 1) for a, b in zip(self._first, self._last, strict=True)]
            )
            if self._rows.size
            else np.empty(0, dtype=np.intp)
        )
        real_window = window.select(_OHLC).to_numpy()
        if not np.allclose(
            self._aggregate(real_window), self._real_prices[self._rows], rtol=1e-12, atol=0
        ):
            raise ComparatorError("family OHLC does not match its daily bars")

    def _aggregate(self, window: _Prices) -> _Prices:
        daily = np.concatenate((self._history, window)) if len(self._history) else window
        highs = np.maximum.reduceat(daily[self._members, 1], self._offsets)
        lows = np.minimum.reduceat(daily[self._members, 2], self._offsets)
        return np.column_stack((daily[self._first, 0], highs, lows, daily[self._last, 3]))

    def bars(self, window: _Prices) -> pl.DataFrame:
        """Replace only the OHLC of affected family bars and leave their metadata in place."""
        prices = self._real_prices.copy()
        prices[self._rows] = self._aggregate(window)
        frame = self.real_bars.clone()
        for number, (position, column) in enumerate(zip(self._columns, _OHLC, strict=True)):
            frame.replace_column(position, pl.Series(column, prices[:, number]))
        return frame
