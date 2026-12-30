"""Seeded price paths and temporary curated snapshots for the synthetic suite."""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from numpy.random import Generator, SeedSequence
from numpy.typing import NDArray
from signals.lookahead import assert_no_lookahead, example_times

from tt.access import DataAccess
from tt.config import Config, load_config
from tt.registry.families import Family
from tt.store.curate import BARS_SCHEMA

from .suite import SEED

SERIES = "BTC.spot.bitstamp"
START = datetime(2013, 1, 1, tzinfo=UTC)
DEV_UNTIL = datetime(2022, 1, 1, tzinfo=UTC)
FORWARD_START = datetime(2026, 1, 1, tzinfo=UTC)
FORWARD_END = datetime(2034, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
LAG = timedelta(minutes=5)
DRIFT = 0.0008
INITIAL_CLOSE = 100.0

type Prices = NDArray[np.float64]
type Indices = NDArray[np.intp]


@cache
def config() -> Config:
    return load_config(Path(__file__).resolve().parents[2])


def rng(index: int, simulation: int, stream: int = 1) -> Generator:
    # Stream zero (the three-word seed alone) belongs to the comparator.
    return np.random.default_rng(SeedSequence([SEED, index, simulation, stream]))


def family(
    index: int,
    name: str,
    claim_type: str,
    timeframe: str,
    comparator: str,
    **outcome: object,
) -> Family:
    return Family(
        id=f"F{index:04d}",
        question=name,
        claim_type=claim_type,
        instrument="BTC",
        timeframe=timeframe,
        signal="synthetic@1",
        variants=(),
        outcome={"series": SERIES, **outcome},
        comparator={
            "kind": comparator,
            "draws": 199,
            **(
                {"match_on": ["trend_state", "vol_tercile"]}
                if comparator in ("matched_random_events", "matched_random_starts")
                else {}
            ),
        },
        minimum_worthwhile_effect=0.01,
        evidence_required={
            "q_value_max": 0.10,
            "effect_ci_excludes": 0,
            "min_independent_events": 10,
        },
        registered_at=date(2026, 12, 30),
    )


def garch(
    index: int, simulation: int, days: int, *, driftless: bool = False, falls_raise: bool = False
) -> Prices:
    innovations = rng(index, simulation, 2).standard_t(6, days) * np.sqrt(4 / 6)
    returns = np.empty(days)
    variance = 0.03 / (1 - 0.10 - 0.87)
    for i, innovation in enumerate(innovations):
        shock = np.sqrt(variance) * innovation
        # Apply the specified conditional variance correction in log-return units.
        drift = -0.5 * 0.035**2 * variance if driftless else DRIFT
        returns[i] = drift + 0.035 * shock
        # The average reaction stays 0.10; with falls_raise, falls cause nearly all of it.
        reaction = 0.10 if not falls_raise else 0.18 if shock < 0 else 0.02
        variance = 0.03 + reaction * shock**2 + 0.87 * variance
    return returns


def daily_bars(log_returns: Prices, index: int, simulation: int) -> pl.DataFrame:
    close = INITIAL_CLOSE * np.exp(log_returns.cumsum())
    previous = np.r_[INITIAL_CLOSE, close[:-1]]
    high_pad, low_pad = np.abs(rng(index, simulation, 3).normal(0, 0.01, (2, len(close))))
    starts = pl.datetime_range(START, START + len(close) * DAY, "1d", closed="left", eager=True)
    return (
        pl.DataFrame(
            {
                "bar_start": starts,
                "open": previous,
                "close": close,
                "high": np.maximum(previous, close) * (1 + high_pad),
                "low": np.minimum(previous, close) * (1 - low_pad),
            }
        )
        .with_columns(
            series_id=pl.lit(SERIES),
            timeframe=pl.lit("1d"),
            bar_end=pl.col("bar_start") + DAY,
            label_date=pl.col("bar_start").dt.date(),
            available_at=pl.col("bar_start") + DAY + LAG,
            quality=pl.lit("ok"),
            volume=pl.lit(1.0),
        )
        .select(BARS_SCHEMA.names())
        .cast(BARS_SCHEMA)
    )


def fold(daily: pl.DataFrame, timeframe: str) -> pl.DataFrame:
    """Keep complete calendar periods, as in the validation publish fixture."""
    period = "1mo" if timeframe == "1M" else timeframe
    return (
        daily.group_by(label=pl.col("label_date").dt.truncate(period), maintain_order=True)
        .agg(
            pl.len().alias("count"),
            pl.col("bar_start", "open").first(),
            pl.col("bar_end", "close", "available_at").last(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("volume").sum(),
        )
        .filter(pl.col("count") == (7 if timeframe == "1w" else pl.col("label").dt.days_in_month()))
        .with_columns(
            series_id=pl.lit(SERIES),
            timeframe=pl.lit(timeframe),
            label_date=pl.col("label"),
            quality=pl.lit("ok"),
        )
        .select(BARS_SCHEMA.names())
        .cast(BARS_SCHEMA)
    )


def publish(
    root: Path,
    snapshot_id: str,
    bars: pl.DataFrame,
    *,
    mode: str = "dev",
    observations: pl.DataFrame | None = None,
) -> DataAccess:
    snapshot = root / "curated" / "snapshots" / snapshot_id
    snapshot.mkdir(parents=True)
    (snapshot / "quality.json").write_text('{"issues":[],"cross_checks":[]}', encoding="utf-8")
    bars.write_parquet(snapshot / "bars.parquet", compression="lz4")
    if observations is not None:
        observations.write_parquet(snapshot / "observations.parquet", compression="lz4")
    return DataAccess(mode, root, snapshot_id)


def market_snapshot(
    root: Path,
    snapshot_id: str,
    log_returns: Prices,
    index: int,
    simulation: int,
    *frames: str,
    mode: str = "dev",
) -> DataAccess:
    daily = daily_bars(log_returns, index, simulation)
    return publish(
        root, snapshot_id, pl.concat([daily, *(fold(daily, frame) for frame in frames)]), mode=mode
    )


def add_after(returns: Prices, begins: Indices, amount: float, duration: int) -> Prices:
    """Add a log drift to each daily bar in every designated interval."""
    planted = returns.copy()
    for first in begins:
        planted[first : first + duration] += amount
    return planted


def above_mean(bars: pl.DataFrame, periods: int) -> pl.DataFrame:
    close = pl.col("close")
    return bars.select("available_at", value=close > close.rolling_mean(periods))


def check_prefixes(
    compute: Callable[[dict[str, pl.DataFrame]], pl.DataFrame],
    inputs: dict[str, pl.DataFrame],
    known_at: str = "available_at",
) -> None:
    assert_no_lookahead(compute, inputs, example_times(inputs, SEED), known_at)
