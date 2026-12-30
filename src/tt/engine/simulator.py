"""Simulate daily long/flat target weights using guarded outcome bars."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from math import isfinite

import polars as pl

from tt.access import DataAccess
from tt.config import Config
from tt.engine.fills import fill_indices, is_synthetic


@dataclass(frozen=True)
class Trade:
    decision_at: datetime
    fill_series: str
    fill_bar_end: datetime
    fill_price: float
    price_type: str
    weight_before: float
    weight_after: float
    traded: float  # Signed share of equity bought or sold, after price drift and before costs.
    cost_bps: float
    synthetic_fill: bool
    first_return: float | None


@dataclass(frozen=True)
class Simulation:
    trades: tuple[Trade, ...]
    unfilled: int
    curves: dict[int, pl.DataFrame]

    def total_return(self, multiple: int) -> float:
        return float(self.curves[multiple]["equity"][-1]) - 1.0


def _window_decisions(
    decisions: pl.DataFrame, start: datetime, until: datetime
) -> list[tuple[datetime, float]]:
    dtype = decisions.schema.get("decision_at")
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
        raise ValueError("decision_at must be a UTC datetime column")
    if decisions.schema.get("weight") != pl.Float64:
        raise ValueError("weight must be a Float64 column")
    times, weights = decisions["decision_at"], decisions["weight"]
    if times.null_count() or weights.null_count():
        raise ValueError("decision_at and weight cannot contain nulls")
    if times.n_unique() != len(times):
        raise ValueError("decision_at values must be unique")
    if not (weights.is_finite() & weights.is_between(0.0, 1.0)).all():
        raise ValueError("weight must be finite and between 0 and 1")

    ordered = decisions.select("decision_at", "weight").sort("decision_at")
    time = pl.col("decision_at")
    carry_in = ordered.filter(time <= start).tail(1)
    rows = [(start, carry_in.item(0, "weight"))] if carry_in.height else []
    rows.extend(ordered.filter((time > start) & (time < until)).iter_rows())
    return rows


def _equities(
    closes: list[float], fills: dict[int, Trade], cost_rate: float
) -> tuple[list[float], dict[int, float]]:
    cash = 1.0
    held_at_fill = 0.0
    fill_price = closes[0]
    points: list[float] = []
    traded: dict[int, float] = {}
    for index, price in enumerate(closes):
        # Anchor the held value to the last fill to preserve exact buy-and-hold returns.
        held = held_at_fill * (price / fill_price) if held_at_fill else 0.0
        equity = cash + held
        trade = fills.get(index)
        if trade is not None:
            target_value = trade.weight_after * equity
            traded[index] = (target_value - held) / equity
            equity -= cost_rate * abs(target_value - held)
            held_at_fill = trade.weight_after * equity
            cash = equity - held_at_fill
            fill_price = price
        points.append(equity)
    return points, traded


def simulate(
    access: DataAccess,
    config: Config,
    series_id: str,
    decisions: pl.DataFrame,
    start: datetime,
    until: datetime,
) -> Simulation:
    """Fill target changes in the requested window and value equity at each daily close."""
    for name, value in (("start", start), ("until", until)):
        if value.utcoffset() != timedelta() or value.tzname() != "UTC":
            raise ValueError(f"{name} must be a UTC datetime")
    if start >= until:
        raise ValueError("start must be earlier than until")

    instrument = config.instruments.get(series_id.partition(".")[0])
    series = instrument.series.get(series_id) if instrument is not None else None
    if series is None:
        raise ValueError(f"Unknown bar series: {series_id}")
    synthetic = is_synthetic(series)
    if series_id not in config.settings.costs_bps:
        raise ValueError(f"No simulation cost configured for {series_id}")
    cost_bps = config.settings.costs_bps[series_id]
    rows = _window_decisions(decisions, start, until)
    bars = access.outcome_bars(series_id, "1d", start, until).sort("bar_end")
    if bars.is_empty():
        raise ValueError(f"No outcome bars in the simulation window for {series_id}")
    bar_ends = bars["bar_end"].to_list()
    closes = bars["close"].to_list()
    if any(close is None or not isfinite(close) or close <= 0 for close in closes):
        raise ValueError(f"{series_id}: every close must be finite and above 0")
    delay = timedelta(minutes=config.settings.execution_delay_minutes)
    indices = fill_indices(bar_ends, [time for time, _ in rows], until, delay)

    targets_by_close: dict[int, tuple[datetime, float]] = {}
    unfilled_weight: float | None = None
    for index, (time, weight) in zip(indices, rows, strict=True):
        if index is None:
            unfilled_weight = weight
        else:
            targets_by_close[index] = (time, weight)

    target = 0.0
    fills: dict[int, Trade] = {}
    for index, (time, weight) in targets_by_close.items():
        if weight == target:
            continue
        price = closes[index]
        fills[index] = Trade(
            decision_at=time,
            fill_series=series_id,
            fill_bar_end=bar_ends[index],
            fill_price=price,
            price_type=series.price,
            weight_before=target,
            weight_after=weight,
            traded=0.0,  # Set below; the share is the same at every cost.
            cost_bps=cost_bps,
            synthetic_fill=synthetic,
            first_return=weight * (closes[index + 1] / price - 1.0)
            if index + 1 < len(closes)
            else None,
        )
        target = weight

    cost_rate = cost_bps / 10_000
    bar_times = bars.select("bar_end")
    curves: dict[int, pl.DataFrame] = {}
    for multiple in (0, *config.settings.cost_stress):
        equity, traded = _equities(closes, fills, multiple * cost_rate)
        curves[multiple] = bar_times.with_columns(pl.Series("equity", equity, dtype=pl.Float64))
        if multiple == 0:
            fills = {index: replace(fills[index], traded=share) for index, share in traded.items()}
    unfilled = int(unfilled_weight is not None and unfilled_weight != target)
    return Simulation(tuple(fills.values()), unfilled, curves)


def buy_and_hold(
    access: DataAccess, config: Config, series_id: str, start: datetime, until: datetime
) -> Simulation:
    """Buy at the first eligible close and hold through the end of the window."""
    decisions = pl.DataFrame(
        {"decision_at": [start], "weight": [1.0]},
        schema={"decision_at": pl.Datetime("us", "UTC"), "weight": pl.Float64},
    )
    return simulate(access, config, series_id, decisions, start, until)
