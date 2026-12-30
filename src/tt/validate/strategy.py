"""Compare simulated net returns with buy-and-hold and constant exposure."""

from datetime import datetime, timedelta
from math import isfinite, nan, sqrt

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tt.access import DataAccess
from tt.config import Config
from tt.engine.fills import fill_indices
from tt.engine.simulator import Trade, _window_decisions, buy_and_hold, simulate
from tt.registry.families import Family
from tt.validate.families import ComparatorError, draw_count, outcome_series
from tt.validate.result import Comparison, no_cases
from tt.validate.stats import block_length, stationary_bootstrap

type _Daily = NDArray[np.float64]


def _daily_returns(curve: pl.DataFrame) -> _Daily:
    equity = curve["equity"].to_numpy()
    return equity / np.concatenate(([1.0], equity[:-1])) - 1.0


def _price_and_exposure(
    bars: pl.DataFrame, trades: tuple[Trade, ...]
) -> tuple[_Daily, _Daily, NDArray[np.bool_]]:
    prices = bars["close"].to_numpy()
    ratios = np.ones(len(prices))
    ratios[1:] = prices[1:] / prices[:-1]
    has_price_return = np.ones(len(prices), dtype=bool)
    has_price_return[0] = False
    fills = {trade.fill_bar_end: trade.weight_after for trade in trades}

    exposure = np.empty(len(prices))
    held = 0.0
    for day, (close, ratio) in enumerate(zip(bars["bar_end"], ratios, strict=True)):
        exposure[day] = held
        if close in fills:
            held = fills[close]
        else:
            marked = held * ratio
            held = marked / (1.0 - held + marked)
    return ratios - 1.0, exposure, has_price_return


def _average_exposure(exposure: _Daily, has_price_return: NDArray[np.bool_]) -> float:
    eligible = exposure[has_price_return]
    # With no price moves, the constant-exposure path is flat at any weight.
    return float(eligible.mean()) if eligible.size else 0.0


def _drawdown(returns: _Daily) -> float:
    equity = np.cumprod(1.0 + returns)
    peaks = np.maximum(1.0, np.maximum.accumulate(equity))
    return float(np.max(1.0 - equity / peaks))


def _sharpe(returns: _Daily, annualization: float) -> float:
    if np.ptp(returns) == 0:
        return nan
    return float(returns.mean() / returns.std(ddof=1) * annualization)


def compare_strategy(
    access: DataAccess,
    config: Config,
    family: Family,
    weights: pl.DataFrame,
    start: datetime,
    until: datetime,
    seed: int,
) -> tuple[Comparison, tuple[Trade, ...]]:
    """Evaluate one strategy on the same daily fill series and window as buy-and-hold."""
    if family.instrument == "ASX200":
        raise ComparatorError(f"{family.id}: ASX200 strategies require dividends and currency")
    series = outcome_series(config, family, "strategy")
    draws = draw_count(family)
    kind = family.outcome.get("kind")
    if kind not in ("sharpe_difference", "drawdown_difference"):
        raise ComparatorError(f"{family.id}: unknown strategy outcome kind {kind!r}")

    decisions = weights.select(
        pl.col("available_at").alias("decision_at"), pl.col("value").alias("weight")
    )
    first = decisions["decision_at"].min()
    if first is not None and (not isinstance(first, datetime) or first.tzname() != "UTC"):
        raise ComparatorError("available_at must be a UTC datetime column")
    if first is None or first >= until:
        # Apply the outcome-window guard even when there is nothing to simulate.
        access.outcome_bars(series.id, "1d", start, until)
        return no_cases({"used": 0, "unfilled": 0}), ()

    start = max(start, first)
    bars = access.outcome_bars(series.id, "1d", start, until).sort("bar_end")
    if bars.is_empty():
        rows = _window_decisions(decisions, start, until)
        delay = timedelta(minutes=config.settings.execution_delay_minutes)
        fill_indices([], [decision for decision, _ in rows], until, delay)
        return no_cases({"used": 0, "unfilled": int(bool(rows and rows[-1][1]))}), ()

    strategy = simulate(access, config, series.id, decisions, start, until)
    counts = {"used": len(strategy.trades), "unfilled": strategy.unfilled}
    if not strategy.trades:
        return no_cases(counts), ()

    hold = buy_and_hold(access, config, series.id, start, until)
    price, exposure, has_price_return = _price_and_exposure(bars, strategy.trades)
    average = _average_exposure(exposure, has_price_return)
    constant = average * price
    constant_drawdown = _drawdown(constant)
    annualization = sqrt(365 if series.calendar == "24x7" else 252)

    def sharpe_difference(net: _Daily, baseline: _Daily) -> float:
        return _sharpe(net, annualization) - _sharpe(baseline, annualization)

    def drawdown_difference(
        net: _Daily, price: _Daily, exposure: _Daily, has_price_return: _Daily
    ) -> float:
        average = _average_exposure(exposure, has_price_return.astype(bool))
        return _drawdown(average * price) - _drawdown(net)

    net = _daily_returns(strategy.curves[1])
    baseline = _daily_returns(hold.curves[1])
    sharpe = _sharpe(net, annualization)
    hold_sharpe = _sharpe(baseline, annualization)
    drawdown = _drawdown(net)
    hold_drawdown = _drawdown(baseline)
    details = {
        "drawdown": drawdown,
        "constant_exposure_drawdown": constant_drawdown,
        "buy_and_hold_drawdown": hold_drawdown,
        "total_return": strategy.total_return(1),
        "buy_and_hold_total_return": hold.total_return(1),
        "average_exposure": average,
    }
    if isfinite(sharpe):
        centred = net - net.mean()
        # Scale before taking powers so the biased central moments stay well-conditioned.
        centred /= np.max(np.abs(centred))
        standardised = centred / sqrt(float(np.mean(centred**2)))
        details.update(
            sharpe=sharpe,
            sharpe_daily=sharpe / annualization,
            return_skewness=float(np.mean(standardised**3)),
            return_kurtosis=float(np.mean(standardised**4)),
            return_days=len(net),
        )
    if isfinite(hold_sharpe):
        details["buy_and_hold_sharpe"] = hold_sharpe

    rng = np.random.default_rng(seed)
    if kind == "sharpe_difference":
        if not (isfinite(sharpe) and isfinite(hold_sharpe)):
            raise ComparatorError(f"{family.id}: Sharpe requires variation in both return series")
        estimate = stationary_bootstrap(
            (net, baseline), sharpe_difference, draws, block_length(net - baseline, 20), rng
        )
    else:
        details["effect_vs_buy_and_hold"] = hold_drawdown - drawdown
        # Keep the first net return for its trading cost. The mask excludes its
        # placeholder price return and exposure from the resampled average.
        estimate = stationary_bootstrap(
            (net, price, exposure, has_price_return),
            drawdown_difference,
            draws,
            block_length(net - constant, 20),
            rng,
            centre_on_resampled_mean=True,
        )

    for multiple in config.settings.cost_stress:
        if multiple == 1:
            continue
        stressed_net = _daily_returns(strategy.curves[multiple])
        if kind == "sharpe_difference":
            stressed_hold = _daily_returns(hold.curves[multiple])
            effect = sharpe_difference(stressed_net, stressed_hold)
            if not isfinite(effect):
                raise ComparatorError(f"{family.id}: Sharpe is undefined at {multiple}x costs")
        else:
            effect = constant_drawdown - _drawdown(stressed_net)
        details[f"effect_{multiple}x"] = effect

    return (
        Comparison(
            estimate.effect,
            estimate.ci_low,
            estimate.ci_high,
            estimate.p_value,
            len(strategy.trades) // 2,
            counts,
            details,
        ),
        strategy.trades,
    )
