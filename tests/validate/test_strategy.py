from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from math import sqrt
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from arch.bootstrap import optimal_block_length
from numpy.typing import NDArray
from scipy.stats import kurtosis, skew

from tt.access import DataAccess, HoldoutError
from tt.config import Config, load_config
from tt.engine.fills import FillError
from tt.registry.families import Family
from tt.validate.families import ComparatorError
from tt.validate.stats import stationary_bootstrap
from tt.validate.strategy import compare_strategy

type DailyRow = tuple[date, float, float, float]
type Publish = Callable[[Sequence[DailyRow], str], DataAccess]

BTC = "BTC.spot.bitstamp"
GLD = "XAU.tradable.GLD"
STW = "ASX200.tradable.STW"
DRAWDOWN = "drawdown_difference"
SHARPE = "sharpe_difference"
START = datetime(2020, 7, 6, tzinfo=UTC)
DAY = timedelta(days=1)
SEED = 42


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(Path(__file__).parents[2])


def _family(kind: str = DRAWDOWN, series: str = BTC) -> Family:
    return Family(
        "F0001",
        "Test strategy",
        "strategy",
        series.partition(".")[0],
        "1d",
        "weights@1",
        (),
        {"kind": kind, "series": series},
        {"kind": "buy_and_hold", "draws": 1000},
        0.01,
        {"min_independent_events": 1},
        START.date(),
    )


def _cost(
    config: Config, bps: float, series: str = BTC, multiples: tuple[int, ...] = (1, 2, 3)
) -> Config:
    return replace(
        config,
        settings=replace(
            config.settings,
            costs_bps={**config.settings.costs_bps, series: bps},
            cost_stress=multiples,
        ),
    )


def _prices(publish: Publish, prices: Iterable[float], series: str = BTC) -> DataAccess:
    return publish(
        [((START + day * DAY).date(), price, price, price) for day, price in enumerate(prices)],
        series,
    )


def _weights(decisions: Iterable[tuple[float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(START + day * DAY, weight) for day, weight in decisions],
        schema={"available_at": pl.Datetime("us", "UTC"), "value": pl.Float64},
        orient="row",
    )


@pytest.mark.parametrize(
    ("bps", "drawdown", "buy_and_hold_drawdown"), [(0, 0.10, 0.19), (100, 0.11791, 0.1981)]
)
def test_drawdown_by_hand(
    publish: Publish, config: Config, bps: float, drawdown: float, buy_and_hold_drawdown: float
) -> None:
    access = _prices(publish, [100, 90, 81])
    result, trades = compare_strategy(
        access,
        _cost(config, bps),
        _family(),
        _weights([(0, 1), (1, 0)]),
        START,
        START + 3 * DAY,
        SEED,
    )

    assert result.effect == pytest.approx(0.0975 - drawdown)
    assert result.details["effect_vs_buy_and_hold"] == pytest.approx(
        buy_and_hold_drawdown - drawdown
    )
    assert result.details["drawdown"] == pytest.approx(drawdown)
    assert result.details["buy_and_hold_drawdown"] == pytest.approx(buy_and_hold_drawdown)
    assert result.details["constant_exposure_drawdown"] == pytest.approx(0.0975)
    assert result.details["average_exposure"] == pytest.approx(0.5)
    assert result.details["total_return"] == pytest.approx(-drawdown)
    assert result.details["buy_and_hold_total_return"] == pytest.approx(-buy_and_hold_drawdown)
    assert result.n_independent == 1
    assert result.counts == {"used": 2, "unfilled": 0}
    assert [trade.fill_bar_end for trade in trades] == [START + DAY, START + 2 * DAY]


@pytest.mark.parametrize("kind", [SHARPE, DRAWDOWN])
def test_always_long(publish: Publish, config: Config, kind: str) -> None:
    result, _ = compare_strategy(
        _prices(publish, [100, 90, 85]),
        _cost(config, 100),
        _family(kind),
        _weights([(0, 1)]),
        START,
        START + 3 * DAY,
        SEED,
    )

    assert result.details["average_exposure"] == pytest.approx(1)
    assert result.details["sharpe"] == result.details["buy_and_hold_sharpe"]
    assert result.details["drawdown"] == result.details["buy_and_hold_drawdown"]
    cost_drag = (1 - 0.99) * 85 / 100
    if kind == SHARPE:
        assert result.effect == 0
    else:
        assert result.effect == pytest.approx(-cost_drag)
        assert result.details["effect_vs_buy_and_hold"] == 0


@pytest.mark.parametrize("bps", [0, 100])
def test_exposure_uses_prior_fill_and_drift(publish: Publish, config: Config, bps: float) -> None:
    result, trades = compare_strategy(
        _prices(publish, [50, 100, 200, 100, 50]),
        _cost(config, bps),
        _family(),
        _weights([(0, 0), (1, 0.5), (2, 0.5), (3, 0)]),
        START,
        START + 5 * DAY,
        SEED,
    )

    assert [trade.fill_bar_end for trade in trades] == [START + 2 * DAY, START + 4 * DAY]
    exposure = (0 + 0.5 + 2 / 3 + 0) / 4
    assert result.details["average_exposure"] == pytest.approx(exposure)
    assert result.details["constant_exposure_drawdown"] == pytest.approx(
        1 - (1 - exposure / 2) ** 2
    )


@pytest.mark.parametrize(("series", "annual_days"), [(BTC, 365), (GLD, 252)])
def test_sharpe_matches_daily_net_returns(
    publish: Publish, config: Config, series: str, annual_days: int
) -> None:
    result, _ = compare_strategy(
        _prices(publish, [100, 84, 120, 96], series),
        _cost(config, 100, series),
        _family(SHARPE, series),
        _weights([(0, 1), (1, 0)]),
        START,
        START + 4 * DAY,
        SEED,
    )

    strategy = np.array([-0.01, 0.84 * 0.99 - 1, 0, 0])
    hold = np.array([-0.01, -0.16, 120 / 84 - 1, -0.2])
    expected = sqrt(annual_days) * strategy.mean() / strategy.std(ddof=1)
    expected_hold = sqrt(annual_days) * hold.mean() / hold.std(ddof=1)
    assert result.details["sharpe"] == pytest.approx(expected)
    assert result.details["buy_and_hold_sharpe"] == pytest.approx(expected_hold)
    assert result.effect == pytest.approx(expected - expected_hold)


def test_deflated_sharpe_details_use_one_times_net_returns(
    publish: Publish, config: Config
) -> None:
    result, _ = compare_strategy(
        _prices(publish, [100, 84, 120, 96]),
        _cost(config, 100),
        _family(),
        _weights([(0, 1), (1, 0)]),
        START,
        START + 4 * DAY,
        SEED,
    )
    net = np.array([-0.01, 0.84 * 0.99 - 1, 0, 0])
    assert result.details["sharpe_daily"] == pytest.approx(net.mean() / net.std(ddof=1))
    assert result.details["return_skewness"] == pytest.approx(skew(net, bias=True))
    assert result.details["return_kurtosis"] == pytest.approx(
        kurtosis(net, fisher=False, bias=True)
    )
    assert result.details["return_days"] == 4


def test_undefined_sharpe_omits_all_deflated_details(publish: Publish, config: Config) -> None:
    result, _ = compare_strategy(
        _prices(publish, [100, 100, 100]),
        _cost(config, 0),
        _family(),
        _weights([(0, 1)]),
        START,
        START + 3 * DAY,
        SEED,
    )
    assert {"sharpe_daily", "return_skewness", "return_kurtosis", "return_days"}.isdisjoint(
        result.details
    )


@pytest.mark.parametrize("decision_day", [50, 43])
def test_late_start_and_carry_in(publish: Publish, config: Config, decision_day: int) -> None:
    start = START if decision_day == 50 else START + 50 * DAY
    access = _prices(publish, [1000] * 50 + [100, 90, 81])
    result, trades = compare_strategy(
        access,
        _cost(config, 0),
        _family(),
        _weights([(52, 0), (decision_day, 1)]),
        start,
        START + 53 * DAY,
        SEED,
    )

    assert trades[0].decision_at == START + 50 * DAY
    assert trades[0].fill_bar_end == START + 51 * DAY
    assert result.details["buy_and_hold_total_return"] == pytest.approx(-0.19)
    assert result.details["total_return"] == pytest.approx(-0.19)
    assert result.details["average_exposure"] == pytest.approx(1)


@pytest.mark.parametrize("kind", [SHARPE, DRAWDOWN])
def test_cost_stress_matches_separate_runs(publish: Publish, config: Config, kind: str) -> None:
    access = _prices(publish, [100, 110, 90, 80, 120, 112])
    weights = _weights([(0, 0.5), (2, 0), (3, 1)])
    family = _family(kind)
    until = START + 6 * DAY
    inputs = (family, weights, START, until, SEED)
    run = compare_strategy(access, _cost(config, 100), *inputs)
    assert run == compare_strategy(access, _cost(config, 100), *inputs)
    result, _ = run
    assert "effect_1x" not in result.details
    for multiple in (2, 3):
        stressed, _ = compare_strategy(
            access, _cost(config, 100 * multiple, multiples=(1,)), *inputs
        )
        assert result.details[f"effect_{multiple}x"] == pytest.approx(stressed.effect)
        assert (
            result.details["constant_exposure_drawdown"]
            == stressed.details["constant_exposure_drawdown"]
        )


@pytest.mark.parametrize(
    ("decisions", "unfilled"),
    [([], 0), ([(3, 1)], 0), ([(0, 0)], 0), ([(0, 0), (2.9, 1)], 1)],
)
def test_no_trades(
    publish: Publish, config: Config, decisions: list[tuple[float, float]], unfilled: int
) -> None:
    result, trades = compare_strategy(
        _prices(publish, [100, 90]),
        config,
        _family(),
        _weights(decisions),
        START,
        START + 3 * DAY,
        SEED,
    )

    assert trades == ()
    assert (result.effect, result.ci_low, result.ci_high) == (None, None, None)
    assert (result.p_value, result.n_independent) == (1, 0)
    assert result.counts == {"used": 0, "unfilled": unfilled}


def test_constant_returns(publish: Publish, config: Config) -> None:
    access = _prices(publish, [100, 100, 100])
    inputs = (_weights([(0, 1)]), START, START + 3 * DAY, SEED)
    with pytest.raises(ComparatorError, match="Sharpe"):
        compare_strategy(access, _cost(config, 0), _family(SHARPE), *inputs)
    result, _ = compare_strategy(access, _cost(config, 0), _family(), *inputs)
    assert result.effect == 0
    assert "sharpe" not in result.details
    assert "buy_and_hold_sharpe" not in result.details


def test_constant_resamples_are_undefined(publish: Publish, config: Config) -> None:
    result, _ = compare_strategy(
        _prices(publish, [100, 80]),
        _cost(config, 0),
        _family(SHARPE),
        _weights([(0, 1)]),
        START,
        START + 2 * DAY,
        SEED,
    )
    assert result.effect == 0
    assert (result.ci_low, result.ci_high, result.p_value) == (None, None, 1)


def test_first_close_cost_with_no_price_returns(publish: Publish, config: Config) -> None:
    result, _ = compare_strategy(
        _prices(publish, [100]),
        _cost(config, 100),
        _family(),
        _weights([(0, 1)]),
        START,
        START + DAY,
        SEED,
    )

    assert result.effect == pytest.approx(-0.01)
    assert result.details["average_exposure"] == 0
    assert result.details["constant_exposure_drawdown"] == 0
    assert (result.ci_low, result.ci_high) == pytest.approx((-0.01, -0.01))


def test_refuses_asx200(publish: Publish, config: Config) -> None:
    with pytest.raises(ComparatorError, match="dividends.*currency"):
        compare_strategy(
            _prices(publish, [100, 95], STW),
            config,
            _family(DRAWDOWN, STW),
            _weights([(0, 1)]),
            START,
            START + 2 * DAY,
            SEED,
        )


@pytest.mark.parametrize("decisions", [[], [(0, 1)]])
def test_dev_cutoff(publish: Publish, config: Config, decisions: list[tuple[float, float]]) -> None:
    access = _prices(publish, [100, 90])
    with pytest.raises(HoldoutError):
        compare_strategy(
            access,
            config,
            _family(),
            _weights(decisions),
            START,
            access.holdout[0] + DAY,
            SEED,
        )


def test_random_cash_against_matched_exposure(publish: Publish, config: Config) -> None:
    rng = np.random.default_rng(SEED)
    config = _cost(config, 0, multiples=(1,))
    effects: list[float] = []
    effects_vs_hold: list[float] = []
    for seed in range(100):
        # Independent, zero-mean price returns and target weights on each path.
        price_returns = rng.choice([-0.01, 0.01], size=159)
        prices = 100 * np.cumprod(np.r_[1, 1 + price_returns])
        decisions = list(enumerate(rng.choice([0.0, 1.0], size=160).tolist()))
        result, _ = compare_strategy(
            _prices(publish, prices.tolist()),
            config,
            _family(),
            _weights(decisions),
            START,
            START + 160 * DAY,
            seed,
        )
        assert result.effect is not None
        effects.append(result.effect)
        effects_vs_hold.append(result.details["effect_vs_buy_and_hold"])

    matched_mean = float(np.mean(effects))
    matched_se = float(np.std(effects, ddof=1) / sqrt(len(effects)))
    hold_mean = float(np.mean(effects_vs_hold))
    hold_se = float(np.std(effects_vs_hold, ddof=1) / sqrt(len(effects_vs_hold)))
    print(f"Matched exposure {matched_mean:+.6f} (SE {matched_se:.6f})")
    print(f"Buy-and-hold {hold_mean:+.6f} (SE {hold_se:.6f})")
    # Two standard errors allow for sampling noise. A negative mean can indicate
    # that variable exposure adds drawdown relative to a constant exposure.
    assert matched_mean <= 2 * matched_se
    assert hold_mean > 2 * hold_se


@pytest.mark.parametrize("kind", [SHARPE, DRAWDOWN])
def test_detects_planted_timing(publish: Publish, config: Config, kind: str) -> None:
    ratios = [ratio for _ in range(100) for ratio in (1.02, 0.96)]
    prices = (100 * np.cumprod([1.0, *ratios])).tolist()
    decisions = [(day, float(ratio > 1)) for day, ratio in enumerate(ratios)]
    result, _ = compare_strategy(
        _prices(publish, prices),
        _cost(config, 0),
        _family(kind),
        _weights(decisions),
        START,
        START + len(prices) * DAY,
        SEED,
    )

    assert result.effect is not None and result.effect > 0
    assert result.p_value < 0.01


@pytest.mark.parametrize("kind", [SHARPE, DRAWDOWN])
@pytest.mark.parametrize("smooth", [False, True], ids=["minimum-block", "automatic-block"])
def test_strategy_bootstrap_matches_reference(
    publish: Publish, config: Config, kind: str, smooth: bool
) -> None:
    rng = np.random.default_rng(212)
    innovations = rng.normal(0, 0.025, 309)
    returns = (
        np.convolve(innovations, np.ones(30) / sqrt(30), mode="valid")
        if smooth
        else (innovations[:280])
    )
    closes = (100 * np.cumprod([1.0, *(1 + returns)])).tolist()
    decisions = [(day, [0.15, 0.8, 0.4, 1.0][i % 4]) for i, day in enumerate(range(0, 280, 23))]
    result, _ = compare_strategy(
        _prices(publish, closes),
        _cost(config, 0, multiples=(1,)),
        _family(kind),
        _weights(decisions),
        START,
        START + len(closes) * DAY,
        SEED,
    )

    price = np.array([0.0, *[b / a - 1 for a, b in zip(closes, closes[1:], strict=False)]])
    exposure = []
    net = []
    shares, cash = 0.0, 1.0
    targets = dict(decisions)
    equity = 1.0
    for day, close in enumerate(closes):
        exposure.append(shares * closes[max(0, day - 1)] / equity)
        marked_equity = shares * close + cash
        net.append(marked_equity / equity - 1.0)
        equity = marked_equity
        if day in targets:
            shares = targets[day] * equity / close
            cash = equity - shares * close
    net = np.asarray(net)
    exposure = np.asarray(exposure)
    priced = np.arange(len(closes)) > 0

    def sharpe(values: NDArray[np.float64]) -> float:
        return float(sqrt(365) * values.mean() / values.std(ddof=1))

    def sharpe_difference(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        return sharpe(a) - sharpe(b)

    def drawdown(values: NDArray[np.float64]) -> float:
        equity = np.cumprod(np.r_[1, 1 + values])
        return float(max(1 - equity / np.maximum.accumulate(equity)))

    def drawdown_difference(
        a: NDArray[np.float64],
        b: NDArray[np.float64],
        weights: NDArray[np.float64],
        mask: NDArray[np.float64],
    ) -> float:
        sampled_average = weights[mask > 0].mean()
        return drawdown(sampled_average * b) - drawdown(a)

    is_drawdown = kind == DRAWDOWN
    statistic = drawdown_difference if is_drawdown else sharpe_difference
    columns = (net, price, exposure, priced) if is_drawdown else (net, price)
    benchmark = exposure[priced].mean() * price if is_drawdown else price
    automatic = float(optimal_block_length(net - benchmark)["stationary"].iloc[0])
    if not smooth:
        assert automatic < 20 < len(net) / 5
    block = min(max(20, automatic), len(net) / 5)
    expected = stationary_bootstrap(
        columns,
        statistic,
        1000,
        block,
        np.random.default_rng(SEED),
        centre_on_resampled_mean=is_drawdown,
    )

    assert result.effect == pytest.approx(expected.effect)
    assert (result.ci_low, result.ci_high) == pytest.approx((expected.ci_low, expected.ci_high))
    assert result.p_value == expected.p_value


@pytest.mark.parametrize(("last_weight", "unfilled"), [(0.6, 1), (0.0, 0)])
def test_no_close_after_strategy_starts(
    publish: Publish, config: Config, last_weight: float, unfilled: int
) -> None:
    result, trades = compare_strategy(
        _prices(publish, [100, 90]),
        config,
        _family(),
        _weights([(2.1, 1), (3, 1), (2.5, last_weight)]),
        START,
        START + 3 * DAY,
        SEED,
    )
    assert trades == ()
    assert (result.effect, result.ci_low, result.ci_high, result.p_value) == (None, None, None, 1)
    assert result.counts == {"used": 0, "unfilled": unfilled}


def test_strategy_without_closes_still_checks_holdout(publish: Publish, config: Config) -> None:
    access = _prices(publish, [100, 90])
    cutoff = access.holdout[0]
    first = (cutoff - START) / DAY - 0.5
    with pytest.raises(HoldoutError):
        compare_strategy(
            access, config, _family(), _weights([(first, 1)]), START, cutoff + DAY, SEED
        )


@pytest.mark.parametrize("has_later_bar", [True, False])
def test_strategy_missing_data_still_checks_seven_day_limit(
    publish: Publish, config: Config, has_later_bar: bool
) -> None:
    days = [0, 10] if has_later_bar else [0]
    access = publish([((START + day * DAY).date(), 100.0, 100.0, 100.0) for day in days], BTC)
    with pytest.raises(FillError, match="within 7 days"):
        compare_strategy(
            access, config, _family(), _weights([(2, 1)]), START, START + 11 * DAY, SEED
        )
