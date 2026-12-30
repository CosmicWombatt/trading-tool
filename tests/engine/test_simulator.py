from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from itertools import pairwise
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.strategies import DrawFn, SearchStrategy
from polars.testing import assert_frame_equal

from tt.access import DataAccess, HoldoutError
from tt.config import Config
from tt.engine.fills import FillError
from tt.engine.simulator import Simulation, Trade, buy_and_hold, simulate

SERIES = "XAU.tradable.TEST"
START = datetime(2021, 12, 20, tzinfo=UTC)
FIRST_CLOSE = START + timedelta(hours=21)
SECOND_CLOSE = FIRST_CLOSE + timedelta(days=1)
UNTIL = START + timedelta(days=3)
DECISION_SCHEMA = {"decision_at": pl.Datetime("us", "UTC"), "weight": pl.Float64}

type DailyAccess = Callable[[str, list[float]], DataAccess]
type Decisions = list[tuple[datetime, float]]
type Run = Callable[[list[float], Decisions], Simulation]


def _decisions(rows: Decisions) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=DECISION_SCHEMA, orient="row")


@pytest.fixture(scope="module")
def daily_config(config: Config) -> Config:
    gold = config.instruments["XAU"]
    series = replace(gold.series["XAU.tradable.GLD"], id=SERIES)
    instrument = replace(gold, series={**gold.series, SERIES: series})
    settings = replace(config.settings, costs_bps={**config.settings.costs_bps, SERIES: 10.0})
    return replace(config, instruments={**config.instruments, "XAU": instrument}, settings=settings)


@pytest.fixture(scope="module")
def run(daily_access: DailyAccess, daily_config: Config) -> Run:
    def simulate_daily(prices: list[float], decisions: Decisions) -> Simulation:
        return simulate(
            daily_access(SERIES, prices),
            daily_config,
            SERIES,
            _decisions(decisions),
            START,
            START + timedelta(days=len(prices)),
        )

    return simulate_daily


def test_round_trip_charges_costs_at_both_fills(run: Run) -> None:
    result = run([100, 110], [(START, 1.0), (FIRST_CLOSE, 0.0)])
    buy, sell = result.trades
    assert result.unfilled == 0
    assert (buy.fill_bar_end, sell.fill_bar_end) == (FIRST_CLOSE, SECOND_CLOSE)
    assert (buy.fill_price, sell.fill_price) == (100, 110)
    assert (buy.weight_before, buy.weight_after) == (0.0, 1.0)
    assert (sell.weight_before, sell.weight_after) == (1.0, 0.0)
    assert (buy.cost_bps, sell.cost_bps) == (10.0, 10.0)
    assert (buy.traded, sell.traded) == (1.0, -1.0)
    assert buy.first_return == pytest.approx(0.10, rel=1e-12)
    assert sell.first_return is None
    for multiple, expected in enumerate((0.10, 0.0978011, 0.0956044, 0.0934099)):
        assert result.curves[multiple]["equity"][0] == pytest.approx(
            1 - multiple * 0.001, rel=1e-12
        )
        assert result.total_return(multiple) == pytest.approx(expected, rel=1e-12)


def test_fractional_target_uses_drifted_position_for_turnover(run: Run) -> None:
    result = run([100, 120, 120], [(START, 0.5), (FIRST_CLOSE, 1.0)])
    assert result.curves[1]["equity"].to_list() == pytest.approx(
        [0.9995, 1.09895025, 1.09895025], rel=1e-12
    )
    first, second = result.trades
    assert first.first_return == pytest.approx(0.10, rel=1e-12)
    assert second.first_return == 0.0
    assert first.traded == pytest.approx(0.5, rel=1e-12)
    assert second.traded == pytest.approx(0.49975 / 1.09945, rel=1e-12)


def test_traded_is_a_sale_when_drift_exceeds_the_higher_target(run: Run) -> None:
    # 0.5 drifts to 2/3 of equity when the price doubles, so a 0.6 target sells 1/15 of equity.
    result = run([100, 200, 200], [(START, 0.5), (FIRST_CLOSE, 0.6)])
    trade = result.trades[1]
    assert (trade.weight_before, trade.weight_after) == (0.5, 0.6)
    assert trade.traded == pytest.approx(-1 / 15, rel=1e-12)
    before = result.curves[1]["equity"][0] * 1.5
    assert result.curves[1]["equity"][1] == pytest.approx(before * (1 - 0.001 / 15), rel=1e-12)


def test_repeated_target_does_not_rebalance(run: Run) -> None:
    result = run([100, 200, 200], [(START, 0.5), (FIRST_CLOSE, 0.5)])
    assert len(result.trades) == 1
    assert result.curves[0]["equity"].to_list() == pytest.approx([1.0, 1.5, 1.5], rel=1e-12)


@pytest.mark.parametrize(("first", "last"), [(1.0, 0.0), (0.0, 1.0)])
def test_latest_decision_per_close_wins_in_either_input_order(
    run: Run, first: float, last: float
) -> None:
    later = START + timedelta(hours=2)
    rows = [(START + timedelta(hours=1), first), (later, last)]
    forward = run([100, 110], rows)
    backward = run([100, 110], list(reversed(rows)))
    assert forward.trades == backward.trades
    for multiple in forward.curves:
        assert_frame_equal(forward.curves[multiple], backward.curves[multiple], check_exact=True)
    if last == 0:
        assert forward.trades == ()
    else:
        (trade,) = forward.trades
        assert trade.decision_at == later
        assert trade.weight_after == last
        assert trade.fill_bar_end == FIRST_CLOSE


@pytest.mark.parametrize("at_start", [False, True])
def test_only_latest_carry_in_is_used(run: Run, at_start: bool) -> None:
    rows = [(START - timedelta(days=30), 1.0), (START - timedelta(days=10), 0.5)]
    if at_start:
        rows.append((START, 0.25))
    (trade,) = run([100, 110], rows).trades
    assert trade.decision_at == START
    assert trade.fill_bar_end == FIRST_CLOSE
    assert trade.weight_after == (0.25 if at_start else 0.5)


@pytest.mark.parametrize("rows", [[], [(START, 0.0), (FIRST_CLOSE, 0.0)]])
def test_never_invested_stays_in_cash(run: Run, rows: Decisions) -> None:
    result = run([100, 110], rows)
    assert result.trades == ()
    assert result.unfilled == 0
    for curve in result.curves.values():
        assert curve["bar_end"].to_list() == [FIRST_CLOSE, SECOND_CLOSE]
        assert curve["equity"].to_list() == [1.0, 1.0]


@pytest.mark.parametrize("weights", [[], [0.0], [1.0], [1.0, 0.5], [1.0, 0.0]])
def test_unfilled_if_the_last_decision_would_change_target(run: Run, weights: list[float]) -> None:
    until = START + timedelta(days=2)
    rows = [(SECOND_CLOSE + timedelta(minutes=i + 1), weight) for i, weight in enumerate(weights)]
    rows.extend([(until, 1.0), (until + timedelta(days=1), 0.5)])
    result = run([100, 110], rows)
    assert result.trades == ()
    assert result.unfilled == int(bool(weights) and weights[-1] != 0.0)


def test_execution_delay_is_used_without_earning_the_fill_bar(
    daily_access: DailyAccess, daily_config: Config
) -> None:
    config = replace(
        daily_config, settings=replace(daily_config.settings, execution_delay_minutes=60)
    )
    decision = FIRST_CLOSE - timedelta(hours=1)
    result = simulate(
        daily_access(SERIES, [100, 120, 144]),
        config,
        SERIES,
        _decisions([(decision, 1.0)]),
        START,
        UNTIL,
    )
    (trade,) = result.trades
    assert trade.fill_bar_end == SECOND_CLOSE
    assert result.curves[0]["equity"].to_list() == pytest.approx([1.0, 1.0, 1.2], rel=1e-12)


@pytest.mark.parametrize(
    ("series_id", "synthetic", "price_type"),
    [("XAU.spot.dukascopy", True, "bid"), ("BTC.spot.bitstamp", False, "last_trade")],
)
def test_trade_carries_configured_price_type_and_synthetic_flag(
    daily_access: DailyAccess, config: Config, series_id: str, synthetic: bool, price_type: str
) -> None:
    settings = replace(config.settings, costs_bps={**config.settings.costs_bps, series_id: 10.0})
    result = simulate(
        daily_access(series_id, [100, 110]),
        replace(config, settings=settings),
        series_id,
        _decisions([(START, 1.0), (FIRST_CLOSE, 0.0)]),
        START,
        UNTIL,
    )
    assert len(result.trades) == 2
    for trade in result.trades:
        assert trade.synthetic_fill is synthetic
        assert trade.price_type == price_type


def test_futures_fill_is_refused(daily_access: DailyAccess, config: Config) -> None:
    series_id = "XAU.futures.GC"
    settings = replace(config.settings, costs_bps={**config.settings.costs_bps, series_id: 10.0})
    with pytest.raises(FillError, match="futures"):
        buy_and_hold(
            daily_access(series_id, [100, 110]),
            replace(config, settings=settings),
            series_id,
            START,
            UNTIL,
        )


def test_dev_cannot_simulate_past_holdout_start(
    reviewer_access: DataAccess, config: Config
) -> None:
    with pytest.raises(HoldoutError):
        buy_and_hold(
            reviewer_access,
            config,
            "BTC.spot.bitstamp",
            START,
            datetime(2022, 1, 2, tzinfo=UTC),
        )


@pytest.mark.parametrize(
    "invalid",
    [
        _decisions([(START, -0.1)]),
        _decisions([(START, 1.1)]),
        _decisions([(START, float("inf"))]),
        _decisions([(START, float("nan"))]),
        _decisions([(START, 1.0), (START, 0.0)]),
        _decisions([(START, 1.0)]).with_columns(pl.lit(None, dtype=pl.Float64).alias("weight")),
        _decisions([(START, 1.0)]).with_columns(
            pl.lit(None, dtype=DECISION_SCHEMA["decision_at"]).alias("decision_at")
        ),
        _decisions([(START, 1.0)]).with_columns(pl.col("decision_at").dt.replace_time_zone(None)),
        _decisions([(START, 1.0)]).with_columns(
            pl.col("decision_at").dt.convert_time_zone("Australia/Brisbane")
        ),
    ],
    ids=[
        "negative",
        "above-one",
        "infinity",
        "nan",
        "duplicate",
        "null-weight",
        "null-time",
        "naive",
        "non-utc",
    ],
)
def test_invalid_decisions_are_rejected(
    daily_access: DailyAccess, daily_config: Config, invalid: pl.DataFrame
) -> None:
    with pytest.raises(ValueError):
        simulate(daily_access(SERIES, [100]), daily_config, SERIES, invalid, START, UNTIL)


@pytest.mark.parametrize(
    ("start", "until"),
    [
        (START.replace(tzinfo=None), UNTIL),
        (START, UNTIL.astimezone(timezone(timedelta(hours=10)))),
        (START.astimezone(ZoneInfo("Europe/London")), UNTIL),
        (START, START),
        (UNTIL, START),
    ],
)
def test_invalid_windows_are_rejected(
    daily_access: DailyAccess, daily_config: Config, start: datetime, until: datetime
) -> None:
    with pytest.raises(ValueError):
        buy_and_hold(daily_access(SERIES, [100]), daily_config, SERIES, start, until)


def test_unknown_series_missing_cost_or_empty_window_raises(
    daily_access: DailyAccess, daily_config: Config, config: Config
) -> None:
    access = daily_access(SERIES, [100])
    with pytest.raises(ValueError, match="series"):
        buy_and_hold(access, daily_config, "absent", START, UNTIL)
    with pytest.raises(ValueError, match="cost"):
        buy_and_hold(access, config, "XAU.spot.dukascopy", START, UNTIL)
    with pytest.raises(ValueError, match="bars"):
        buy_and_hold(access, daily_config, SERIES, FIRST_CLOSE, UNTIL)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None])
def test_unusable_close_raises(run: Run, bad: float | None) -> None:
    with pytest.raises(ValueError, match="close"):
        run([100.0, bad, 110.0], [(START, 1.0)])  # pyright: ignore[reportArgumentType]


PRICES = st.lists(st.floats(min_value=1, max_value=1_000), min_size=2, max_size=8)
WEIGHTS = st.floats(min_value=0, max_value=1)


@st.composite
def price_paths(draw: DrawFn, weights: SearchStrategy[float]) -> tuple[list[float], Decisions]:
    prices = draw(PRICES)
    offsets = st.integers(min_value=-24 * 60, max_value=len(prices) * 24 * 60)
    orders = draw(st.lists(st.tuples(offsets, weights), max_size=12, unique_by=lambda row: row[0]))
    return prices, [(START + timedelta(minutes=offset), weight) for offset, weight in orders]


@settings(max_examples=25, derandomize=True, deadline=None)
@given(path=price_paths(WEIGHTS), data=st.data(), factor=st.floats(min_value=0.1, max_value=10))
def test_future_prices_cannot_change_past_equity_or_fills(
    run: Run, path: tuple[list[float], Decisions], data: st.DataObject, factor: float
) -> None:
    prices, rows = path
    index = data.draw(st.integers(min_value=0, max_value=len(prices) - 2))
    cutoff = FIRST_CLOSE + timedelta(days=index)
    original = run(prices, rows)
    modified = run(prices[: index + 1] + [p * factor for p in prices[index + 1 :]], rows)
    prefix = pl.col("bar_end") <= cutoff
    for multiple, curve in original.curves.items():
        assert (curve["equity"] > 0.0).all()
        assert_frame_equal(
            curve.filter(prefix), modified.curves[multiple].filter(prefix), check_exact=True
        )

    def trades_through(result: Simulation) -> tuple[Trade, ...]:
        return tuple(
            replace(trade, first_return=None) if trade.fill_bar_end == cutoff else trade
            for trade in result.trades
            if trade.fill_bar_end <= cutoff
        )

    assert trades_through(original) == trades_through(modified)


@settings(max_examples=25, derandomize=True, deadline=None)
@given(prices=PRICES, weight=st.floats(min_value=0.01, max_value=1), data=st.data())
def test_single_trade_preserves_positive_equity_and_cost_order(
    run: Run, prices: list[float], weight: float, data: st.DataObject
) -> None:
    minute = data.draw(st.integers(min_value=0, max_value=(len(prices) - 1) * 24 * 60 + 1259))
    result = run(prices, [(START + timedelta(minutes=minute), weight)])
    assert len(result.trades) == 1
    final_equities = []
    for multiple in sorted(result.curves):
        equity = result.curves[multiple]["equity"]
        assert (equity > 0.0).all()
        final_equities.append(equity[-1])
    assert all(left >= right for left, right in pairwise(final_equities))


@settings(max_examples=25, derandomize=True, deadline=None)
@given(path=price_paths(st.sampled_from([0.0, 1.0])))
def test_binary_targets_compound_only_intervals_held(
    run: Run, path: tuple[list[float], Decisions]
) -> None:
    prices, rows = path
    result = run(prices, rows)
    expected = 1.0
    ordered = sorted(rows)
    for index, (current, following) in enumerate(pairwise(prices)):
        close = FIRST_CLOSE + timedelta(days=index)
        target = next((weight for time, weight in reversed(ordered) if time < close), 0.0)
        if target == 1.0:
            expected *= following / current
    assert result.curves[0]["equity"][-1] == pytest.approx(expected, rel=1e-9)
