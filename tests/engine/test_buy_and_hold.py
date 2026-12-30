from datetime import datetime

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tt.access import DataAccess
from tt.config import Config
from tt.engine.simulator import buy_and_hold

START = datetime.fromisoformat("2021-12-18T00:00Z")
UNTIL = datetime.fromisoformat("2022-01-01T00:00Z")


@pytest.mark.parametrize(
    ("series_id", "first_end", "first_close", "last_end", "last_close"),
    [
        ("BTC.spot.bitstamp", "2021-12-19T00:00Z", 40800, "2022-01-01T00:00Z", 42400),
        ("BTC.spot.coinbase", "2021-12-19T00:00Z", 40800, "2022-01-01T00:00Z", 42400),
        ("XAU.tradable.GLD", "2021-12-20T21:00Z", 158.75, "2021-12-31T21:00Z", 163.25),
        ("XAU.tradable.IAU", "2021-12-20T21:00Z", 31.75, "2021-12-31T21:00Z", 32.65),
        ("XAG.tradable.SLV", "2021-12-20T21:00Z", 19.6, "2021-12-31T21:00Z", 20.95),
        ("ASX200.tradable.STW", "2021-12-20T05:15Z", 67.7, "2021-12-31T05:15Z", 68.8),
    ],
)
def test_buy_and_hold_matches_fill_series(
    reviewer_access: DataAccess,
    reviewer_bars: pl.DataFrame,
    config: Config,
    series_id: str,
    first_end: str,
    first_close: float,
    last_end: str,
    last_close: float,
) -> None:
    result = buy_and_hold(reviewer_access, config, series_id, START, UNTIL)
    expected_bars = reviewer_bars.filter(
        (pl.col("series_id") == series_id)
        & (pl.col("bar_end") > START)
        & (pl.col("bar_end") <= datetime.fromisoformat(last_end))
    ).sort("bar_end")
    assert result.unfilled == 0
    (trade,) = result.trades
    assert trade.decision_at == START
    assert trade.fill_series == series_id
    assert trade.fill_bar_end == datetime.fromisoformat(first_end)
    assert trade.fill_price == first_close
    assert result.curves[0]["bar_end"][-1] == datetime.fromisoformat(last_end)
    assert result.total_return(0) == last_close / first_close - 1
    assert set(result.curves) == {0, 1, 2, 3}

    cost = config.settings.costs_bps[series_id] / 10_000
    assert trade.cost_bps == config.settings.costs_bps[series_id]
    for multiple, curve in result.curves.items():
        after_cost = 1 - multiple * cost
        expected = expected_bars.select(
            "bar_end",
            pl.Series("equity", [after_cost * (p / first_close) for p in expected_bars["close"]]),
        )
        assert_frame_equal(curve, expected, check_exact=True)
        assert result.total_return(multiple) == pytest.approx(
            after_cost * last_close / first_close - 1, rel=1e-12
        )
