"""BTC cost-basis signals from Coin Metrics observations."""

from collections.abc import Mapping
from dataclasses import dataclass

import polars as pl

from tt.signals import SignalError, SignalSpec


@dataclass
class _RealisedPriceFilter:
    spec: SignalSpec

    def compute(self, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        bar_series, observation_series = self.spec.inputs
        bars = data[bar_series].select("available_at", "close").sort("available_at")
        # Keep releases and revisions of the newest period known at each publication time.
        realised_prices = (
            data[observation_series]
            .filter(pl.col("field") == "realised_price_derived")
            .sort("available_at", "period_date", "vintage")
            .filter(pl.col("period_date") == pl.col("period_date").cum_max())
            .select("available_at", realised_price="value")
        )
        return bars.join_asof(
            realised_prices, on="available_at", strategy="backward", allow_exact_matches=True
        ).select("available_at", value=pl.col("close") > pl.col("realised_price"))


def realised_price_filter(
    params: Mapping[object, object], outcome_series: str, timeframe: str
) -> _RealisedPriceFilter:
    if timeframe != "1w":
        raise SignalError("check.realised_price_filter@1: timeframe must be 1w")
    if params:
        raise SignalError("check.realised_price_filter@1: expected no parameters")

    instrument = outcome_series.partition(".")[0]
    spec = SignalSpec(
        name="check.realised_price_filter",
        version="1",
        inputs=[outcome_series, f"{instrument}.onchain.coinmetrics"],
        timeframe=timeframe,
        params={},
        kind="state",
        price_link="linked",
        source_note=(
            "Coin Metrics Community data. Realised price is derived exactly as "
            "market cap / MVRV / supply."
        ),
    )
    return _RealisedPriceFilter(spec)
