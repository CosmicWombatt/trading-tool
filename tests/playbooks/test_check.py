from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

import tt.playbooks  # noqa: F401
from tt.config import load_config
from tt.registry.families import Family, Variant
from tt.signals import SIGNALS, SignalError, compute_signal, signal_for
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA

KEY = "check.realised_price_filter@1"
SERIES = "BTC.spot.bitstamp"
ONCHAIN = "BTC.onchain.coinmetrics"
REALISED = "realised_price_derived"


def _stamp(day: int, minute: int = 0) -> datetime:
    return datetime(2021, 1, day, 0, minute, tzinfo=UTC)


def _observation(
    field: str, period_day: int, published: datetime, value: float | None
) -> tuple[str, str, date, date, date, float | None, datetime, bool, str]:
    period = date(2021, 1, period_day)
    return ONCHAIN, field, period, period, published.date(), value, published, True, "ok"


@pytest.fixture
def bars() -> pl.DataFrame:
    rows = []
    for day in (4, 11, 18, 25):
        end = _stamp(day)
        start = end - timedelta(weeks=1)
        rows.append(
            (
                SERIES,
                "1w",
                start,
                end,
                start.date(),
                100.0,
                100.0,
                100.0,
                100.0,
                1.0,
                _stamp(day, 5),
                "ok",
            )
        )
    return pl.DataFrame(rows, schema=BARS_SCHEMA, orient="row")


@pytest.fixture
def observations() -> pl.DataFrame:
    return pl.DataFrame(
        [
            _observation(REALISED, 15, _stamp(24), 200),
            _observation(REALISED, 16, _stamp(18), 100),
            _observation("price_usd", 17, _stamp(19), 500),
            _observation(REALISED, 9, _stamp(11), 90),
            _observation(REALISED, 16, _stamp(20), 95),
            _observation(REALISED, 10, _stamp(12), 120),
        ],
        schema=OBSERVATIONS_SCHEMA,
        orient="row",
    )


def _compute(bars: pl.DataFrame, observations: pl.DataFrame) -> pl.DataFrame:
    signal = SIGNALS[KEY]({}, SERIES, "1w")
    return compute_signal(signal, {SERIES: bars, ONCHAIN: observations})


def test_weekly_states(bars: pl.DataFrame, observations: pl.DataFrame) -> None:
    result = _compute(bars, observations)
    assert result["available_at"].to_list() == [_stamp(day, 5) for day in (4, 11, 18, 25)]
    assert result["value"].to_list() == [None, True, False, True]


@pytest.mark.parametrize(("microseconds_later", "expected"), [(0, False), (1, True)])
def test_publication_at_weekly_availability(
    bars: pl.DataFrame, observations: pl.DataFrame, microseconds_later: int, expected: bool
) -> None:
    published = _stamp(11, 5) + timedelta(microseconds=microseconds_later)
    additional = pl.DataFrame(
        [_observation(REALISED, 10, published, 120)], schema=OBSERVATIONS_SCHEMA, orient="row"
    )
    result = _compute(bars, pl.concat([observations, additional]))
    assert result["value"].to_list() == [None, expected, False, True]


def test_null_latest_value(bars: pl.DataFrame, observations: pl.DataFrame) -> None:
    correction = pl.DataFrame(
        [_observation(REALISED, 16, _stamp(23), None)], schema=OBSERVATIONS_SCHEMA, orient="row"
    )
    result = _compute(bars, pl.concat([observations, correction]))
    assert result["value"].to_list() == [None, True, False, None]


def test_latest_vintage_when_publication_times_tie(
    bars: pl.DataFrame, observations: pl.DataFrame
) -> None:
    correction = pl.DataFrame(
        [_observation(REALISED, 16, _stamp(18), 95)], schema=OBSERVATIONS_SCHEMA, orient="row"
    ).with_columns(vintage=pl.lit(date(2021, 1, 19)))
    result = _compute(bars, pl.concat([correction, observations]))
    assert result["value"].to_list() == [None, True, True, True]


def test_rejects_parameters() -> None:
    with pytest.raises(SignalError):
        SIGNALS[KEY]({"threshold": 0}, SERIES, "1w")


def test_rejects_daily_timeframe() -> None:
    with pytest.raises(SignalError):
        SIGNALS[KEY]({}, SERIES, "1d")


def test_on_chain_series_belongs_to_the_outcome_instrument() -> None:
    spec = SIGNALS[KEY]({}, "ETH.spot.test", "1w").spec
    assert spec.inputs == ["ETH.spot.test", "ETH.onchain.coinmetrics"]


def test_signal_for_btc_state_filter() -> None:
    variant = Variant(id="weekly", params={})
    family = Family(
        id="F0001",
        question="Are four-week returns higher after a close above realised price?",
        claim_type="state_filter",
        instrument="BTC",
        timeframe="1w",
        signal=KEY,
        variants=(variant,),
        outcome={"kind": "forward_return", "series": SERIES, "direction": "higher", "max_bars": 4},
        comparator={"kind": "complement_state", "draws": 2000},
        minimum_worthwhile_effect=0.05,
        evidence_required={"min_independent_events": 15},
        registered_at=date(2026, 12, 30),
    )
    spec = signal_for(family, variant, load_config(Path(__file__).parents[2])).spec
    assert f"{spec.name}@{spec.version}" == KEY
    assert spec.inputs == ["BTC.spot.bitstamp", "BTC.onchain.coinmetrics"]
    assert spec.timeframe == "1w"
    assert spec.kind == "state"
    assert spec.price_link == "linked"
    assert spec.params == {}
    assert "Coin Metrics Community" in spec.source_note
    assert "market cap / MVRV / supply" in spec.source_note
