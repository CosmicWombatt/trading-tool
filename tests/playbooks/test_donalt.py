import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tt.config import load_config
from tt.registry.families import Family, Variant
from tt.signals import SIGNALS, SignalError, compute_signal, signal_for

KEY = "donalt.range_reclaim@1"
SERIES = "BTC.spot.bitstamp"
A = [
    (110, 100, 105),
    (112, 98, 108),
    (115, 101, 110),
    (111, 90, 95),
    (100, 92, 98),
    (104, 94, 99),
    (106, 96, 103),
]
B = [
    (120, 100, 105),
    (112, 98, 108),
    (115, 101, 110),
    (111, 90, 95),
    (96, 80, 85),
    (93, 84, 91),
    (101, 90, 99),
]
C = [
    (110, 100, 105),
    (112, 98, 108),
    (115, 101, 110),
    (111, 90, 95),
    (100, 92, 96),
    (101, 93, 97),
    (104, 95, 99),
]
D = [*A[:3], (111, 90, 98), *A[4:]]


@pytest.fixture(autouse=True)
def register_playbooks() -> None:
    import tt.playbooks  # noqa: F401


def weekly_bars(prices: list[tuple[int, int, int]]) -> pl.DataFrame:
    start = datetime(2020, 1, 6, tzinfo=UTC)
    starts = [start + timedelta(weeks=i) for i in range(len(prices))]
    bars = pl.DataFrame(
        prices,
        schema={"high": pl.Float64, "low": pl.Float64, "close": pl.Float64},
        orient="row",
    ).with_columns(bar_start=pl.Series(starts, dtype=pl.Datetime("us", "UTC")))
    return bars.with_columns(
        bar_end=pl.col("bar_start") + timedelta(weeks=1),
        label_date=pl.col("bar_start").dt.date(),
    ).with_columns(available_at=pl.col("bar_end") + timedelta(minutes=15))


@pytest.mark.parametrize(
    ("prices", "weeks", "event_bar", "target", "invalidation"),
    [
        pytest.param(A, 3, 6, 115.0, 94.0, id="A-strict-reclaim"),
        pytest.param(B, 3, 6, 115.0, 84.0, id="B-newest-range"),
        pytest.param(B, 1, 6, 115.0, 84.0, id="B-window-restarts"),
        pytest.param(C, 2, None, None, None, id="C-expired"),
        pytest.param(C, 3, 7, 115.0, 95.0, id="C-last-eligible-week"),
        pytest.param(D, 3, None, None, None, id="D-strict-breakdown"),
        pytest.param([], 3, None, None, None, id="empty"),
        pytest.param(A[:3], 3, None, None, None, id="short"),
    ],
)
def test_range_reclaim(
    prices: list[tuple[int, int, int]],
    weeks: int,
    event_bar: int | None,
    target: float | None,
    invalidation: float | None,
) -> None:
    bars = weekly_bars(prices)
    signal = SIGNALS[KEY]({"range_weeks": 3, "reclaim_within_weeks": weeks}, SERIES, "1w")
    actual = compute_signal(signal, {SERIES: bars})
    events = [i == event_bar for i in range(1, bars.height + 1)]
    expected = bars.select("available_at").with_columns(
        pl.Series("value", events, dtype=pl.Boolean),
        pl.Series("range_high", [target if event else None for event in events], dtype=pl.Float64),
        pl.Series(
            "reclaim_bar_low",
            [invalidation if event else None for event in events],
            dtype=pl.Float64,
        ),
    )
    assert_frame_equal(actual, expected, check_exact=True)


def test_shuffled_bars_give_the_same_events() -> None:
    bars = weekly_bars(A)
    signal = SIGNALS[KEY]({"range_weeks": 3, "reclaim_within_weeks": 3}, SERIES, "1w")
    shuffled = bars[[3, 0, 6, 2, 5, 4, 1]]
    assert_frame_equal(
        compute_signal(signal, {SERIES: shuffled}),
        compute_signal(signal, {SERIES: bars}),
        check_exact=True,
    )


@pytest.mark.parametrize("name", ["range_weeks", "reclaim_within_weeks"])
@pytest.mark.parametrize("value", [0, -1, True, 6.0, "6"])
def test_bad_parameter_value(name: str, value: object) -> None:
    params: dict[object, object] = {"range_weeks": 3, "reclaim_within_weeks": 3}
    params[name] = value
    with pytest.raises(SignalError):
        SIGNALS[KEY](params, SERIES, "1w")


@pytest.mark.parametrize(
    "params",
    [
        {"range_weeks": 3},
        {"reclaim_within_weeks": 3},
        {"range_weeks": 3, "reclaim_within_weeks": 3, "extra": 1},
    ],
)
def test_bad_parameter_names(params: dict[object, object]) -> None:
    with pytest.raises(SignalError):
        SIGNALS[KEY](params, SERIES, "1w")


def test_only_weekly_timeframe() -> None:
    with pytest.raises(SignalError):
        SIGNALS[KEY]({"range_weeks": 3, "reclaim_within_weeks": 3}, SERIES, "1d")


def test_signal_for_weekly_event_family() -> None:
    config = load_config(Path(__file__).parents[2])
    variants = (
        Variant("v1", {"range_weeks": 6, "reclaim_within_weeks": 8}),
        Variant("v2", {"range_weeks": 8, "reclaim_within_weeks": 8}),
    )
    family = Family(
        id="F0003",
        question="Does a weekly close back inside a broken range predict continuation?",
        claim_type="event",
        instrument="BTC",
        timeframe="1w",
        signal=KEY,
        variants=variants,
        outcome={
            "kind": "target_before_invalidation",
            "series": SERIES,
            "direction": "up",
            "target": "range_high",
            "invalidation": "reclaim_bar_low",
            "max_bars": 13,
        },
        comparator={
            "kind": "matched_random_events",
            "match_on": ["trend_state", "vol_tercile"],
            "draws": 2000,
        },
        minimum_worthwhile_effect=0.10,
        evidence_required={
            "q_value_max": 0.10,
            "effect_ci_excludes": 0,
            "min_independent_events": 10,
        },
        registered_at=date(2026, 12, 30),
        start=date(2013, 1, 1),
    )
    for variant in family.variants:
        spec = signal_for(family, variant, config).spec
        assert (spec.name, spec.version, spec.kind, spec.timeframe) == (
            "donalt.range_reclaim",
            "1",
            "event",
            "1w",
        )
        assert spec.inputs == [SERIES]
        assert spec.params == variant.params
        assert spec.price_link == "linked"
        assert "mechanical approximation" in spec.source_note


def test_importing_runners_registers_signal() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import tt.validate.runners\n"
            "from tt.signals import SIGNALS\n"
            "assert 'donalt.range_reclaim@1' in SIGNALS",
        ],
        check=True,
        timeout=30,
    )
