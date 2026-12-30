import subprocess
import sys
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tt.access import DataAccess
from tt.config import Config
from tt.detect import DETECTORS, DetectorError, detector_for
from tt.registry.families import Family, Variant, load_family
from tt.signals import (
    SIGNALS,
    Signal,
    SignalError,
    SignalSpec,
    compute_signal,
    load_inputs,
    signal_for,
)

ROOT = Path(__file__).parents[2]
SERIES = "BTC.spot.bitstamp"
KEY = "test.signal@1"
TURN = "test.turn@1"
TIME = datetime(2021, 12, 31, tzinfo=UTC)
NEXT = TIME + timedelta(minutes=1)
STAMP = pl.Datetime("us", "UTC")


@dataclass
class ExampleSignal:
    spec: SignalSpec
    result: pl.DataFrame

    def compute(self, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return self.result


@pytest.fixture
def family() -> Family:
    path = ROOT / "tests/registry/F0003-donalt-weekly-range-reclaim.yaml"
    return replace(load_family(path), signal=KEY)


@pytest.fixture
def spec(family: Family) -> SignalSpec:
    return SignalSpec(
        name="test.signal",
        version="1",
        inputs=[SERIES],
        timeframe=family.timeframe,
        params={},
        kind="event",
        source_note="Synthetic test signal",
    )


def test_registries_start_empty() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tt.signals import SIGNALS\n"
            "assert SIGNALS == {}\n"
            "from tt.detect import DETECTORS\n"
            "assert DETECTORS == {}",
        ],
        check=True,
        timeout=30,
    )


def test_spec_is_frozen_and_defaults_to_linked(spec: SignalSpec) -> None:
    assert spec.price_link == "linked"
    with pytest.raises(FrozenInstanceError):
        setattr(spec, "name", "changed")  # noqa: B010


@pytest.mark.parametrize(
    ("claim_type", "kind"),
    [
        ("event", "event"),
        ("timing_window", "window"),
        ("state_filter", "state"),
        ("strategy", "score"),
    ],
)
def test_signal_for_claim_type(
    claim_type: str,
    kind: str,
    family: Family,
    spec: SignalSpec,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    family = replace(family, claim_type=claim_type)
    variant = family.variants[1]
    signal = ExampleSignal(replace(spec, kind=kind, params=variant.params), pl.DataFrame())

    def factory(params: Mapping[object, object], series: str, timeframe: str) -> ExampleSignal:
        assert params == variant.params
        assert (series, timeframe) == (SERIES, family.timeframe)
        return signal

    monkeypatch.setitem(SIGNALS, KEY, factory)
    assert signal_for(family, variant, config) is signal


def test_unknown_signal(family: Family, config: Config) -> None:
    with pytest.raises(SignalError, match=r"unknown signal.*test\.signal@1"):
        signal_for(family, family.variants[0], config)


@pytest.mark.parametrize(
    ("changes", "rule"),
    [
        ({"name": "test.other"}, "spec.name@spec.version"),
        ({"version": "2"}, "spec.name@spec.version"),
        ({"timeframe": "1d"}, "timeframe"),
        ({"kind": "state"}, "kind.*claim_type"),
        ({"inputs": []}, "inputs.*empty"),
        ({"inputs": [SERIES, SERIES]}, "inputs.*duplicate"),
        ({"price_link": "recompute", "inputs": ["BTC.spot.coinbase"]}, "recompute.*outcome.series"),
        (
            {"price_link": "recompute", "inputs": [SERIES, "US.macro.DGS10"]},
            "recompute.*outcome.series",
        ),
        ({"price_link": "none", "inputs": ["BTC.spot.coinbase"]}, "none.*price series.*BTC"),
        ({"price_link": "none", "inputs": ["BTC.onchain.coinmetrics"]}, "none.*BTC"),
        ({"price_link": "Linked"}, "price_link.*Linked"),
        (
            {"price_link": "recomputed", "inputs": [SERIES, "US.macro.DGS10"]},
            "price_link.*recomputed",
        ),
        ({"params": {"nonsense": 1}}, "spec.params"),
        (
            {"price_link": "none", "inputs": ["US.macro.DGS10"], "source_note": " \t"},
            "none.*source_note",
        ),
    ],
)
def test_invalid_signal_spec(
    changes: dict,
    rule: str,
    family: Family,
    spec: SignalSpec,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal = ExampleSignal(replace(spec, **changes), pl.DataFrame())
    monkeypatch.setitem(SIGNALS, KEY, lambda *_: signal)
    with pytest.raises(SignalError, match=rule):
        signal_for(family, family.variants[0], config)


@pytest.mark.parametrize(
    ("price_link", "inputs"),
    [
        ("recompute", [SERIES]),
        ("linked", [SERIES, "US.macro.DGS10"]),
        ("none", ["US.macro.DGS10", "XAU.spot.dukascopy"]),
    ],
)
def test_valid_price_link(
    price_link: str,
    inputs: list[str],
    family: Family,
    spec: SignalSpec,
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = family.variants[0].params
    signal = ExampleSignal(
        replace(spec, price_link=price_link, inputs=inputs, params=params), pl.DataFrame()
    )
    monkeypatch.setitem(SIGNALS, KEY, lambda *_: signal)
    assert signal_for(family, family.variants[0], config) is signal


def test_none_refuses_price_observation(
    family: Family, spec: SignalSpec, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    family = replace(family, instrument="XAU", outcome={"series": "XAU.spot.dukascopy"})
    signal = ExampleSignal(
        replace(spec, price_link="none", inputs=["XAU.monthly_context.worldbank"]),
        pl.DataFrame(),
    )
    monkeypatch.setitem(SIGNALS, KEY, lambda *_: signal)
    with pytest.raises(SignalError, match="none.*price series.*XAU"):
        signal_for(family, family.variants[0], config)


def test_detector_for(family: Family, monkeypatch: pytest.MonkeyPatch) -> None:
    def detector(bars: pl.DataFrame, direction: str) -> pl.DataFrame:
        return bars

    family = replace(family, claim_type="timing_window", outcome={"detector": TURN})
    monkeypatch.setitem(DETECTORS, TURN, detector)
    assert detector_for(family) is detector


@pytest.mark.parametrize(
    ("outcome", "rule"),
    [
        ({}, r"outcome\.detector.*name@version"),
        ({"detector": 1}, r"outcome\.detector.*name@version"),
        ({"detector": TURN}, r"outcome\.detector.*unknown.*test\.turn@1"),
    ],
)
def test_invalid_detector(family: Family, outcome: dict, rule: str) -> None:
    family = replace(family, claim_type="timing_window", outcome=outcome)
    with pytest.raises(DetectorError, match=rule):
        detector_for(family)


def test_load_inputs_respects_dev_holdout(
    holdout_data_root: Path, config: Config, spec: SignalSpec
) -> None:
    series_id, observation_id = "BTC.spot.test", "US.macro.TEST"
    btc = config.instruments["BTC"]
    config = replace(
        config,
        instruments={
            **config.instruments,
            "BTC": replace(btc, series={series_id: replace(btc.series[SERIES], id=series_id)}),
        },
        observations={
            **config.observations,
            observation_id: replace(config.observations["US.macro.DGS10"], id=observation_id),
        },
    )
    cutoff = datetime(2022, 1, 1, tzinfo=UTC)
    spec = replace(spec, inputs=[series_id, observation_id])
    live = load_inputs(DataAccess("live", holdout_data_root), config, spec)
    dev = load_inputs(DataAccess("dev", holdout_data_root), config, spec)

    assert list(dev) == spec.inputs
    assert dev[series_id]["timeframe"].to_list() == ["1w"]
    assert dev[series_id]["available_at"].to_list() == [datetime(2021, 12, 27, 0, 15, tzinfo=UTC)]
    assert dev[observation_id]["available_at"].to_list() == [datetime(2021, 12, 31, 12, tzinfo=UTC)]
    for series_id, frame in live.items():
        assert frame.filter(pl.col("available_at") >= cutoff).height > 0
        assert_frame_equal(
            dev[series_id], frame.filter(pl.col("available_at") < cutoff), check_exact=True
        )


@pytest.mark.parametrize(
    ("series_id", "rule"),
    [
        ("unknown", "unknown input series.*unknown"),
        (SERIES, "empty.*BTC.spot.bitstamp"),
        ("US.macro.CPIAUCSL", "empty.*US.macro.CPIAUCSL"),
    ],
)
def test_invalid_input_read(
    holdout_data_root: Path, config: Config, spec: SignalSpec, series_id: str, rule: str
) -> None:
    with pytest.raises(SignalError, match=rule):
        load_inputs(DataAccess("dev", holdout_data_root), config, replace(spec, inputs=[series_id]))


@pytest.mark.parametrize(
    ("kind", "values", "dtype"),
    [
        ("event", [True, None, False], pl.Boolean),
        ("window", [True, False, None], pl.Boolean),
        ("state", [None, True, False], pl.Boolean),
        ("score", [0.5, 0.0, 1.0], pl.Float32),
    ],
)
def test_compute_signal_sorts_stably(
    spec: SignalSpec, kind: str, values: list[object], dtype: pl.DataType
) -> None:
    first = TIME if kind in ("event", "window") else TIME - timedelta(minutes=1)
    frame = pl.DataFrame(
        {
            "available_at": [NEXT, TIME, first],
            "value": pl.Series(values, dtype=dtype),
            "marker": [3, 1, 2],
        }
    )
    if kind == "window":
        frame = frame.with_columns(
            window_from=pl.lit(1, dtype=pl.UInt8), window_to=pl.lit(3, dtype=pl.Int16)
        )
    signal = ExampleSignal(replace(spec, kind=kind), frame)
    order = [1, 2, 0] if kind in ("event", "window") else [2, 1, 0]
    assert_frame_equal(compute_signal(signal, {}), frame[order], check_exact=True)


@pytest.mark.parametrize(
    ("kind", "columns", "rule"),
    [
        ("event", {"value": [True]}, "available_at.*UTC datetime"),
        ("event", {"available_at": [TIME.date()], "value": [True]}, "available_at.*UTC datetime"),
        (
            "event",
            {"available_at": [TIME.replace(tzinfo=None)], "value": [True]},
            "available_at.*UTC datetime",
        ),
        (
            "event",
            {
                "available_at": pl.Series([TIME], dtype=pl.Datetime("us", "Asia/Tokyo")),
                "value": [True],
            },
            "available_at.*UTC datetime",
        ),
        (
            "event",
            {"available_at": pl.Series([None], dtype=STAMP), "value": [True]},
            "available_at.*null",
        ),
        ("event", {"available_at": [TIME]}, "value.*Boolean"),
        ("event", {"available_at": [TIME], "value": [1]}, "value.*Boolean"),
        ("state", {"available_at": [TIME], "value": ["true"]}, "value.*Boolean"),
        ("window", {"available_at": [TIME], "value": [0.1]}, "value.*Boolean"),
        ("score", {"available_at": [TIME]}, "value.*float"),
        ("score", {"available_at": [TIME], "value": [1]}, "value.*float"),
        (
            "score",
            {"available_at": [TIME], "value": pl.Series([None], dtype=pl.Float64)},
            "value.*null",
        ),
        ("score", {"available_at": [TIME], "value": [float("nan")]}, "value.*finite"),
        ("score", {"available_at": [TIME], "value": [float("inf")]}, "value.*finite"),
        ("score", {"available_at": [TIME], "value": [-float("inf")]}, "value.*finite"),
        ("score", {"available_at": [TIME], "value": [-0.1]}, r"value.*\[0, 1\]"),
        ("score", {"available_at": [TIME], "value": [1.1]}, r"value.*\[0, 1\]"),
        (
            "window",
            {"available_at": [TIME], "value": [True], "window_to": [3]},
            "window_from.*integer",
        ),
        (
            "window",
            {"available_at": [TIME], "value": [True], "window_from": [1]},
            "window_to.*integer",
        ),
        (
            "window",
            {"available_at": [TIME], "value": [True], "window_from": [1.0], "window_to": [3]},
            "window_from.*integer",
        ),
        (
            "window",
            {"available_at": [TIME], "value": [True], "window_from": [1], "window_to": [True]},
            "window_to.*integer",
        ),
        ("state", {"available_at": [TIME, TIME], "value": [True, False]}, "available_at.*unique"),
        ("score", {"available_at": [TIME, TIME], "value": [0.0, 1.0]}, "available_at.*unique"),
    ],
)
def test_compute_signal_rejects_malformed_output(
    spec: SignalSpec, kind: str, columns: dict, rule: str
) -> None:
    signal = ExampleSignal(replace(spec, kind=kind), pl.DataFrame(columns))
    with pytest.raises(SignalError, match=rule):
        compute_signal(signal, {})


def test_compute_signal_accepts_empty_typed_output(spec: SignalSpec) -> None:
    frame = pl.DataFrame(schema={"available_at": STAMP, "value": pl.Boolean})
    assert_frame_equal(compute_signal(ExampleSignal(spec, frame), {}), frame, check_exact=True)


def test_signal_cannot_change_the_registered_params(
    family: Family, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant = Variant("v9", {"windows": [1, 2]})

    def build(params: Mapping[object, object], *_: str) -> Signal:
        assert params == variant.params
        windows = params["windows"]
        assert isinstance(windows, list)
        windows.append(3)
        raise SignalError("stop after the change")

    monkeypatch.setitem(SIGNALS, family.signal, build)
    with pytest.raises(SignalError, match="stop after"):
        signal_for(family, variant, config)
    assert variant.params == {"windows": [1, 2]}
