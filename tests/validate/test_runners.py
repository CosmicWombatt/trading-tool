from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest
from test_end_to_end import CLAIMS, SERIES, FixtureSignal, make_family, publish_bars, register

from tt.access import DataAccess
from tt.config import load_config
from tt.detect import detector_for
from tt.registry.runs import NoEngineError, RunOutput, runner_for
from tt.signals import compute_signal, load_inputs, signal_for
from tt.validate.event import compare_event
from tt.validate.families import ComparatorError
from tt.validate.state import compare_states
from tt.validate.strategy import compare_strategy
from tt.validate.timing import compare_windows

ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize("claim", CLAIMS)
def test_runner_matches_direct_comparator(tmp_path, monkeypatch, claim: str) -> None:
    register(monkeypatch, claim)
    start, end = date(2019, 1, 1), date(2021, 12, 31)
    data_root = tmp_path / "data"
    publish_bars(data_root, "S1", date(2018, 1, 1), date(2022, 1, 2))
    access = DataAccess("dev", data_root)
    config = load_config(ROOT)
    family = make_family(claim)
    variant = family.variants[0]
    signal = signal_for(family, variant, config)
    inputs = load_inputs(access, config, signal.spec)
    decisions = compute_signal(signal, inputs)
    first = datetime(2019, 1, 1, tzinfo=UTC)
    until = datetime(2022, 1, 1, tzinfo=UTC)
    seed = 4321
    trades = ()
    if claim == "event":
        expected = compare_event(access, config, family, decisions, first, until, seed)
    elif claim == "timing_window":
        turns = detector_for(family)(access.bars(SERIES, "1d"), "low")
        expected = compare_windows(access, config, family, decisions, turns, first, until, seed)
    elif claim == "state_filter":

        def recompute(bars: pl.DataFrame) -> pl.DataFrame:
            return compute_signal(signal, {SERIES: bars})

        expected = compare_states(
            access,
            config,
            family,
            decisions,
            first,
            until,
            seed,
            price_link="recompute",
            recompute=recompute,
        )
    else:
        expected, trades = compare_strategy(access, config, family, decisions, first, until, seed)

    result = runner_for(family)(access, family, variant, config, start, end, seed)
    assert result == RunOutput(expected.metrics(SERIES), trades)


def test_scenario_record_has_no_runner() -> None:
    with pytest.raises(NoEngineError, match="forward evidence"):
        runner_for(make_family("scenario_record"))


def test_recomputing_a_volume_dependent_state_is_refused(tmp_path, monkeypatch) -> None:
    register(monkeypatch, "state_filter")
    family = make_family("state_filter")
    data_root = tmp_path / "data"
    publish_bars(data_root, "S1", date(2021, 12, 1), date(2022, 1, 2))

    def uses_volume(self: FixtureSignal, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return data[SERIES].select("available_at", value=pl.col("volume").is_not_null())

    monkeypatch.setattr(FixtureSignal, "compute", uses_volume)
    with pytest.raises(ComparatorError, match="must reproduce the supplied states"):
        runner_for(family)(
            DataAccess("dev", data_root),
            family,
            family.variants[0],
            load_config(ROOT),
            date(2021, 12, 1),
            date(2021, 12, 31),
            7,
        )


def test_timing_passes_high_direction_to_detector(tmp_path, monkeypatch) -> None:
    from dataclasses import replace

    from tt.detect import DETECTORS

    register(monkeypatch, "timing_window")
    data_root = tmp_path / "data"
    publish_bars(data_root, "S1", date(2021, 10, 1), date(2022, 1, 2))
    family = make_family("timing_window")
    family = replace(family, outcome={**family.outcome, "direction": "high"})
    observed = []

    def detect(bars: pl.DataFrame, direction: str) -> pl.DataFrame:
        observed.append(direction)
        return bars.head(0).select("bar_end", pl.col("available_at").alias("confirmed_at"))

    monkeypatch.setitem(DETECTORS, "test.turns@1", detect)
    runner_for(family)(
        DataAccess("dev", data_root),
        family,
        family.variants[0],
        load_config(ROOT),
        date(2021, 10, 1),
        date(2021, 12, 31),
        7,
    )
    assert observed == ["high"]
