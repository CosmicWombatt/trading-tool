import json
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from chartbook.test_overlays import (
    CHECK,
    CYCLE,
    NOW,
    RANGE,
    bars,
    check_inputs,
    choice,
    cycle_bars,
    mark_confirmed,
    publish,
    range_bars,
    utc,
)
from chartbook.test_overlays import config as config
from chartbook.test_overlays import repo as repo

from tt.access import DataAccess
from tt.chartbook.chart import build_replay_figure
from tt.chartbook.drafts import draft_from_signal
from tt.chartbook.overlays import build_overlay
from tt.chartbook.replay import replay_overlay, replay_window
from tt.chartbook.scenarios import Branch, Scenario, ScenarioSignal, ScenarioStore, Target
from tt.config import Config, load_config
from tt.registry import Registry
from tt.registry.families import family_path, lock_family


def _store(repo: Path, config: Config) -> ScenarioStore:
    settings = config.settings
    return ScenarioStore(repo / "data/tt.duckdb", settings.holdout_start, settings.holdout_end)


def _save(
    repo: Path,
    config: Config,
    access: DataAccess,
    signal: str,
    as_of: datetime,
) -> Scenario:
    selected = choice(repo, signal)
    overlay = build_overlay(access, config, selected, as_of)
    draft = draft_from_signal(overlay, overlay.signals[-1])
    rule = draft.invalidation
    assert rule is not None
    targets = draft.targets or (Target(price=150 if rule.op == "below" else 80),)
    setup = Scenario(
        NOW,
        "owner",
        "BTC",
        selected.series_id,
        selected.timeframe,
        access.snapshot_id,
        as_of,
        draft.method,
        "test replay",
        draft.anchors,
        (Branch("primary", True, rule, targets, draft.expiry),),
        signal=ScenarioSignal(selected, overlay.signals[-1].signal_at),
    )
    store = _store(repo, config)
    return store.get(store.save(setup))


def _replay_figures(repo: Path, scenario_id: str) -> list[str]:
    config = load_config(repo)
    setup = _store(repo, config).get(scenario_id)
    access = DataAccess("live", repo / "data", setup.snapshot_id)
    prices = access.bars(setup.series_id, setup.timeframe)
    _, hidden = replay_window(prices, setup.as_of)
    figures = []
    for step in range(hidden + 1):
        visible, _ = replay_window(prices, setup.as_of, step)
        overlay = replay_overlay(access, config, setup, visible)
        assert overlay is not None and overlay.signals
        cutoff = max(setup.as_of, visible["available_at"][-1])
        assert all(point.signal_at <= cutoff for point in overlay.signals)
        figures.append(build_replay_figure(visible, setup, overlay, log_scale=True).to_json())
    return figures


@pytest.mark.parametrize("signal", [RANGE, CYCLE, CHECK])
def test_replay_is_byte_identical_after_reload_and_data_and_family_changes(
    repo: Path,
    config: Config,
    signal: str,
) -> None:
    observations = None
    if signal == RANGE:
        prices = pl.concat(
            [
                range_bars(),
                bars(utc("2021-10-04"), "1w", [(114, 96, 108), (116, 100, 112)]),
            ]
        )
        as_of = utc("2021-10-04 00:05")
    elif signal == CYCLE:
        prices = cycle_bars(utc("2021-01-01")).head(108)
        as_of = utc("2021-04-17 00:05")
    else:
        prices, observations = check_inputs()
        as_of = utc("2021-03-08 00:05")

    first = publish(repo, prices, observations)
    setup = _save(repo, config, first, signal, as_of)
    assert setup.scenario_id is not None and setup.signal is not None
    scenario_id = setup.scenario_id
    baseline = _replay_figures(repo, scenario_id)
    assert len(baseline) == 3
    assert baseline[0] != baseline[-1]

    output = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import json,sys; from pathlib import Path; "
            "from chartbook.test_replay_setup import _replay_figures; "
            "print(json.dumps(_replay_figures(Path(sys.argv[1]), sys.argv[2])))",
            str(repo),
            scenario_id,
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
    )
    assert json.loads(output) == baseline

    revised = prices.with_columns(pl.col("open", "high", "low", "close") * 2)
    assert publish(repo, revised, observations, sid="S2").snapshot_id != setup.snapshot_id
    assert _replay_figures(repo, scenario_id) == baseline

    path = family_path(repo, setup.signal.choice.family_id)
    content = path.read_text()
    changed = (
        content.replace("range_weeks: 2", "range_weeks: 3")
        .replace("min_past_cycles: 2", "min_past_cycles: 3")
        .replace("params: {}", "params: {changed: true}")
    )
    assert changed != content
    path.write_text(changed)
    assert _replay_figures(repo, scenario_id) == baseline

    path.unlink()
    assert _replay_figures(repo, scenario_id) == baseline


def test_replay_cutoff_and_holdout_overlay(repo: Path, config: Config) -> None:
    first = range_bars("2021-12-06")
    later = range_bars("2022-01-24")
    access = publish(repo, pl.concat([first, later]))
    as_of = utc("2021-12-13 00:05")
    setup = _save(repo, config, access, RANGE, as_of)
    prices = access.bars(setup.series_id, setup.timeframe)
    lock_family(Registry(repo / "data/tt.duckdb"), repo, "F0003", NOW)

    for confirmed in (False, True):
        if confirmed:
            mark_confirmed(Registry(repo / "data/tt.duckdb"))
        for step in range(later.height + 1):
            visible, _ = replay_window(prices, as_of, step)
            overlay = replay_overlay(access, config, setup, visible)
            assert overlay is not None
            expected = [as_of]
            if confirmed and step == later.height:
                expected.append(utc("2022-01-31 00:05"))
            assert [point.signal_at for point in overlay.signals] == expected
            figure = build_replay_figure(visible, setup, overlay, log_scale=True).to_plotly_json()
            assert list(figure["data"][0]["x"]) == visible["bar_start"].to_list()
            assert list(figure["data"][4]["x"]) == [
                stamp - timedelta(days=7, minutes=5) for stamp in expected
            ]


def test_replay_overlay_handles_tied_publication_times(repo: Path, config: Config) -> None:
    prices = pl.concat([range_bars(), range_bars("2021-10-25")])
    last_release = prices["available_at"][-1]
    # The second dip and reclaim are published together, but revealed one at a time.
    prices = prices.with_columns(
        pl.when(pl.col("bar_start") == utc("2021-10-18"))
        .then(pl.lit(last_release))
        .otherwise(pl.col("available_at"))
        .alias("available_at")
    )
    access = publish(repo, prices)
    setup = _save(repo, config, access, RANGE, utc("2021-10-04 00:05"))
    for step, expected in ((3, [setup.as_of]), (4, [setup.as_of, last_release])):
        visible, _ = replay_window(prices, setup.as_of, step)
        overlay = replay_overlay(access, config, setup, visible)
        assert overlay is not None
        assert [point.signal_at for point in overlay.signals] == expected
        figure = build_replay_figure(visible, setup, overlay, log_scale=True).to_plotly_json()
        assert len(figure["data"][0]["x"]) == 4 + step


def test_cycle_low_waits_for_its_confirming_bar_at_tied_publications(
    repo: Path, config: Config
) -> None:
    # An earlier low allows a setup to be saved from a window before the April low.
    earlier = bars(
        utc("2020-11-22"),
        "1d",
        [(low + 2, low, low + 1) for low in (100 + 2 * abs(i - 20) for i in range(40))],
    )
    low = utc("2021-04-01")
    confirmation = utc("2021-04-16")
    released = utc("2021-04-17 00:05")
    prices = pl.concat([earlier, cycle_bars(utc("2021-01-01"))]).with_columns(
        pl.when(pl.col("bar_start").is_between(low, confirmation))
        .then(pl.lit(released))
        .otherwise(pl.col("available_at"))
        .alias("available_at")
    )
    access = publish(repo, prices)
    setup = _save(repo, config, access, CYCLE, utc("2021-03-08 00:05"))
    base, _ = replay_window(prices, setup.as_of)
    for day in range(16):
        revealed_at = low + timedelta(days=day)
        step = prices.filter(pl.col("bar_start") <= revealed_at).height - base.height
        visible, _ = replay_window(prices, setup.as_of, step)
        assert visible["bar_start"][-1] == revealed_at
        overlay = replay_overlay(access, config, setup, visible)
        assert overlay is not None
        newly_confirmed = [item for item in overlay.lows if item.bar_start == low]
        new_windows = [point for point in overlay.signals if point.signal_at == released]
        assert bool(newly_confirmed) == bool(new_windows) == (day == 15)
        if day == 15:
            assert newly_confirmed[0].confirmed_at == released
            assert newly_confirmed[0].confirming_bar_start == confirmation
            assert new_windows[0].bar_start == confirmation
            assert new_windows[0].window is not None


def test_replay_unregistered_version_has_no_overlay(repo: Path, config: Config) -> None:
    access = publish(repo, range_bars())
    setup = _save(repo, config, access, RANGE, utc("2021-10-04 00:05"))
    assert setup.signal is not None
    setup = replace(
        setup,
        signal=replace(
            setup.signal, choice=replace(setup.signal.choice, signal="donalt.range_reclaim@999")
        ),
    )
    visible, _ = replay_window(access.bars(setup.series_id, setup.timeframe), setup.as_of)
    assert replay_overlay(access, config, setup, visible) is None
    figure = build_replay_figure(visible, setup, None, log_scale=True).to_plotly_json()
    assert len(figure["data"][0]["x"]) == 4
    assert [trace["name"] for trace in figure["data"][2:]] == ["L1", "L2"]
