from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import duckdb
import polars as pl
import pytest
from chartbook.test_overlays import (
    bars,
    check_inputs,
    cycle_bars,
    record_verdict,
    utc,
)
from chartbook.test_overlays import publish as publish_overlay
from test_chartbook_page import (
    AS_OF,
    SERIES,
    _assert_browser_reset,
    _scenario_widgets,
    draw_page,
    field,
    save_button,
    save_replay_scenario,
)
from test_chartbook_page import isolate_plotly_theme as isolate_plotly_theme
from test_chartbook_page import repo as repo
from test_chartbook_page import store as store

from tt.chartbook.overlays import overlay_choices
from tt.chartbook.scenarios import (
    Branch,
    Invalidation,
    Resolution,
    Scenario,
    ScenarioSignal,
    ScenarioStore,
    Target,
)
from tt.registry import Registry
from tt.registry.families import family_path, family_sha256, load_family, lock_family
from tt.store import snapshot
from tt.store.manifest import Manifest

# Importing Streamlit changes Plotly's global theme, so tests import it only when they run.
if TYPE_CHECKING:
    from streamlit.testing.v1 import AppTest

NOW = utc("2026-12-31")
DAY = timedelta(days=1)
BUSY = "The database is in use by another command. Try again in a moment."
DOWNLOADS_UNUSED = "None of the failed downloads is used by the methods below."


def add_inputs(repo: Path, sid: str) -> None:
    (repo / "data/curated/snapshots" / sid / "inputs.json").write_text(
        '{"raw":[{"file":"20261230T000000000000Z.csv"}]}'
    )


@pytest.fixture(autouse=True)
def methods_clock(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add_inputs(repo, "snapA")
    from tt.dashboard import chartbook

    monkeypatch.setattr(chartbook, "now", lambda: NOW)


@pytest.fixture
def registry(repo: Path) -> Registry:
    return Registry(repo / "data/tt.duckdb")


@pytest.fixture
def daily_scenario(repo: Path) -> Scenario:
    end = NOW - DAY
    sid = "6439f419abcdef"
    chart = bars(end - DAY, "1d", [(101, 99, 100)])
    publish_overlay(repo, chart.with_columns(available_at=pl.lit(end)), sid=sid)
    add_inputs(repo, sid)
    return Scenario(
        end,
        "owner",
        "BTC",
        SERIES,
        "1d",
        sid,
        end,
        "manual",
        "watch the range",
        (),
        (
            Branch(
                "primary",
                True,
                Invalidation("low", "below", "1d", price=90),
                (Target(price=120),),
                NOW + DAY,
            ),
        ),
    )


def choose_methods(page: AppTest) -> AppTest:
    assert page.radio(key="mode").options == ["Draw", "Replay", "Methods"]
    page.radio(key="mode").set_value("Methods").run()
    assert not page.exception
    assert page.title[0].value == "Methods"
    return page


def evidence(page: AppTest) -> dict[str, dict[str, list[dict[str, str]]]]:
    from streamlit.testing.v1.element_tree import Dataframe, Header, Subheader

    sections: dict[str, dict[str, list[dict[str, str]]]] = {}
    section = family = ""
    for item in page.main:
        if isinstance(item, Header):
            section = item.value
        elif isinstance(item, Subheader):
            family = item.value.split()[0]
        elif isinstance(item, Dataframe):
            sections.setdefault(section, {})[family] = item.value.to_dict("records")
    return sections


def test_draw_default_and_untested_families() -> None:
    page = draw_page()
    assert page.radio(key="mode").value == "Draw"
    choose_methods(page)
    assert [item.value for item in page.subheader] == [
        "F0001 · cost basis",
        "F0002 · cycle lows",
        "F0003 · range reclaim",
    ]
    assert not {"cost basis", "cycle lows", "range reclaim"}.intersection(
        item.value for item in page.text
    )
    assert DOWNLOADS_UNUSED not in [item.value for item in page.text]
    found = evidence(page)
    assert set(found) == {"Unvalidated"}
    assert list(found["Unvalidated"]) == ["F0001", "F0002", "F0003"]
    assert all(
        row["Verdict"] == "not tested yet" for rows in found["Unvalidated"].values() for row in rows
    )
    assert any("No method has a supported verdict yet." == item.value for item in page.info)


def test_variants_split_by_visible_verdict(repo: Path, registry: Registry) -> None:
    family = load_family(family_path(repo, "F0003"))
    record_verdict(registry, family, "supported-v1", "dev", "supported")
    record_verdict(
        registry,
        replace(family, variants=(family.variants[1],)),
        "unvalidated-v2",
        "dev",
        "not_supported",
    )
    page = choose_methods(draw_page())
    assert [item.value for item in page.subheader].count("F0003 · range reclaim") == 2
    found = evidence(page)
    assert list(found["Supported"]) == ["F0003"]
    (supported,) = found["Supported"]["F0003"]
    assert supported["Cases (minimum)"] == "– (10)"
    assert supported["Tests counted"] == "–"
    assert [(row["Variant"], row["Verdict"]) for row in found["Supported"]["F0003"]] == [
        ("v1", "supported")
    ]
    assert [(row["Variant"], row["Verdict"]) for row in found["Unvalidated"]["F0003"]] == [
        ("v2", "not supported")
    ]


def test_stored_evidence_formats_exactly(repo: Path, registry: Registry) -> None:
    path = family_path(repo, "F0001")
    record_verdict(registry, load_family(path), "cost-basis-run", "dev", "not_supported")
    with registry._connection() as conn:
        conn.execute("UPDATE runs SET family_sha256 = ?", [family_sha256(path)])
        conn.execute(
            "UPDATE verdicts SET effect = 0.0644, ci_low = -0.0376, ci_high = 0.1659, "
            "q_value = 0.8856, n_tests = 5, n_independent = 19"
        )
    page = choose_methods(draw_page())
    (row,) = evidence(page)["Unvalidated"]["F0001"]
    expected = {
        "Variant": "v1",
        "Verdict": "not supported",
        "Stage": "development",
        "Effect": "+6.4 points",
        "95% range": "-3.8 to +16.6",
        "Minimum effect": "5.0 points",
        "Cases (minimum)": "19 (15)",
        "q (limit)": "0.886 (0.10)",
        "Tests counted": "5",
        "Run id": "cost-basis-run",
        "Settings": "–",
    }
    assert row == expected
    for table in page.dataframe:
        assert list(table.value.columns) == list(expected)


def test_unfinished_confirmation_does_not_change_page(repo: Path, registry: Registry) -> None:
    family = load_family(family_path(repo, "F0003"))
    lock_family(registry, repo, family.id, NOW)
    record_verdict(registry, family, "development", "dev", "supported")
    page = choose_methods(draw_page())
    before = evidence(page)
    assert before["Supported"]["F0003"][0]["Run id"] == "development"
    record_verdict(registry, family, "confirmation", "confirm", "not_supported")
    page.run()
    assert not page.exception
    assert evidence(page) == before


def test_broken_family_yaml_leaves_others_visible(repo: Path) -> None:
    path = family_path(repo, "F0003")
    path.write_text("id: [")
    page = choose_methods(draw_page())
    assert list(evidence(page)["Unvalidated"]) == ["F0001", "F0002"]
    assert any(path.name in item.value and "id: [" in item.value for item in page.text)
    assert page.subheader[-1].value == "F0003"


@pytest.mark.parametrize("input_issue", [None, "failed", "empty", "error"])
def test_failed_gold_download_and_method_coverage(repo: Path, input_issue: str | None) -> None:
    sid = "12345678abcdef"
    chart = bars(utc("2026-12-21"), "1w", [(101, 99, 100)])
    _, observations = check_inputs()
    observations = observations.with_columns(
        period_end=pl.lit(date(2026, 12, 29)), available_at=pl.lit(NOW)
    )
    publish_overlay(repo, chart, observations, sid=sid)
    add_inputs(repo, sid)
    manifest = Manifest(repo / "data/tt.duckdb")
    manifest.record_error("dukascopy", "XAU.spot.dukascopy", NOW, "https://example.com", "failed")
    path = family_path(repo, "F0003")
    if input_issue == "failed":
        manifest.record_error(
            "coinmetrics", "BTC.onchain.coinmetrics", NOW, "https://example.com", "failed"
        )
    elif input_issue == "empty":
        path.write_text(path.read_text().replace("donalt.range_reclaim@1", "donalt.unknown@1"))
    elif input_issue == "error":
        path.write_text("id: [")

    page = choose_methods(draw_page())
    assert any("XAU.spot.dukascopy" in item.value for item in page.warning)
    texts = [item.value for item in page.text]
    assert any("12345678" in item and "24.0 hours" in item for item in texts)
    own_data = (
        "Its own data: BTC.spot.bitstamp to 2026-12-27 · BTC.onchain.coinmetrics to 2026-12-29"
    )
    suffix = " (latest download failed)" if input_issue == "failed" else ""
    assert own_data + suffix in texts
    assert (DOWNLOADS_UNUSED in texts) == (input_issue is None)
    assert any("latest download failed" in item for item in texts) == (input_issue == "failed")


def test_scenario_branch_states(store: ScenarioStore, daily_scenario: Scenario) -> None:
    store.save(daily_scenario)
    (branch,) = daily_scenario.branches
    store.save(replace(daily_scenario, branches=(replace(branch, expiry=NOW),)))
    store.save(replace(daily_scenario, as_of=daily_scenario.as_of - timedelta(hours=1)))
    hit = store.save(daily_scenario)
    end = NOW - DAY
    assert store.record_resolution(
        hit, 0, Resolution("target_hit", "1d", end - DAY, end, 120, daily_scenario.snapshot_id, NOW)
    )
    page = choose_methods(draw_page())
    cards = page.main.container
    assert len(cards) == 4
    states = [
        "target hit at 120 (1d bar ending 2026-12-30 00:00 UTC, snapshot 6439f419)",
        "practice, replay only",
        "open, past its expiry: run tt scenarios resolve",
        "open",
    ]
    for position, (card, state) in enumerate(zip(cards, states, strict=True)):
        scenario_id = f"S{4 - position:04}"
        drawn = f"{scenario_id} · drawn 2026-12-30 · {SERIES} 1d"
        as_of = "2026-12-29" if position == 1 else "2026-12-30"
        expiry = "2026-12-30" if position == 2 else "2026-12-31"
        assert card.proto.flex_container.border
        assert [item.value for item in card.text] == [
            f"{drawn} · as of {as_of}",
            "watch the range",
            f"primary: {state} · invalidation 1d low below 90 · targets 120 · expires {expiry}",
        ]
        assert card.button[0].key == f"open_replay_{scenario_id}"


def test_scenario_prices_and_blank_thesis(store: ScenarioStore, daily_scenario: Scenario) -> None:
    (branch,) = daily_scenario.branches
    branch = replace(
        branch,
        invalidation=replace(branch.invalidation, price=0.00000012345678),
        targets=(Target(price=0.65432149), Target(price=48248), Target(price=49435.01156110987)),
    )
    store.save(replace(daily_scenario, branches=(branch,), thesis="  "))
    page = choose_methods(draw_page())
    (card,) = page.main.container
    assert [item.value for item in card.text] == [
        f"S0001 · drawn 2026-12-30 · {SERIES} 1d · as of 2026-12-30",
        "primary: open · invalidation 1d low below 0.000000123457 · "
        "targets 0.654321, 48,248, 49,435.01 · expires 2026-12-31",
    ]


@pytest.mark.parametrize("family_error", [False, True])
def test_scenario_heading_and_saved_signal_line(
    repo: Path, store: ScenarioStore, family_error: bool
) -> None:
    save_replay_scenario(store)
    manual = store.get("S0001")
    choice = next(item for item in overlay_choices(repo, SERIES, "1w") if item.family_id == "F0003")
    signal = ScenarioSignal(choice, manual.as_of)
    store.save(replace(manual, scenario_id=None, signal=signal))
    if family_error:
        family_path(repo, "F0003").write_text("id: [")
    page = choose_methods(draw_page())
    assert [item.value for item in page.subheader][-2:] == [
        "F0003" if family_error else "F0003 · range reclaim",
        "Other",
    ]
    assert page.main.container[0].text[2].value == "from F0003 v1 · unvalidated"


def test_open_older_scenario_in_replay(store: ScenarioStore) -> None:
    save_replay_scenario(store)
    save_replay_scenario(store, AS_OF + DAY)
    page = choose_methods(draw_page())
    assert [button.key for button in page.button] == ["open_replay_S0002", "open_replay_S0001"]
    page.button(key="open_replay_S0001").click().run()
    assert not page.exception
    assert page.radio(key="mode").value == "Replay"
    assert page.selectbox(key="scenario_pick").value == "S0001"


def test_layout_and_log_scale_across_views(
    store: ScenarioStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import streamlit as st

    save_replay_scenario(store)
    layouts: list[str] = []
    set_page_config = st.set_page_config

    def record_layout(*, layout: Literal["centered", "wide"]) -> None:
        layouts.append(layout)
        set_page_config(layout=layout)

    monkeypatch.setattr(st, "set_page_config", record_layout)
    page = draw_page()
    log_scale_id = page.sidebar.checkbox(key="log_scale").id
    page.sidebar.checkbox(key="log_scale").uncheck().run()
    round_trip(page, via_replay=True)
    assert layouts == ["centered", "centered", "wide", "centered", "centered"]
    assert page.sidebar.checkbox(key="log_scale").id == log_scale_id
    # Streamlit logs this once per process and widget; the timeframe control has its own.
    assert not page.warning
    assert 'widget with key "log_scale"' not in caplog.text


def round_trip(page: AppTest, via_replay: bool) -> None:
    choose_methods(page)
    assert page.checkbox(key="log_scale").proto.disabled
    assert not page.checkbox(key="log_scale").value
    if via_replay:
        page.button(key="open_replay_S0001").click().run()
        assert page.radio(key="mode").value == "Replay"
        assert not page.checkbox(key="log_scale").value
    page.radio(key="mode").set_value("Draw").run()
    assert not page.exception
    assert not page.checkbox(key="log_scale").proto.disabled
    assert not page.checkbox(key="log_scale").value


@pytest.mark.parametrize("via_replay", [False, True])
def test_full_manual_form_survives_methods(store: ScenarioStore, via_replay: bool) -> None:
    from tt.chartbook.scenarios import Anchor

    save_replay_scenario(store)
    page = draw_page()
    page.session_state["draft_anchors"] = [Anchor("L1", "level", "support", None, 80.0)]
    page.run()
    page.checkbox(key="log_scale").uncheck().run()
    values: dict[str, object] = dict(
        method="owner method", thesis="wait for close", add_alternate=True
    )
    for prefix in ("primary", "alternate"):
        primary = prefix == "primary"
        for name, value in dict(
            label=f"my {prefix}",
            field="low" if primary else "high",
            op="below" if primary else "above",
            timeframe="1d" if primary else "1M",
            ref="L1" if primary else "price",
            price=75.0 if primary else 130.0,
            targets="120, 125" if primary else "85, 80",
            expiry=date(2021, 8, 11) if primary else date(2021, 9, 15),
        ).items():
            values[f"{prefix}_{name}"] = value
    widgets = _scenario_widgets(page)
    assert values.keys() == widgets.keys()
    previous_ids = {name: widget.id for name, widget in widgets.items()}
    for name, value in values.items():
        widgets[name].set_value(value)

    round_trip(page, via_replay)

    widgets = _scenario_widgets(page)
    for name, value in values.items():
        _assert_browser_reset(widgets[name], previous_ids[name], value)
    assert [scenario.scenario_id for scenario in store.list()] == ["S0001"]


@pytest.mark.parametrize("via_replay", [False, True])
def test_open_signal_draft_survives_methods(
    repo: Path, store: ScenarioStore, via_replay: bool
) -> None:
    save_replay_scenario(store)
    path = family_path(repo, "F0002")
    path.write_text(path.read_text().replace("min_past_cycles: 10", "min_past_cycles: 2"))
    publish_overlay(repo, cycle_bars(utc("2021-01-01")), sid="cycle-draft")
    add_inputs(repo, "cycle-draft")
    page = draw_page()
    page.sidebar.radio(key="timeframe").set_value("1d").run()
    page.sidebar.selectbox(key="overlay_method").set_value("F0002 v1").run()
    page.button(key="start_signal_button").click().run()
    anchors = page.session_state["draft_anchors"]
    signal = page.session_state["signal_draft"]
    expiry = page.date_input(key=field(page, "primary_expiry")).value
    page.checkbox(key="log_scale").uncheck()
    page.text_area(key=field(page, "thesis")).set_value("owner's notes")
    page.checkbox(key=field(page, "add_alternate")).check()
    page.selectbox(key=field(page, "alternate_ref")).set_value("L1")
    page.text_input(key=field(page, "alternate_targets")).set_value("150")
    save_button(page).click().run()
    assert page.error

    round_trip(page, via_replay)

    assert page.radio(key="timeframe").value == "1d"
    assert page.sidebar.selectbox(key="overlay_method").value == "F0002 v1"
    assert page.session_state["draft_anchors"] == anchors
    assert page.session_state["signal_draft"] == signal
    assert page.selectbox(key=field(page, "primary_ref")).value == "L1"
    assert page.date_input(key=field(page, "primary_expiry")).value == expiry
    assert page.text_area(key=field(page, "thesis")).value == "owner's notes"
    assert page.checkbox(key=field(page, "add_alternate")).value
    assert page.selectbox(key=field(page, "alternate_ref")).value == "L1"
    assert page.text_input(key=field(page, "alternate_targets")).value == "150"


def test_no_snapshot_or_scenarios(repo: Path, store: ScenarioStore) -> None:
    (repo / "data/curated/CURRENT").unlink()
    page = choose_methods(draw_page())
    assert any("tt data update" in item.value for item in page.info)
    assert any("No saved scenarios yet." == item.value for item in page.info)
    assert list(evidence(page)["Unvalidated"]) == ["F0001", "F0002", "F0003"]
    save_replay_scenario(store)
    page.run()
    assert not page.exception
    assert page.button(key="open_replay_S0001").label == "Open in Replay"


@pytest.mark.parametrize("source", ["registry", "snapshot"])
def test_busy_database_has_friendly_error(monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    def registry_busy(*args: object) -> None:
        raise duckdb.IOException("busy")

    def status_busy(*args: object) -> None:
        raise RuntimeError("busy")

    page = draw_page()
    if source == "registry":
        monkeypatch.setattr(Registry, "_connection", registry_busy)
    else:
        monkeypatch.setattr(snapshot, "status", status_busy)
    choose_methods(page)
    assert [item.value for item in page.error] == [BUSY]


def test_unreadable_current_snapshot_only_affects_data(repo: Path, store: ScenarioStore) -> None:
    save_replay_scenario(store)
    snapshot.publish(repo / "data", "missing")
    page = choose_methods(draw_page())
    assert any("snapshot" in item.value.lower() for item in [*page.error, *page.text])
    assert list(evidence(page)["Unvalidated"]) == ["F0001", "F0002", "F0003"]
    assert page.button(key="open_replay_S0001").label == "Open in Replay"


def test_thesis_is_literal(store: ScenarioStore, daily_scenario: Scenario) -> None:
    thesis = "# *x* $1$"
    store.save(replace(daily_scenario, thesis=thesis))
    page = choose_methods(draw_page())
    assert thesis in [item.value for item in page.text]


def test_methods_leaves_rows_unchanged(
    repo: Path, registry: Registry, store: ScenarioStore, daily_scenario: Scenario
) -> None:
    family = load_family(family_path(repo, "F0003"))
    record_verdict(registry, family, "reclaim-run", "dev", "supported")
    sid = store.save(daily_scenario)
    end = NOW - DAY
    assert store.record_resolution(
        sid, 0, Resolution("target_hit", "1d", end - DAY, end, 120, daily_scenario.snapshot_id, NOW)
    )

    def rows() -> list[list[tuple]]:
        tables = ("scenarios", "scenario_branches", "scenario_resolutions", "verdicts", "runs")
        with registry._connection() as conn:
            return [
                conn.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall() for table in tables
            ]

    before = rows()
    choose_methods(draw_page()).run()
    assert rows() == before
