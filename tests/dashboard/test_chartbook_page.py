import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copytree, rmtree
from typing import cast

import polars as pl
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import UnknownElement

from tt.access import DataAccess
from tt.chartbook.scenarios import Anchor, Branch, Invalidation, Scenario, ScenarioStore, Target
from tt.config import load_config
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src/tt/dashboard/app.py"
SERIES = "BTC.spot.bitstamp"
AS_OF = datetime(2021, 5, 10, 0, 5, tzinfo=UTC)


def publish(data_root: Path, snapshot_id: str, weeks: int) -> None:
    path = data_root / "curated/snapshots" / snapshot_id
    path.mkdir(parents=True)
    rows = []
    for index in range(weeks):
        start = datetime(2021, 4, 5, tzinfo=UTC) + timedelta(weeks=index)
        end = start + timedelta(weeks=1)
        close = 100 + index
        rows.append(
            {
                "series_id": SERIES,
                "timeframe": "1w",
                "bar_start": start,
                "bar_end": end,
                "label_date": start.date(),
                "open": close - 1,
                "high": close + 1,
                "low": close - 2,
                "close": close,
                "volume": 10,
                "available_at": end + timedelta(minutes=5),
                "quality": "single_source",
            }
        )
    pl.DataFrame(rows, schema=BARS_SCHEMA).write_parquet(path / "bars.parquet")
    (path / "quality.json").write_text('{"issues":[],"cross_checks":[]}\n')
    snapshot.publish(data_root, snapshot_id)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    copytree(ROOT / "config", tmp_path / "config")
    monkeypatch.chdir(tmp_path)
    publish(tmp_path / "data", "snapA", 10)
    return tmp_path


@pytest.fixture
def store(repo: Path) -> ScenarioStore:
    settings = load_config(repo).settings
    return ScenarioStore(repo / "data/tt.duckdb", settings.holdout_start, settings.holdout_end)


def save_replay_scenario(store: ScenarioStore, as_of: datetime = AS_OF) -> None:
    store.save(
        Scenario(
            created_at=as_of,
            author="owner",
            instrument="BTC",
            series_id=SERIES,
            timeframe="1w",
            snapshot_id="snapA",
            as_of=as_of,
            method="manual",
            thesis="test replay",
            anchors=(),
            branches=(
                Branch(
                    "primary",
                    True,
                    Invalidation("close", "below", "1w", price=90),
                    (Target(price=120),),
                    as_of + timedelta(days=90),
                ),
            ),
        )
    )


def replay() -> AppTest:
    page = AppTest.from_file(str(APP)).run()
    return page.radio(key="mode").set_value("Replay").run()


def assert_candles(page: AppTest, count: int) -> None:
    assert not page.exception
    (chart,) = page.get("plotly_chart")
    spec = json.loads(cast(UnknownElement, chart).proto.spec)
    assert len(spec["data"][0]["x"]) == count


def assert_hidden(page: AppTest, hidden: int) -> None:
    assert f"{hidden} later bars hidden" in [caption.value for caption in page.caption]
    assert_candles(page, 10 - hidden)


def test_draw_defaults(repo: Path) -> None:
    page = AppTest.from_file(str(APP)).run()
    assert not page.exception
    assert page.selectbox(key="series").value == SERIES
    assert page.radio(key="timeframe").value == "1w"
    assert page.checkbox(key="log_scale").value is True
    assert len(page.get("plotly_chart")) == 1


def test_save_without_anchors(
    repo: Path, store: ScenarioStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tt.dashboard import chartbook

    created_at = datetime(2026, 12, 9, tzinfo=UTC)
    monkeypatch.setattr(chartbook, "now", lambda: created_at)
    page = AppTest.from_file(str(APP)).run()
    page.text_area(key="thesis").set_value("test")
    page.number_input(key="primary_price").set_value(90.0)
    page.text_input(key="primary_targets").set_value("120")
    page.button(key="FormSubmitter:scenario-Save scenario").click().run()

    assert not page.exception
    assert any("S0001" in message.value for message in page.success)
    saved = store.get("S0001")
    assert saved.thesis == "test"
    assert saved.as_of == datetime(2021, 6, 14, 0, 5, tzinfo=UTC)
    assert saved.snapshot_id == "snapA"
    assert saved.instrument == "BTC"
    assert saved.created_at == created_at
    assert saved.created_at.utcoffset() == timedelta(0)
    assert saved.anchors == ()
    assert saved.branches[0].invalidation == Invalidation("close", "below", "1w", price=90)
    assert saved.branches[0].targets == (Target(price=120),)
    assert saved.branches[0].expiry == datetime(2021, 9, 12, 23, 59, 59, 999999, tzinfo=UTC)


def test_box_drawings_and_alternate_branch(
    repo: Path, store: ScenarioStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tt.dashboard import chartbook

    # AppTest exposes Plotly output but has no browser gesture API. Supply the
    # same event payload at the chart boundary and exercise the Streamlit form.
    original = st.plotly_chart
    boxes: list[dict] = []
    monkeypatch.setattr(chartbook, "now", lambda: datetime(2026, 12, 9, tzinfo=UTC))

    def plotly_chart(*args, **kwargs):
        event = original(*args, **kwargs)
        if kwargs.get("key") == "draw_chart":
            assert kwargs["on_select"] == "rerun"
            assert kwargs["selection_mode"] == "box"
            return {"selection": {"box": boxes}}
        return event

    monkeypatch.setattr(st, "plotly_chart", plotly_chart)
    page = AppTest.from_file(str(APP)).run()
    boxes.append({"x": ["2021-04-05", "2021-05-10"], "y": [10, 100]})
    page.run()
    assert page.number_input(key="anchor_low").value == 10
    assert page.number_input(key="anchor_high").value == 100
    page.text_input(key="anchor_label").set_value("support")
    page.number_input(key="anchor_low").set_value(80.0)
    page.button(key="FormSubmitter:add_anchor-Add drawing").click().run()
    assert not page.exception
    (zone,) = page.session_state["draft_anchors"]
    assert (zone.anchor_id, zone.label, zone.price_1, zone.price_2) == ("Z1", "support", 80, 100)
    boxes[0] = {"x": ["2021-04-12", "2021-05-17"], "y": [100, 1000]}
    page.run()
    page.radio(key="anchor_kind").set_value("level")
    assert page.number_input(key="anchor_price").value == 550
    page.button(key="FormSubmitter:add_anchor-Add drawing").click().run()
    assert not page.exception

    page.selectbox(key="primary_ref").set_value("Z1")
    page.text_input(key="primary_targets").set_value("L1, 120")
    page.checkbox(key="add_alternate").check()
    page.selectbox(key="alternate_field").set_value("high")
    page.selectbox(key="alternate_op").set_value("above")
    page.selectbox(key="alternate_ref").set_value("L1")
    page.text_input(key="alternate_targets").set_value("125, 130")
    page.button(key="FormSubmitter:scenario-Save scenario").click().run()
    assert not page.exception
    assert any("S0001" in message.value for message in page.success)
    assert page.session_state["draft_anchors"] == []
    saved = store.get("S0001")
    assert [(anchor.anchor_id, anchor.price_1) for anchor in saved.anchors] == [
        ("Z1", 80),
        ("L1", 550),
    ]
    assert saved.branches[0].invalidation.anchor_id == "Z1"
    assert saved.branches[0].targets == (Target(anchor_id="L1"), Target(price=120))
    assert saved.branches[1].invalidation == Invalidation("high", "above", "1w", anchor_id="L1")
    assert saved.branches[1].targets == (Target(price=125), Target(price=130))


def test_save_with_empty_targets_says_what_is_missing(repo: Path, store: ScenarioStore) -> None:
    page = AppTest.from_file(str(APP)).run()
    page.text_area(key="thesis").set_value("test")
    page.number_input(key="primary_price").set_value(90.0)
    page.button(key="FormSubmitter:scenario-Save scenario").click().run()

    assert not page.exception
    assert [message.value for message in page.error] == [
        "Primary branch: Enter at least one target: a price such as 20000, "
        "or a drawing id such as L1"
    ]
    assert store.list() == []


def test_holdout_rejected(repo: Path, store: ScenarioStore) -> None:
    page = AppTest.from_file(str(APP)).run()
    page.date_input(key="as_of_date").set_value(date(2023, 1, 1)).run()

    assert not page.exception
    assert any("holdout" in error.value for error in page.error)
    assert page.get("plotly_chart") == []
    assert store.list() == []


def test_draw_cutoff_uses_publication_time(repo: Path) -> None:
    page = AppTest.from_file(str(APP)).run()
    page.date_input(key="as_of_date").set_value(date(2021, 5, 9)).run()
    assert_candles(page, 4)
    page.date_input(key="as_of_date").set_value(date(2021, 5, 10)).run()
    assert_candles(page, 5)


def test_save_checks_snapshot_shown_in_draw_mode(repo: Path, store: ScenarioStore) -> None:
    page = AppTest.from_file(str(APP)).run()
    page.text_input(key="primary_targets").set_value("120")
    publish(repo / "data", "snapB", 12)
    page.button(key="FormSubmitter:scenario-Save scenario").click().run()

    assert not page.exception
    assert any("snapshot changed" in error.value for error in page.error)
    assert store.list() == []


def test_replay_steps(repo: Path, store: ScenarioStore) -> None:
    save_replay_scenario(store)
    page = replay()
    assert page.selectbox(key="scenario_pick").options == [
        "S0001 · BTC.spot.bitstamp 1w · as of 2021-05-10 · test replay"
    ]
    assert_hidden(page, 5)
    page.button(key="step_forward").click().run()
    assert_hidden(page, 4)
    for _ in range(2):
        page.button(key="step_back").click().run()
        assert_hidden(page, 5)
    page.button(key="step_forward").click().run()
    page.button(key="step_reset").click().run()
    assert_hidden(page, 5)


def test_replay_keeps_step_per_scenario(repo: Path, store: ScenarioStore) -> None:
    save_replay_scenario(store)
    save_replay_scenario(store, AS_OF + timedelta(weeks=1))
    page = replay()
    page.button(key="step_forward").click().run()
    page.selectbox(key="scenario_pick").set_value("S0002").run()
    assert_hidden(page, 4)
    page.button(key="step_forward").click().run()
    page.selectbox(key="scenario_pick").set_value("S0001").run()
    assert_hidden(page, 4)
    page.selectbox(key="scenario_pick").set_value("S0002").run()
    assert_hidden(page, 3)


def test_replay_pins_snapshot(repo: Path, store: ScenarioStore) -> None:
    save_replay_scenario(store)
    page = replay()
    assert_hidden(page, 5)
    publish(repo / "data", "snapB", 12)
    assert_hidden(page.run(), 5)


def test_replay_missing_snapshot(repo: Path, store: ScenarioStore) -> None:
    save_replay_scenario(store)
    publish(repo / "data", "snapB", 12)
    page = replay()
    assert_hidden(page, 5)
    rmtree(repo / "data/curated/snapshots/snapA")
    page.run()

    assert not page.exception
    assert any("snapA" in error.value for error in page.error)
    assert page.get("plotly_chart") == []


def test_no_current(repo: Path) -> None:
    (repo / "data/curated/CURRENT").unlink()
    page = AppTest.from_file(str(APP)).run()
    assert not page.exception
    assert any("tt data update" in info.value for info in page.info)


def test_anchor_ids() -> None:
    from tt.dashboard.chartbook import next_anchor_id

    assert next_anchor_id([], "zone") == "Z1"
    drafts = [Anchor("Z1", "zone", "", None, 1), Anchor("L1", "level", "", None, 2)]
    assert next_anchor_id(drafts, "zone") == "Z2"
    assert next_anchor_id(drafts, "level") == "L2"


def test_utc_dates_and_instrument(repo: Path) -> None:
    from tt.dashboard.chartbook import as_of_for_date, end_of_day_utc, instrument_for_series

    day = date(2021, 6, 1)
    end = datetime(2021, 6, 1, 23, 59, 59, 999999, tzinfo=UTC)
    assert end_of_day_utc(day) == end
    bars = DataAccess("live", repo / "data").bars(series_id=SERIES, timeframe="1w")
    assert as_of_for_date(day, bars) == end
    assert as_of_for_date(date(2021, 6, 14), bars) == datetime(2021, 6, 14, 0, 5, tzinfo=UTC)
    config = load_config(repo)
    assert instrument_for_series(config, SERIES) == "BTC"
    with pytest.raises(ValueError, match="unknown.series"):
        instrument_for_series(config, "unknown.series")
