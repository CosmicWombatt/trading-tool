from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copytree, rmtree
from typing import TYPE_CHECKING, cast

import plotly.io as pio
import polars as pl
import pytest

from tt.access import DataAccess
from tt.chartbook.scenarios import Anchor, Branch, Invalidation, Scenario, ScenarioStore, Target
from tt.config import load_config
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA

if TYPE_CHECKING:
    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1.element_tree import Button


ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src/tt/dashboard/app.py"
SERIES = "BTC.spot.bitstamp"
AS_OF = datetime(2021, 5, 10, 0, 5, tzinfo=UTC)


def publish(
    data_root: Path,
    snapshot_id: str,
    weeks: int,
    *,
    start: datetime = datetime(2021, 4, 5, tzinfo=UTC),
    closes: dict[int, int] | None = None,
) -> None:
    path = data_root / "curated/snapshots" / snapshot_id
    path.mkdir(parents=True)
    rows = []
    for index in range(weeks):
        bar_start = start + timedelta(weeks=index)
        end = bar_start + timedelta(weeks=1)
        close = 100 + index if closes is None else closes.get(index, 100)
        rows.append(
            {
                "series_id": SERIES,
                "timeframe": "1w",
                "bar_start": bar_start,
                "bar_end": end,
                "label_date": bar_start.date(),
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


@pytest.fixture(scope="module", autouse=True)
def isolate_plotly_theme() -> Iterator[None]:
    # Importing Streamlit sets Plotly's global default. Keep the page theme
    # within this suite so standalone replay tests run with their normal theme.
    previous = pio.templates.default
    try:
        yield
    finally:
        pio.templates.default = previous


def draw_page() -> AppTest:
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP)).run()


def replay() -> AppTest:
    page = draw_page()
    return page.radio(key="mode").set_value("Replay").run()


def field(page: AppTest, name: str) -> str:
    """The key of a scenario field in the form now on the page."""
    return f"{name}_{page.session_state['form_state'].number}"


def save_button(page: AppTest) -> Button:
    (button,) = [button for button in page.button if button.label == "Save scenario"]
    return button


def chart_spec(page: AppTest) -> dict:
    from streamlit.testing.v1.element_tree import UnknownElement

    assert not page.exception
    (chart,) = page.get("plotly_chart")
    return json.loads(cast(UnknownElement, chart).proto.spec)


def assert_candles(page: AppTest, count: int) -> None:
    assert len(chart_spec(page)["data"][0]["x"]) == count


def assert_hidden(page: AppTest, hidden: int) -> None:
    assert f"{hidden} later bars hidden" in [caption.value for caption in page.caption]
    assert_candles(page, 10 - hidden)


def test_draw_defaults(repo: Path) -> None:
    page = draw_page()
    assert not page.exception
    assert page.selectbox(key="series").value == SERIES
    assert page.radio(key="timeframe").value == "1w"
    assert page.checkbox(key="log_scale").value is True
    assert len(page.get("plotly_chart")) == 1


def test_method_selection_and_chart_cutoff(repo: Path) -> None:
    publish(repo / "data", "reclaim", 8, closes={6: 90, 7: 101})
    page = draw_page()
    baseline = chart_spec(page)
    method = page.sidebar.selectbox(key="overlay_method")
    assert method.value == "None"
    assert method.options == [
        "None",
        "F0001 v1 · cost basis · unvalidated",
        "F0003 v1 · range reclaim · unvalidated",
        "F0003 v2 · range reclaim · unvalidated",
    ]
    method.set_value("F0003 v1").run()
    marker, high, low = chart_spec(page)["data"][2:]
    assert marker["name"] == "F0003 v1 · range reclaim · unvalidated"
    assert (marker["x"], marker["y"]) == (["2021-05-24T00:00:00+00:00"], [101])
    assert high["y"] == [101, 101]
    assert low["y"] == [99, 99]

    page.date_input(key="as_of_date").set_value(date(2021, 5, 30)).run()
    assert_candles(page, 7)
    assert all(not any(trace["x"]) for trace in chart_spec(page)["data"][2:])

    page.date_input(key="as_of_date").set_value(date(2021, 5, 31)).run()
    page.sidebar.selectbox(key="overlay_method").set_value("None").run()
    assert chart_spec(page) == baseline

    page.sidebar.selectbox(key="overlay_method").set_value("F0003 v1").run()
    page.sidebar.radio(key="timeframe").set_value("1d").run()
    method = page.sidebar.selectbox(key="overlay_method")
    assert method.value == "None"
    assert method.options == [
        "None",
        "F0002 v1 · cycle lows · unvalidated",
        "F0002 v2 · cycle lows · unvalidated",
    ]
    page.sidebar.radio(key="timeframe").set_value("1w").run()
    assert page.sidebar.selectbox(key="overlay_method").value == "None"
    assert chart_spec(page) == baseline


def test_chart_keeps_holdout_prices_and_hides_holdout_method_items(repo: Path) -> None:
    start = datetime(2021, 10, 4, tzinfo=UTC)
    # Each isolated close below the flat range is followed by a reclaim.
    dips = (6, 40, 92, 144, 196, 230)
    publish(
        repo / "data",
        "spans-holdout",
        232,
        start=start,
        closes={index: close for dip in dips for index, close in ((dip, 90), (dip + 1, 101))},
    )
    page = draw_page()
    page.sidebar.selectbox(key="overlay_method").set_value("F0003 v1").run()
    assert_candles(page, 232)
    price, _, marker, *levels = chart_spec(page)["data"]
    assert price["x"] == [(start + timedelta(weeks=i)).isoformat() for i in range(232)]
    expected = [(start + timedelta(weeks=i)).isoformat() for i in (7, 231)]
    assert marker["x"] == expected
    assert [line["x"][0] for line in levels] == [expected[0]] * 2 + [expected[1]] * 2
    assert not [entry for entry in page.caption if "hidden" in entry.value]


def test_confirmed_holdout_signal_stays_on_chart_but_cannot_rewind_picker(repo: Path) -> None:
    from chartbook.test_overlays import NOW, mark_confirmed

    from tt.registry import Registry
    from tt.registry.families import lock_family

    start = datetime(2021, 10, 4, tzinfo=UTC)
    # Include an expired holdout signal and a late-holdout signal still running at as-of.
    dips = (6, 40, 219, 230)
    publish(
        repo / "data",
        "confirmed-signals",
        232,
        start=start,
        closes={index: close for dip in dips for index, close in ((dip, 90), (dip + 1, 101))},
    )
    registry = Registry(repo / "data/tt.duckdb")
    lock_family(registry, repo, "F0003", NOW)
    mark_confirmed(registry)
    page = draw_page()
    page.sidebar.selectbox(key="overlay_method").set_value("F0003 v1").run()

    marker = chart_spec(page)["data"][2]
    assert marker["x"] == [(start + timedelta(weeks=i + 1)).isoformat() for i in dips]
    assert [option[:10] for option in page.selectbox(key="start_signal").options] == [
        (start + timedelta(weeks=i + 2)).date().isoformat() for i in (230, 219, 6)
    ]
    as_of = page.date_input(key="as_of_date").value
    page.selectbox(key="start_signal").select_index(1).run()
    page.button(key="start_signal_button").click().run()
    assert not page.exception
    assert page.date_input(key="as_of_date").value == as_of
    assert page.session_state["signal_draft"].signal.signal_at.year == 2025


def test_broken_family_file_leaves_chart_available(repo: Path) -> None:
    path = next((repo / "config/families").glob("F0003-*.yaml"))
    path.write_text("id: [", encoding="utf-8")
    page = draw_page()

    assert_candles(page, 10)
    assert page.sidebar.selectbox(key="overlay_method").options == ["None"]
    (error,) = page.sidebar.error
    assert path.name in error.value


def test_save_without_anchors(
    repo: Path, store: ScenarioStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tt.dashboard import chartbook

    created_at = datetime(2026, 12, 9, tzinfo=UTC)
    monkeypatch.setattr(chartbook, "now", lambda: created_at)
    page = draw_page()
    page.text_area(key=field(page, "thesis")).set_value("test")
    page.number_input(key=field(page, "primary_price")).set_value(90.0)
    page.text_input(key=field(page, "primary_targets")).set_value("120")
    save_button(page).click().run()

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
    assert saved.branches[0].expiry == datetime(2021, 9, 13, tzinfo=UTC)


def test_box_drawings_and_alternate_branch(
    repo: Path, store: ScenarioStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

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
    page = draw_page()
    boxes.append({"x": ["2021-04-05", "2021-05-10"], "y": [10, 100]})
    page.run()
    assert page.number_input(key="anchor_low").value == 10
    assert page.number_input(key="anchor_high").value == 100
    # The same selection can return after the form was absent for a run.
    box = boxes.pop()
    page.run()
    boxes.append(box)
    page.run()
    assert page.number_input(key="anchor_low").value == 10
    page.text_input(key="anchor_label").set_value("support")
    page.number_input(key="anchor_low").set_value(80.0)
    page.button(key="FormSubmitter:add_anchor-Add drawing").click().run()
    assert not page.exception
    (zone,) = page.session_state["draft_anchors"]
    assert (zone.anchor_id, zone.label, zone.price_1, zone.price_2) == ("Z1", "support", 80, 100)
    previous = page.number_input(key="anchor_low").id
    boxes[0] = {"x": ["2021-04-12", "2021-05-17"], "y": [100, 1000]}
    page.run()
    _assert_browser_reset(page.number_input(key="anchor_low"), previous, 100.0)
    page.radio(key="anchor_kind").set_value("level")
    assert page.number_input(key="anchor_price").value == 550
    page.button(key="FormSubmitter:add_anchor-Add drawing").click().run()
    assert not page.exception

    page.selectbox(key=field(page, "primary_ref")).set_value("Z1")
    page.text_input(key=field(page, "primary_targets")).set_value("L1, 120")
    page.checkbox(key=field(page, "add_alternate")).check()
    page.selectbox(key=field(page, "alternate_field")).set_value("high")
    page.selectbox(key=field(page, "alternate_op")).set_value("above")
    page.selectbox(key=field(page, "alternate_ref")).set_value("L1")
    page.text_input(key=field(page, "alternate_targets")).set_value("85, 95")
    save_button(page).click().run()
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
    assert saved.branches[1].targets == (Target(price=85), Target(price=95))


def test_draw_save_and_reload_window(
    repo: Path, store: ScenarioStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    original = st.plotly_chart
    boxes = []

    def plotly_chart(*args, **kwargs):
        event = original(*args, **kwargs)
        if kwargs.get("key") == "draw_chart":
            return {"selection": {"box": boxes}}
        return event

    monkeypatch.setattr(st, "plotly_chart", plotly_chart)
    page = draw_page()
    boxes.append({"x": ["2021-04-05", "2021-04-12"], "y": [80, 90]})
    page.run().button(key="FormSubmitter:add_anchor-Add drawing").click().run()
    boxes[0] = {"x": ["2021-05-10 03:00", "2021-05-12 11:00"], "y": [100, 100]}
    page.run().radio(key="anchor_kind").set_value("window")
    assert page.date_input(key="anchor_start").value == date(2021, 5, 10)
    assert page.date_input(key="anchor_end").value == date(2021, 5, 12)
    page.date_input(key="anchor_start").set_value(date(2021, 5, 9))
    page.date_input(key="anchor_end").set_value(date(2021, 7, 1))
    page.text_input(key="anchor_label").set_value("Watch")
    page.button(key="FormSubmitter:add_anchor-Add drawing").click().run()

    window = Anchor(
        "W1",
        "window",
        "Watch",
        datetime(2021, 5, 9, tzinfo=UTC),
        None,
        datetime(2021, 7, 2, tzinfo=UTC),
    )
    assert page.session_state["draft_anchors"][1] == window
    assert page.selectbox(key=field(page, "primary_ref")).options == ["price", "Z1"]
    page.selectbox(key=field(page, "primary_ref")).set_value("Z1")
    page.text_input(key=field(page, "primary_targets")).set_value("W1")
    save_button(page).click().run()
    assert any("W1" in error.value and "window" in error.value for error in page.error)
    assert store.list() == []

    page.text_input(key=field(page, "primary_targets")).set_value("120")
    save_button(page).click().run()
    assert not page.exception
    assert [anchor.anchor_id for anchor in store.get("S0001").anchors] == ["Z1", "W1"]
    assert store.get("S0001").anchors[1] == window
    (saved_window,) = [
        shape for shape in chart_spec(replay())["layout"]["shapes"] if shape.get("name") == "W1"
    ]
    assert (saved_window["x0"], saved_window["x1"]) == (
        "2021-05-09T00:00:00+00:00",
        "2021-07-02T00:00:00+00:00",
    )


def test_save_with_empty_targets_says_what_is_missing(repo: Path, store: ScenarioStore) -> None:
    page = draw_page()
    page.text_area(key=field(page, "thesis")).set_value("test")
    page.number_input(key=field(page, "primary_price")).set_value(90.0)
    save_button(page).click().run()

    assert not page.exception
    assert [message.value for message in page.error] == [
        "Primary branch: Enter at least one target: a price such as 20000, "
        "or a drawing id such as L1"
    ]
    assert store.list() == []


def test_holdout_rejected(repo: Path, store: ScenarioStore) -> None:
    page = draw_page()
    page.date_input(key="as_of_date").set_value(date(2023, 1, 1)).run()

    assert not page.exception
    assert any("holdout" in error.value for error in page.error)
    assert page.get("plotly_chart") == []
    assert store.list() == []


def test_draw_cutoff_uses_publication_time(repo: Path) -> None:
    page = draw_page()
    page.date_input(key="as_of_date").set_value(date(2021, 5, 9)).run()
    assert_candles(page, 4)
    page.date_input(key="as_of_date").set_value(date(2021, 5, 10)).run()
    assert_candles(page, 5)


def test_save_checks_snapshot_shown_in_draw_mode(repo: Path, store: ScenarioStore) -> None:
    page = draw_page()
    page.text_input(key=field(page, "primary_targets")).set_value("120")
    publish(repo / "data", "snapB", 12)
    save_button(page).click().run()

    assert not page.exception
    assert any("snapshot changed" in error.value for error in page.error)
    assert store.list() == []


def test_new_snapshot_needs_acknowledgement_before_saving(repo: Path, store: ScenarioStore) -> None:
    page = draw_page()
    page.text_input(key=field(page, "primary_targets")).set_value("120").run()
    publish(repo / "data", "snapB", 12)
    # Leaving a field reruns the page. That must not count as reviewing the new chart.
    page.number_input(key=field(page, "primary_price")).set_value(90.0).run()
    page.text_input(key=field(page, "method")).set_value("typed").run()
    assert any("New data" in warning.value for warning in page.warning)
    save_button(page).click().run()
    assert any("snapshot changed" in error.value for error in page.error)
    assert store.list() == []

    # Another snapshot arriving with the acknowledgement needs its own review.
    publish(repo / "data", "snapC", 14)
    page.button(key="accept_snapshot").click().run()
    save_button(page).click().run()
    assert store.list() == []

    page.button(key="accept_snapshot").click().run()
    assert not page.warning
    assert page.text_input(key=field(page, "method")).value == "typed"
    save_button(page).click().run()
    assert not page.exception and not page.error
    (saved,) = store.list()
    assert (saved.snapshot_id, saved.method) == ("snapC", "typed")


def test_new_snapshot_during_replay_is_noticed_on_return(repo: Path, store: ScenarioStore) -> None:
    page = draw_page()
    page.radio(key="mode").set_value("Replay").run()
    publish(repo / "data", "snapB", 12)
    page.radio(key="mode").set_value("Draw").run()
    assert any("New data" in warning.value for warning in page.warning)


def test_second_click_during_a_save_stores_one_scenario(
    repo: Path, store: ScenarioStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st
    from streamlit.proto.WidgetStates_pb2 import WidgetStates
    from streamlit.runtime.scriptrunner import RerunData, RerunException, get_script_run_ctx

    clicks = []

    def rerun_with_save_still_pressed() -> None:
        context = get_script_run_ctx()
        assert context is not None
        clicks.append(True)
        assert len(clicks) < 3
        states = WidgetStates(widgets=context.session_state.get_widget_states())
        raise RerunException(RerunData(widget_states=states))

    page = draw_page()
    page.number_input(key=field(page, "primary_price")).set_value(90.0)
    page.text_input(key=field(page, "primary_targets")).set_value("120").run()
    first = save_button(page)
    monkeypatch.setattr(st, "rerun", rerun_with_save_still_pressed)
    first.click().run()
    assert clicks == [True]
    assert not page.exception and not page.error
    assert [message.value for message in page.success] == ["Saved scenario S0001"]
    assert len(store.list()) == 1
    assert save_button(page).key != first.key
    assert page.text_input(key=field(page, "primary_targets")).value == ""


@pytest.mark.parametrize("where", ["success", "plotly_chart", "expander"])
@pytest.mark.parametrize("action", ["save manual", "save signal", "clear signal", "start signal"])
def test_late_click_cannot_bring_an_earlier_form_back(
    repo: Path, store: ScenarioStore, monkeypatch: pytest.MonkeyPatch, action: str, where: str
) -> None:
    import streamlit as st
    from streamlit.runtime.scriptrunner import RerunData, RerunException

    page = draw_page() if action == "save manual" else _start_reclaim(repo)
    if action == "start signal":
        page.button(key="clear_drafts").click().run()
    if action == "save manual":
        page.number_input(key=field(page, "primary_price")).set_value(90.0)
    page.text_input(key=field(page, "primary_targets")).set_value("120")
    page.text_area(key=field(page, "thesis")).set_value("old").run()

    if action == "clear signal":
        button = page.button(key="clear_drafts")
    elif action == "start signal":
        button = page.button(key="start_signal_button")
    else:
        button = save_button(page)
    # The browser's values as they stand when the late click is made, on another control.
    late = page._tree.get_widget_states()
    original = getattr(st, where)
    calls = []
    # The run that saves draws the chart and form once before the page restarts.
    interrupt_at = 2 if action.startswith("save") and where != "success" else 1

    def interrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(True)
        if len(calls) == interrupt_at:
            raise RerunException(RerunData(widget_states=late))
        return result

    monkeypatch.setattr(st, where, interrupted)
    button.click().run()
    assert not page.exception and not page.error
    saved = action.startswith("save")
    assert len(store.list()) == saved
    assert [message.value for message in page.success] == ["Saved scenario S0001"] * saved
    started = action == "start signal"
    assert ("signal_draft" in page.session_state) == started
    assert bool(page.session_state["draft_anchors"]) == started
    method = page.text_input(key=field(page, "method")).value
    assert method == ("donalt.range_reclaim@1" if started else "manual")
    assert page.text_input(key=field(page, "primary_targets")).value == ("L1" if started else "")
    # The interrupted run's fields may never have reached the browser, so they are sent again.
    assert all(widget.proto.set_value for widget in _scenario_widgets(page).values())


@pytest.mark.parametrize("kind", ["manual", "signal"])
def test_start_pressed_during_a_save_keeps_its_signal(
    repo: Path, store: ScenarioStore, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    import streamlit as st
    from streamlit.runtime.scriptrunner import RerunData, RerunException

    page = _start_reclaim(repo)
    if kind == "manual":
        page.button(key="clear_drafts").click().run()
        page.number_input(key=field(page, "primary_price")).set_value(90.0)
    page.text_input(key=field(page, "primary_targets")).set_value("120").run()
    start = page.button(key="start_signal_button")
    start.click()
    late = page._tree.get_widget_states()
    start._value = False
    presses = []

    def rerun_with_start_pressed() -> None:
        presses.append(True)
        raise RerunException(RerunData(widget_states=late))

    monkeypatch.setattr(st, "rerun", rerun_with_start_pressed)
    save_button(page).click().run()
    assert presses == [True]
    assert not page.exception and not page.error
    assert [message.value for message in page.success] == ["Saved scenario S0001"]
    assert page.text_input(key=field(page, "method")).value == "donalt.range_reclaim@1"
    assert page.session_state["signal_draft"].signal.choice.signal == "donalt.range_reclaim@1"
    assert [anchor.anchor_id for anchor in page.session_state["draft_anchors"]] == ["L1", "L2"]

    monkeypatch.undo()
    monkeypatch.chdir(repo)
    page.text_input(key=field(page, "primary_targets")).set_value("120")
    save_button(page).click().run()
    assert not page.exception and not page.error
    assert len(store.list()) == 2
    assert store.get("S0002").signal is not None


def test_interrupted_renewal_leaves_nothing_in_a_later_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    from tt.dashboard import chartbook

    class Interrupting(dict):
        armed = False

        def __setitem__(self, key, value) -> None:
            super().__setitem__(key, value)
            if self.armed:
                raise InterruptedError

    state = Interrupting(form_state=chartbook._FormState(), method_0="old", thesis_0="old")
    monkeypatch.setattr(st, "session_state", state)
    state.armed = True
    with pytest.raises(InterruptedError):
        chartbook._renew_form()
    state.armed = False
    assert state[chartbook._field("method")] == "old"
    state["form_state"].renew()
    assert chartbook._field("method") not in state


def test_interrupted_signal_replacement_never_pairs_the_wrong_signal(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.runtime.scriptrunner import RerunData, RerunException

    from tt.dashboard import chartbook

    page = _start_reclaim(repo)
    page.selectbox(key="start_signal").select_index(1).run()
    original = chartbook._expiry_date
    calls = []

    def interrupted(expiry: datetime) -> date:
        calls.append(True)
        if len(calls) == 1:
            # The new drawings are in place here, but their signal is not attached yet.
            raise RerunException(RerunData())
        return original(expiry)

    monkeypatch.setattr(chartbook, "_expiry_date", interrupted)
    page.button(key="start_signal_button").click().run()
    assert calls and not page.exception
    assert "signal_draft" not in page.session_state
    assert page.text_input(key=field(page, "method")).value == "manual"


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
    page = draw_page()
    assert not page.exception
    assert any("tt data update" in info.value for info in page.info)


def test_anchor_ids() -> None:
    from tt.dashboard.chartbook import next_anchor_id

    assert next_anchor_id([], "zone") == "Z1"
    drafts = [Anchor("Z1", "zone", "", None, 1), Anchor("L1", "level", "", None, 2)]
    assert next_anchor_id(drafts, "zone") == "Z2"
    assert next_anchor_id(drafts, "level") == "L2"
    assert next_anchor_id(drafts, "window") == "W1"
    assert next_anchor_id([Anchor("W1", "window", "", None, None)], "window") == "W2"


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


@pytest.mark.parametrize("expired", [False, True])
def test_start_from_signal_and_save_edits(
    repo: Path,
    store: ScenarioStore,
    expired: bool,
) -> None:
    publish(repo / "data", "events", 23 if expired else 19, closes={6: 90, 7: 101, 17: 90, 18: 100})
    page = draw_page()
    page.sidebar.selectbox(key="overlay_method").set_value("F0003 v1").run()
    picker = page.selectbox(key="start_signal")
    assert [option[:10] for option in picker.options] == ["2021-08-16", "2021-05-31"]
    initial_day = page.date_input(key="as_of_date").value
    picker.select_index(1 if expired else 0).run()
    ready = page.selectbox(key="start_signal")
    assert ready.label == "Start from signal"
    page.button(key="start_signal_button").click().run()
    assert not page.exception
    expected_day = date(2021, 5, 31) if expired else initial_day
    assert page.date_input(key="as_of_date").value == expected_day
    assert page.text_input(key=field(page, "method")).value == "donalt.range_reclaim@1"
    assert page.selectbox(key=field(page, "primary_field")).value == "low"
    assert page.selectbox(key=field(page, "primary_timeframe")).value == "1d"
    assert page.selectbox(key=field(page, "primary_ref")).value == "L2"
    assert page.text_input(key=field(page, "primary_targets")).value == "L1"
    assert page.date_input(key=field(page, "primary_expiry")).value == (
        date(2021, 8, 29) if expired else date(2021, 11, 14)
    )
    assert [anchor.label for anchor in page.session_state["draft_anchors"]] == [
        "range high",
        "reclaim week low",
    ]
    assert any("practice, replay only" in item.value for item in page.caption) == expired

    (level_price,) = [widget for widget in page.number_input if widget.label == "Level price"]
    level_price.set_value(123.0)
    page.button(key="FormSubmitter:edit_signal_drawing_L1-Apply drawing edits").click().run()
    assert page.session_state["draft_anchors"][0].price_1 == 123.0

    assert page.text_input(key=field(page, "method")).disabled
    page.selectbox(key=field(page, "primary_ref")).set_value("price")
    page.selectbox(key=field(page, "primary_timeframe")).set_value("1w")
    page.number_input(key=field(page, "primary_price")).set_value(90.0)
    page.text_input(key=field(page, "primary_targets")).set_value("125")
    page.date_input(key=field(page, "primary_expiry")).set_value(date(2026, 1, 18))
    save_button(page).click().run()
    assert not page.exception
    saved = store.get("S0001")
    assert saved.as_of.date() == expected_day
    assert saved.method == "donalt.range_reclaim@1"
    assert saved.anchors[0].price_1 == 123.0
    assert saved.signal is not None and saved.signal.signal_at.date() == expected_day
    assert saved.branches[0].invalidation == Invalidation("low", "below", "1w", price=90)
    assert saved.branches[0].targets == (Target(price=125),)
    assert saved.branches[0].expiry == datetime(2026, 1, 19, tzinfo=UTC)

    replay_page = replay()
    assert any("practice, replay only" in item.value for item in replay_page.caption) == expired
    assert "unvalidated" in [item.value for item in replay_page.caption]
    assert "unvalidated" not in json.dumps(chart_spec(replay_page))
    assert any(trace["name"] == "range reclaim" for trace in chart_spec(replay_page)["data"])


def test_starting_another_signal_replaces_only_its_drawings(repo: Path) -> None:
    publish(repo / "data", "events", 19, closes={6: 90, 7: 101, 17: 90, 18: 100})
    page = draw_page()
    owner = Anchor("L1", "level", "owner drawing", None, 200)
    page.session_state["draft_anchors"] = [owner]
    page.sidebar.selectbox(key="overlay_method").set_value("F0003 v1").run()
    page.button(key="start_signal_button").click().run()
    first = page.session_state["draft_anchors"]
    assert first[0] == owner and len(first) == 3
    assert page.text_input(key=field(page, "primary_targets")).value != "L1"
    page.selectbox(key="start_signal").select_index(1).run()
    page.button(key="start_signal_button").click().run()
    second = page.session_state["draft_anchors"]
    assert second[0] == owner and len(second) == 3
    assert all(anchor not in second for anchor in first[1:])
    assert page.selectbox(key=field(page, "primary_ref")).value == second[-1].anchor_id


def _start_reclaim(repo: Path) -> AppTest:
    publish(repo / "data", "events", 19, closes={6: 90, 7: 101, 17: 90, 18: 100})
    page = draw_page()
    page.sidebar.selectbox(key="overlay_method").set_value("F0003 v1").run()
    page.button(key="start_signal_button").click().run()
    assert not page.exception and page.session_state["signal_draft"] is not None
    return page


def test_refused_date_drops_signal_before_manual_save(repo: Path, store: ScenarioStore) -> None:
    page = _start_reclaim(repo)
    original = page.date_input(key="as_of_date").value
    page.date_input(key="as_of_date").set_value(date(2023, 1, 2)).run()
    assert any("holdout" in item.value for item in page.error)
    page.date_input(key="as_of_date").set_value(original).run()
    page.number_input(key=field(page, "primary_price")).set_value(90.0)
    page.text_input(key=field(page, "primary_targets")).set_value("120")
    save_button(page).click().run()
    assert not page.exception
    saved = store.get("S0001")
    assert saved.method == "manual"
    assert saved.signal is None
    assert saved.anchors == ()


@pytest.mark.parametrize("failure", ["missing snapshot", "no bars", "replay_window error"])
def test_unavailable_draw_form_clears_signal(
    repo: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from tt.dashboard import chartbook

    page = _start_reclaim(repo)
    owner = Anchor("L3", "level", "owner drawing", None, 200)
    page.session_state["draft_anchors"] = [*page.session_state["draft_anchors"], owner]
    current = repo / "data/curated/CURRENT"
    pointer = None
    with monkeypatch.context() as patch:
        if failure == "missing snapshot":
            pointer = current.read_bytes()
            current.unlink()
        elif failure == "no bars":
            patch.setattr(chartbook, "_snapshot_bars", lambda *_: pl.DataFrame())
        else:

            def invalid_bars(*args, **kwargs):
                raise ValueError("Bar publish order does not match bar_start order at as_of")

            patch.setattr(chartbook, "replay_window", invalid_bars)
        page.run()
        if pointer is not None:
            current.write_bytes(pointer)
        assert not page.exception
        assert not any(widget.label == "Method" for widget in page.text_input)
        assert "signal_draft" not in page.session_state
        assert page.session_state["draft_anchors"] == [owner]
    page.run()
    assert page.text_input(key=field(page, "method")).value == "manual"


@pytest.mark.parametrize("replace_signal", [True, False])
@pytest.mark.parametrize("use_anchor", [True, False])
def test_removed_drawings_clear_alternate_references(
    repo: Path, replace_signal: bool, use_anchor: bool
) -> None:
    page = _start_reclaim(repo)
    page.checkbox(key=field(page, "add_alternate")).check().run()
    reference = "L1" if use_anchor else "price"
    page.selectbox(key=field(page, "alternate_ref")).set_value(reference).run()
    if not use_anchor:
        page.number_input(key=field(page, "alternate_price")).set_value(110.0).run()
    targets = page.text_input(key=field(page, "alternate_targets"))
    # In the browser, form widgets send changes only when their own form is submitted.
    assert not targets.proto.form_id
    targets.set_value("L2, 95").run()
    assert page.selectbox(key=field(page, "alternate_ref")).value == reference
    assert page.text_input(key=field(page, "alternate_targets")).value == "L2, 95"

    if replace_signal:
        page.selectbox(key="start_signal").select_index(1).run()
        page.button(key="start_signal_button").click().run()
    else:
        page.button(key="clear_drafts").click().run()
    assert not page.exception
    assert page.selectbox(key=field(page, "alternate_ref")).value == "price"
    assert page.number_input(key=field(page, "alternate_price")).value == (
        None if use_anchor else 110.0
    )
    assert page.text_input(key=field(page, "alternate_targets")).value == "95"


def test_save_refuses_targets_on_wrong_side_of_last_close(repo: Path, store: ScenarioStore) -> None:
    publish(repo / "data", "close100", 10, closes={})
    page = draw_page()
    page.number_input(key=field(page, "primary_price")).set_value(90.0)
    page.text_input(key=field(page, "primary_targets")).set_value("99")
    save_button(page).click().run()
    assert not page.exception
    assert any("last visible close" in message.value for message in page.error)
    assert not store.list()


def test_replay_unknown_version_shows_chart_and_message(repo: Path, store: ScenarioStore) -> None:
    from dataclasses import replace

    from tt.chartbook.overlays import OverlayChoice
    from tt.chartbook.scenarios import ScenarioSignal

    save_replay_scenario(store)
    manual = store.get("S0001")
    choice = OverlayChoice("F0003", "v1", "donalt.range_reclaim@999", {}, SERIES, "1w", 13, None)
    anchor = Anchor("L1", "level", "owner drawing", None, 120)
    store.save(
        replace(
            manual,
            scenario_id=None,
            anchors=(anchor,),
            signal=ScenarioSignal(choice, AS_OF),
        )
    )
    page = replay()
    page.selectbox(key="scenario_pick").set_value("S0002").run()
    assert_candles(page, 5)
    assert chart_spec(page)["data"][-1]["name"] == "L1"
    assert "overlay unavailable" in [item.value for item in page.caption]


def test_cost_basis_picker_offers_only_the_latest_bar(repo: Path) -> None:
    from chartbook.test_overlays import check_inputs
    from chartbook.test_overlays import publish as publish_overlay

    publish_overlay(repo, *check_inputs(), sid="cost-basis")
    page = draw_page()
    page.sidebar.selectbox(key="overlay_method").set_value("F0001 v1").run()
    assert [option[:10] for option in page.selectbox(key="start_signal").options] == ["2021-03-22"]
    page.button(key="start_signal_button").click().run()
    assert page.selectbox(key=field(page, "primary_op")).value == "above"
    assert page.selectbox(key=field(page, "primary_timeframe")).value == "1w"
    assert page.text_input(key=field(page, "primary_targets")).value == ""
    assert page.date_input(key=field(page, "primary_expiry")).value == date(2021, 4, 18)

    previous_id = page.selectbox(key="start_signal").id
    page.date_input(key="as_of_date").set_value(date(2021, 3, 1)).run()
    _assert_browser_reset(page.selectbox(key="start_signal"), previous_id, None)
    assert page.selectbox(key="start_signal").options == []
    assert page.button(key="start_signal_button").disabled
    assert page.session_state["draft_anchors"] == []


def test_cost_basis_draft_clears_on_later_week(repo: Path) -> None:
    from chartbook.test_overlays import check_inputs
    from chartbook.test_overlays import publish as publish_overlay

    publish_overlay(repo, *check_inputs(), sid="cost-basis")
    page = draw_page()
    page.sidebar.selectbox(key="overlay_method").set_value("F0001 v1").run()
    page.date_input(key="as_of_date").set_value(date(2021, 3, 8)).run()
    page.button(key="start_signal_button").click().run()
    assert page.session_state["signal_draft"] is not None
    assert [anchor.label for anchor in page.session_state["draft_anchors"]] == ["realised price"]

    page.date_input(key="as_of_date").set_value(date(2021, 3, 9)).run()
    assert page.session_state["signal_draft"] is not None

    page.date_input(key="as_of_date").set_value(date(2021, 3, 22)).run()
    assert not page.exception
    assert "signal_draft" not in page.session_state
    assert page.session_state["draft_anchors"] == []
    assert page.text_input(key=field(page, "method")).value == "manual"
    assert page.selectbox(key=field(page, "primary_ref")).value == "price"


def test_replay_mode_keeps_open_signal_draft(repo: Path) -> None:
    from chartbook.test_overlays import cycle_bars, utc
    from chartbook.test_overlays import publish as publish_overlay

    path = next((repo / "config/families").glob("F0002-*.yaml"))
    path.write_text(path.read_text().replace("min_past_cycles: 10", "min_past_cycles: 2"))
    publish_overlay(repo, cycle_bars(utc("2021-01-01")), sid="cycle-draft")
    page = draw_page()
    page.sidebar.radio(key="timeframe").set_value("1d").run()
    page.sidebar.selectbox(key="overlay_method").set_value("F0002 v1").run()
    page.button(key="start_signal_button").click().run()
    anchors = page.session_state["draft_anchors"]
    expiry = page.date_input(key=field(page, "primary_expiry")).value
    page.text_area(key=field(page, "thesis")).set_value("owner's notes")
    page.checkbox(key=field(page, "add_alternate")).check()
    page.selectbox(key=field(page, "alternate_ref")).set_value("L1")
    page.text_input(key=field(page, "alternate_targets")).set_value("150")
    # The cycle window still needs a primary target, so this attempt leaves the form open.
    save_button(page).click().run()
    assert page.error

    page.radio(key="mode").set_value("Replay").run()
    page.radio(key="mode").set_value("Draw").run()

    assert page.radio(key="timeframe").value == "1d"
    assert page.sidebar.selectbox(key="overlay_method").value == "F0002 v1"
    assert page.session_state["draft_anchors"] == anchors
    assert page.selectbox(key=field(page, "primary_ref")).value == "L1"
    assert page.date_input(key=field(page, "primary_expiry")).value == expiry
    assert page.text_area(key=field(page, "thesis")).value == "owner's notes"
    assert page.checkbox(key=field(page, "add_alternate")).value
    assert page.selectbox(key=field(page, "alternate_ref")).value == "L1"
    assert page.text_input(key=field(page, "alternate_targets")).value == "150"


def test_cycle_window_with_hidden_low_asks_for_invalidation(repo: Path) -> None:
    from chartbook.test_overlays import cycle_bars, utc
    from chartbook.test_overlays import publish as publish_overlay

    path = next((repo / "config/families").glob("F0002-*.yaml"))
    path.write_text(path.read_text().replace("min_past_cycles: 10", "min_past_cycles: 2"))
    publish_overlay(repo, cycle_bars(utc("2025-09-21")).head(106), sid="cycle-window")
    page = draw_page()
    page.sidebar.radio(key="timeframe").set_value("1d").run()
    page.sidebar.selectbox(key="overlay_method").set_value("F0002 v1").run()
    page.button(key="start_signal_button").click().run()

    assert not page.exception
    (window,) = page.session_state["draft_anchors"]
    assert window.type == "window"
    assert page.selectbox(key=field(page, "primary_ref")).options == ["price"]
    assert page.number_input(key=field(page, "primary_price")).value is None
    assert page.text_input(key=field(page, "primary_targets")).value == ""
    assert [item.value for item in page.caption] == ["Type the invalidation"]


def test_window_label_edit_preserves_intraday_end(repo: Path) -> None:
    from dataclasses import replace

    from chartbook.test_overlays import cycle_bars, utc
    from chartbook.test_overlays import publish as publish_overlay

    path = next((repo / "config/families").glob("F0002-*.yaml"))
    path.write_text(path.read_text().replace("min_past_cycles: 10", "min_past_cycles: 2"))
    publish_overlay(repo, cycle_bars(utc("2021-01-01")).head(106), sid="cycle-window")
    page = draw_page()
    page.sidebar.radio(key="timeframe").set_value("1d").run()
    page.sidebar.selectbox(key="overlay_method").set_value("F0002 v1").run()
    page.button(key="start_signal_button").click().run()
    window, level = page.session_state["draft_anchors"]
    window = replace(window, time_2=utc("2021-05-09 20:00"))
    page.session_state["draft_anchors"] = [window, level]
    page.run()

    (label,) = [widget for widget in page.text_input if widget.label == "Drawing label"]
    label.set_value("Edited window")
    page.button(key="FormSubmitter:edit_signal_drawing_W1-Apply drawing edits").click().run()
    assert not page.exception
    assert page.session_state["draft_anchors"] == [replace(window, label="Edited window"), level]


def test_replay_without_current_and_with_updated_verdict(repo: Path, store: ScenarioStore) -> None:
    from chartbook.test_overlays import NOW, record_verdict

    from tt.registry import Registry
    from tt.registry.families import family_path, load_family

    publish(repo / "data", "events", 8, closes={6: 90, 7: 101})
    page = draw_page()
    page.sidebar.selectbox(key="overlay_method").set_value("F0003 v1").run()
    page.button(key="start_signal_button").click().run()
    page.text_input(key=field(page, "primary_targets")).set_value("120")
    save_button(page).click().run()
    assert store.get("S0001").signal is not None

    page = replay()
    original = chart_spec(page)
    assert "unvalidated" in [item.value for item in page.caption]
    (repo / "data/curated/CURRENT").unlink()
    family = load_family(family_path(repo, "F0003"))
    registry = Registry(repo / "data/tt.duckdb")
    record_verdict(registry, family, "supported", "dev", "supported", decided_at=NOW)
    page.run()
    assert "supported (dev)" in [item.value for item in page.caption]
    assert chart_spec(page) == original


def _scenario_widgets(page: AppTest) -> dict:
    return {
        widget.key.rpartition("_")[0]: widget
        for group in (
            page.text_input,
            page.text_area,
            page.selectbox,
            page.number_input,
            page.date_input,
            page.checkbox,
        )
        for widget in group
        if widget.key
        and (
            widget.key.startswith(("primary_", "alternate_"))
            or widget.key.rpartition("_")[0] in ("method", "thesis", "add_alternate")
        )
    }


def _assert_browser_reset(widget, previous_id: str, expected) -> None:
    assert widget.proto.set_value or widget.id != previous_id, widget.key
    assert widget.value == expected, widget.key


@pytest.mark.parametrize("action", ["clear", "save", "earlier date", "later cost basis week"])
def test_signal_reset_reaches_browser_and_manual_save(
    repo: Path, store: ScenarioStore, action: str
) -> None:
    if action == "later cost basis week":
        from chartbook.test_overlays import check_inputs
        from chartbook.test_overlays import publish as publish_overlay

        publish_overlay(repo, *check_inputs(), sid="cost-basis")
        page = draw_page()
        page.date_input(key="as_of_date").set_value(date(2021, 3, 8)).run()
        page.selectbox(key="overlay_method").set_value("F0001 v1").run()
        page.button(key="start_signal_button").click().run()
    else:
        page = _start_reclaim(repo)
    assert page.session_state["signal_draft"] is not None
    before = {key: widget.id for key, widget in _scenario_widgets(page).items()}
    if action == "clear":
        page.button(key="clear_drafts").click().run()
    elif action == "save":
        page.text_input(key=field(page, "primary_label")).set_value("reclaim")
        page.text_area(key=field(page, "thesis")).set_value("bounce")
        page.text_input(key=field(page, "primary_targets")).set_value("120")
        save_button(page).click().run()
        assert store.get("S0001").signal is not None
    elif action == "earlier date":
        page.date_input(key="as_of_date").set_value(date(2021, 6, 7)).run()
    else:
        page.date_input(key="as_of_date").set_value(date(2021, 3, 22)).run()

    assert not page.exception
    day = page.date_input(key="as_of_date").value
    assert isinstance(day, date)
    expiry = day + timedelta(days=90)
    close = 103.0 if action == "later cost basis week" else 100.0
    defaults = dict(
        method="manual",
        primary_field="close",
        primary_op="below",
        primary_timeframe="1w",
        primary_ref="price",
        primary_price=close,
        primary_targets="",
        primary_expiry=expiry,
    )
    defaults.update(
        primary_label="primary",
        thesis="",
        add_alternate=False,
        alternate_label="alternate",
        alternate_field="close",
        alternate_op="below",
        alternate_timeframe="1w",
        alternate_price=close,
        alternate_ref="price",
        alternate_targets="",
        alternate_expiry=expiry,
    )
    widgets = _scenario_widgets(page)
    for key, value in defaults.items():
        _assert_browser_reset(widgets[key], before[key], value)
    page.number_input(key=field(page, "primary_price")).set_value(90.0)
    page.text_input(key=field(page, "primary_targets")).set_value("120")
    save_button(page).click().run()
    saved = store.get("S0002" if action == "save" else "S0001")
    assert saved.method == "manual" and saved.signal is None and saved.anchors == ()
    assert saved.branches == (
        Branch(
            "primary",
            True,
            Invalidation("close", "below", "1w", price=90),
            (Target(price=120),),
            datetime.combine(expiry + timedelta(days=1), datetime.min.time(), UTC),
        ),
    )


@pytest.mark.parametrize("cost_basis", [False, True])
def test_picker_replaces_unavailable_choice_in_browser(repo: Path, cost_basis: bool) -> None:
    if cost_basis:
        from chartbook.test_overlays import check_inputs
        from chartbook.test_overlays import publish as publish_overlay

        publish_overlay(repo, *check_inputs(), sid="cost-basis")
    else:
        publish(repo / "data", "events", 19, closes={6: 90, 7: 101, 17: 90, 18: 100})
    page = draw_page()
    page.selectbox(key="overlay_method").set_value("F0001 v1" if cost_basis else "F0003 v1").run()
    previous = page.selectbox(key="start_signal")
    old_point = previous.value
    day = date(2021, 3, 8) if cost_basis else date(2021, 6, 7)
    page.date_input(key="as_of_date").set_value(day).run()
    picker = page.selectbox(key="start_signal")
    expected = day if cost_basis else date(2021, 5, 31)
    assert picker.value is not None and picker.value.signal_at.date() == expected
    assert picker.value != old_point
    _assert_browser_reset(picker, previous.id, picker.value)
    page.button(key="start_signal_button").click().run()
    assert not page.exception
    assert page.session_state["signal_draft"].signal.signal_at.date() == expected


def test_start_callback_refuses_an_unoffered_cost_basis_point(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st
    from chartbook.test_overlays import check_inputs
    from chartbook.test_overlays import publish as publish_overlay

    publish_overlay(repo, *check_inputs(), sid="cost-basis")
    original_button = st.button
    callback = {}

    def capture_button(*args, **kwargs):
        if kwargs.get("key") == "start_signal_button":
            callback.update(kwargs)
        return original_button(*args, **kwargs)

    monkeypatch.setattr(st, "button", capture_button)
    page = draw_page()
    page.selectbox(key="overlay_method").set_value("F0001 v1").run()
    page.date_input(key="as_of_date").set_value(date(2021, 3, 8)).run()
    old_point = page.selectbox(key="start_signal").value
    page.date_input(key="as_of_date").set_value(date(2021, 3, 22)).run()
    state = {"start_signal": old_point, "draft_anchors": []}
    messages = []
    monkeypatch.setattr(st, "session_state", state)
    monkeypatch.setattr(st, "warning", messages.append)
    callback["on_click"](*callback["args"])
    assert messages and "signal" in messages[0].lower()
    assert "signal_draft" not in state and state["draft_anchors"] == []


@pytest.mark.parametrize("trip", ["replay", "refused date"])
def test_full_manual_form_survives_without_saving(repo: Path, trip: str) -> None:
    page = draw_page()
    page.session_state["draft_anchors"] = [Anchor("L1", "level", "support", None, 80.0)]
    page.run()
    values: dict[str, object] = dict(
        method="owner method", thesis="wait for close", add_alternate=True
    )
    for prefix in ("primary", "alternate"):
        primary = prefix == "primary"
        for field, value in dict(
            label=f"my {prefix}",
            field="low" if primary else "high",
            op="below" if primary else "above",
            timeframe="1d" if primary else "1M",
            ref="L1" if primary else "price",
            price=75.0 if primary else 130.0,
            targets="120, 125" if primary else "85, 80",
            expiry=date(2021, 8, 11) if primary else date(2021, 9, 15),
        ).items():
            values[f"{prefix}_{field}"] = value
    widgets = _scenario_widgets(page)
    previous_ids = {key: widget.id for key, widget in widgets.items()}
    assert values.keys() == widgets.keys()
    for key, value in values.items():
        widgets[key].set_value(value)
    if trip == "replay":
        page.radio(key="mode").set_value("Replay").run()
        page.radio(key="mode").set_value("Draw").run()
    else:
        original = page.date_input(key="as_of_date").value
        page.date_input(key="as_of_date").set_value(date(2023, 1, 2)).run()
        assert any("holdout" in item.value for item in page.error)
        page.date_input(key="as_of_date").set_value(original).run()
    assert not page.exception
    widgets = _scenario_widgets(page)
    for key, value in values.items():
        _assert_browser_reset(widgets[key], previous_ids[key], value)
    # A real browser only sends unsubmitted fields on navigation outside a Streamlit form.
    assert all(not widget.proto.form_id for widget in widgets.values())


@pytest.mark.parametrize("edited", ["primary", "alternate"])
def test_only_untouched_expiry_follows_as_of_in_browser(repo: Path, edited: str) -> None:
    page = draw_page()
    untouched = "primary" if edited == "alternate" else "alternate"
    original_id = page.date_input(key=field(page, f"{untouched}_expiry")).id
    typed = date(2021, 8, 8)
    page.date_input(key=field(page, f"{edited}_expiry")).set_value(typed).run()
    for day in (date(2021, 5, 10), date(2021, 5, 17)):
        page.date_input(key="as_of_date").set_value(day).run()
        assert page.date_input(key=field(page, f"{edited}_expiry")).value == typed
        _assert_browser_reset(
            page.date_input(key=field(page, f"{untouched}_expiry")),
            original_id,
            day + timedelta(days=90),
        )


def test_starting_signal_refreshes_drawing_editor_in_browser(repo: Path) -> None:
    page = _start_reclaim(repo)
    (label,) = [widget for widget in page.text_input if widget.label == "Drawing label"]
    page.selectbox(key="start_signal").select_index(1).run()
    page.button(key="start_signal_button").click().run()
    (new_label,) = [widget for widget in page.text_input if widget.label == "Drawing label"]
    _assert_browser_reset(new_label, label.id, "range high")


@pytest.mark.parametrize("edited_alternate", [False, True])
def test_dropped_signal_uses_new_timeframe_for_untouched_fields(
    repo: Path, edited_alternate: bool
) -> None:
    from chartbook.test_overlays import bars, check_inputs, utc
    from chartbook.test_overlays import publish as publish_overlay

    weekly, observations = check_inputs()
    daily = bars(utc("2021-03-15"), "1d", [(100, 90, 95)])
    publish_overlay(repo, pl.concat([weekly, daily]), observations, sid="both-timeframes")
    page = draw_page()
    page.selectbox(key="overlay_method").set_value("F0001 v1").run()
    page.button(key="start_signal_button").click().run()
    if edited_alternate:
        page.selectbox(key=field(page, "alternate_timeframe")).set_value("1M").run()
    previous = page.selectbox(key=field(page, "alternate_timeframe")).id
    page.radio(key="timeframe").set_value("1d").run()
    assert "signal_draft" not in page.session_state
    _assert_browser_reset(
        page.selectbox(key=field(page, "alternate_timeframe")),
        previous,
        "1M" if edited_alternate else "1d",
    )
