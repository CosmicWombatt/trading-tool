"""Draw, save, and replay scenarios on curated snapshots."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

import polars as pl
import streamlit as st

from tt.access import DataAccess
from tt.chartbook.chart import OVERLAY_METHOD_NAMES, anchor_from_box, build_figure, parse_targets
from tt.chartbook.overlays import OverlayChoice, build_overlay, overlay_choices, overlay_label
from tt.chartbook.replay import check_as_of, default_as_of, replay_window
from tt.chartbook.scenarios import Anchor, Branch, Invalidation, Scenario, ScenarioStore
from tt.config import Config, load_config
from tt.paths import find_repo_root
from tt.registry import Registry
from tt.registry.families import FamilyError, family_path, load_family
from tt.registry.reads import RegistryReader

DrawingKind = Literal["zone", "level", "window"]


def now() -> datetime:
    return datetime.now(UTC)


def next_anchor_id(drafts: Sequence[Anchor], kind: DrawingKind) -> str:
    prefix = {"zone": "Z", "level": "L", "window": "W"}[kind]
    ids = {anchor.anchor_id for anchor in drafts}
    number = 1
    while f"{prefix}{number}" in ids:
        number += 1
    return f"{prefix}{number}"


def end_of_day_utc(day: date) -> datetime:
    return datetime.combine(day, time.max, tzinfo=UTC)


def as_of_for_date(day: date, bars: pl.DataFrame) -> datetime:
    latest = default_as_of(bars).astimezone(UTC)
    return latest if day == latest.date() else end_of_day_utc(day)


def instrument_for_series(config: Config, series_id: str) -> str:
    for instrument in config.instruments.values():
        if series_id in instrument.series:
            return instrument.id
    raise ValueError(f"No configured instrument owns series {series_id!r}")


@st.cache_data
def _snapshot_bars(data_root: Path, snapshot_id: str, _access: DataAccess) -> pl.DataFrame:
    # Streamlit hashes the repository and snapshot id, excluding the access object.
    return _access.bars()


def _clear_drafts() -> None:
    st.session_state["draft_anchors"] = []


def _anchor_form(
    box: Mapping[str, Sequence[str | float]], drafts: list[Anchor], log_scale: bool
) -> None:
    try:
        window = anchor_from_box(box, "window", next_anchor_id(drafts, "window"), "", y_log=False)
    except ValueError as error:
        st.error(str(error))
        return

    if st.session_state.get("anchor_box") != (box, log_scale):
        st.session_state["anchor_box"] = (box, log_scale)
        for key in (
            "anchor_kind",
            "anchor_label",
            "anchor_low",
            "anchor_high",
            "anchor_price",
            "anchor_start",
            "anchor_end",
        ):
            st.session_state.pop(key, None)

    # Streamlit reports box prices in price units even on a log axis.
    prices: dict[DrawingKind, Anchor] = {}
    for kind in ("zone", "level"):
        try:
            prices[kind] = anchor_from_box(box, kind, next_anchor_id(drafts, kind), "", y_log=False)
        except ValueError:
            # A time window only needs the horizontal extent of the selection.
            pass
    zone, level = prices.get("zone"), prices.get("level")
    assert window.time_1 is not None and window.time_2 is not None

    with st.form(key="add_anchor"):
        kind = st.radio(
            "Drawing type", ("zone", "level", "window"), key="anchor_kind", horizontal=True
        )
        label = st.text_input("Drawing label", key="anchor_label")
        low = st.number_input(
            "Zone low", value=zone.price_1 if zone else None, key="anchor_low", format="%.8g"
        )
        high = st.number_input(
            "Zone high", value=zone.price_2 if zone else None, key="anchor_high", format="%.8g"
        )
        price = st.number_input(
            "Level price", value=level.price_1 if level else None, key="anchor_price", format="%.8g"
        )
        start = st.date_input(
            "Window start (UTC)",
            window.time_1.date(),
            min_value=date.min,
            max_value=date.max,
            key="anchor_start",
        )
        end = st.date_input(
            "Window end (UTC, inclusive)",
            window.time_2.date(),
            min_value=date.min,
            max_value=date.max - timedelta(days=1),
            key="anchor_end",
        )
        submitted = st.form_submit_button("Add drawing")

    if submitted:
        if kind == "window":
            if start > end:
                st.error("Window end date must be on or after its start date")
                return
            anchor = replace(
                window,
                label=label,
                time_1=datetime.combine(start, time.min, tzinfo=UTC),
                time_2=datetime.combine(end + timedelta(days=1), time.min, tzinfo=UTC),
            )
        elif kind == "zone":
            if low is None or high is None or low >= high:
                st.error("Zone requires a low price below its high price")
                return
            anchor = replace(
                window,
                anchor_id=next_anchor_id(drafts, "zone"),
                type="zone",
                label=label,
                price_1=low,
                price_2=high,
            )
        else:
            if price is None:
                st.error("Level requires a price")
                return
            anchor = Anchor(next_anchor_id(drafts, "level"), "level", label, window.time_1, price)
        st.session_state["draft_anchors"] = [*drafts, anchor]
        st.session_state.pop("anchor_box", None)
        st.rerun()


@dataclass(frozen=True)
class _BranchForm:
    label: str
    invalidation: Invalidation
    targets: str
    expiry: date
    anchor_ids: tuple[str, ...]
    window_ids: tuple[str, ...]

    def build(self, *, primary: bool) -> Branch:
        try:
            targets = parse_targets(self.targets, self.anchor_ids, window_ids=self.window_ids)
        except ValueError as error:
            kind = "Primary" if primary else "Alternate"
            raise ValueError(f"{kind} branch: {error}") from None
        return Branch(self.label, primary, self.invalidation, targets, end_of_day_utc(self.expiry))


def _branch_fields(
    prefix: str,
    timeframe: str,
    refs: list[str],
    expiry: date,
    default_price: float,
    window_ids: tuple[str, ...],
) -> _BranchForm:
    label = st.text_input("Branch label", value=prefix, key=f"{prefix}_label")
    fields: tuple[Literal["close", "high", "low"], ...] = ("close", "high", "low")
    ops: tuple[Literal["below", "above"], ...] = ("below", "above")
    field = st.selectbox("Invalidation field", fields, key=f"{prefix}_field")
    op = st.selectbox("Invalidation condition", ops, key=f"{prefix}_op")
    ref = st.selectbox("Invalidation reference", refs, key=f"{prefix}_ref")
    price = st.number_input(
        "Invalidation price", value=default_price, key=f"{prefix}_price", format="%.8g"
    )
    targets = st.text_input(
        "Targets (prices or drawing ids, comma-separated, e.g. 20000, L1)", key=f"{prefix}_targets"
    )
    expiry_date = st.date_input(
        "Expiry (UTC)", expiry, min_value=date.min, max_value=date.max, key=f"{prefix}_expiry"
    )
    invalidation = (
        Invalidation(field, op, timeframe, price=price)
        if ref == "price"
        else Invalidation(field, op, timeframe, anchor_id=ref)
    )
    anchor_ids = tuple(ref for ref in refs if ref != "price")
    return _BranchForm(label, invalidation, targets, expiry_date, anchor_ids, window_ids)


def _scenario_form(
    config: Config,
    store: ScenarioStore,
    *,
    snapshot_id: str,
    as_of: datetime,
    series_id: str,
    timeframe: str,
    drafts: list[Anchor],
    default_price: float,
) -> None:
    previous_snapshot = st.session_state.get("draw_snapshot")
    st.session_state["draw_snapshot"] = snapshot_id
    refs = ["price", *(anchor.anchor_id for anchor in drafts if anchor.type != "window")]
    window_ids = tuple(anchor.anchor_id for anchor in drafts if anchor.type == "window")
    expiry = as_of.date() + timedelta(days=90)
    if st.session_state.get("default_expiry") != expiry:
        st.session_state["default_expiry"] = expiry
        for key in ("primary_expiry", "alternate_expiry"):
            st.session_state.pop(key, None)

    for key in ("primary_ref", "alternate_ref"):
        if st.session_state.get(key) not in refs:
            st.session_state.pop(key, None)

    with st.form(key="scenario"):
        method = st.text_input("Method", value="manual", key="method")
        thesis = st.text_area("Thesis", key="thesis")
        st.subheader("Primary branch")
        primary = _branch_fields("primary", timeframe, refs, expiry, default_price, window_ids)
        with st.expander("Alternate branch"):
            add_alternate = st.checkbox("Save alternate branch", key="add_alternate")
            alternate = _branch_fields(
                "alternate", timeframe, refs, expiry, default_price, window_ids
            )
        submitted = st.form_submit_button("Save scenario")

    if submitted:
        if previous_snapshot != snapshot_id:
            st.error("The live snapshot changed. Review the refreshed chart before saving.")
            return
        try:
            branches = [primary.build(primary=True)]
            if add_alternate:
                branches.append(alternate.build(primary=False))
            scenario_id = store.save(
                Scenario(
                    created_at=now(),
                    author="owner",
                    instrument=instrument_for_series(config, series_id),
                    series_id=series_id,
                    timeframe=timeframe,
                    snapshot_id=snapshot_id,
                    as_of=as_of,
                    method=method,
                    thesis=thesis,
                    anchors=tuple(drafts),
                    branches=tuple(branches),
                )
            )
        except ValueError as error:
            st.error(str(error))
        else:
            _clear_drafts()
            st.session_state["saved_scenario"] = scenario_id
            st.rerun()


def _method_picker(
    root: Path, access: DataAccess, series_id: str, timeframe: str
) -> tuple[OverlayChoice, str] | None:
    methods: dict[str, tuple[OverlayChoice, str]] = {}
    try:
        choices = overlay_choices(root, series_id, timeframe)
        if choices:
            reader = RegistryReader(Registry(access.data_root / "tt.duckdb"), access.mode)
            families = {
                family_id: load_family(family_path(root, family_id))
                for family_id in dict.fromkeys(choice.family_id for choice in choices)
            }
            for choice in choices:
                family = families[choice.family_id]
                variant = next(item for item in family.variants if item.id == choice.variant_id)
                key = f"{choice.family_id} {choice.variant_id}"
                name = OVERLAY_METHOD_NAMES[choice.signal]
                methods[key] = (
                    choice,
                    f"{key} · {name} · {overlay_label(reader, family, variant)}",
                )
    except FamilyError as error:
        st.sidebar.error(str(error))
        methods.clear()

    options = ["None", *methods]
    if st.session_state.get("overlay_method") not in options:
        st.session_state.pop("overlay_method", None)
    selected = st.sidebar.selectbox(
        "Method",
        options,
        key="overlay_method",
        format_func=lambda key: methods[key][1] if key in methods else key,
    )
    return methods.get(selected)


def _draw(
    config: Config,
    store: ScenarioStore,
    bars: pl.DataFrame,
    series_id: str,
    timeframe: str,
    access: DataAccess,
    log_scale: bool,
    method: tuple[OverlayChoice, str] | None,
) -> None:
    saved = st.session_state.pop("saved_scenario", None)
    if saved is not None:
        st.success(f"Saved scenario {saved}")
    if bars.is_empty():
        st.info(f"No {timeframe} bars for {series_id}.")
        return

    default_day = default_as_of(bars).astimezone(UTC).date()
    previous_default = st.session_state.get("default_as_of_date")
    if default_day != previous_default and st.session_state.get("as_of_date") == previous_default:
        st.session_state.pop("as_of_date", None)
    st.session_state["default_as_of_date"] = default_day
    day = st.date_input(
        "As-of date (UTC)",
        default_day,
        min_value=date.min,
        max_value=date.max - timedelta(days=90),
        key="as_of_date",
    )
    as_of = as_of_for_date(day, bars)
    try:
        check_as_of(as_of, config.settings.holdout_start, config.settings.holdout_end)
        visible, _ = replay_window(bars, as_of)
    except ValueError as error:
        st.error(str(error))
        return

    overlay = None
    label = None
    if method is not None:
        choice, label = method
        try:
            overlay = build_overlay(access, config, choice, as_of)
        except (FileNotFoundError, ValueError) as error:
            st.sidebar.error(str(error))

    drafts: list[Anchor] = st.session_state["draft_anchors"]
    figure = build_figure(
        visible,
        drafts,
        snapshot_id=access.snapshot_id,
        title=f"{series_id} {timeframe}",
        log_scale=log_scale,
        overlay=overlay,
        overlay_label=label,
    )
    event = st.plotly_chart(figure, key="draw_chart", on_select="rerun", selection_mode="box")
    boxes = event["selection"]["box"]
    if boxes:
        _anchor_form(boxes[-1], drafts, log_scale)
    if drafts:
        for anchor in drafts:
            st.text(f"{anchor.anchor_id} · {anchor.label or anchor.type}")
        st.button("Clear drawings", key="clear_drafts", on_click=_clear_drafts)

    _scenario_form(
        config,
        store,
        snapshot_id=access.snapshot_id,
        as_of=as_of,
        series_id=series_id,
        timeframe=timeframe,
        drafts=drafts,
        default_price=0.0 if visible.is_empty() else float(visible["close"][-1]),
    )


def _replay(data_root: Path, store: ScenarioStore, log_scale: bool) -> None:
    scenarios = {scenario.scenario_id: scenario for scenario in store.list()}
    if not scenarios:
        st.info("No saved scenarios yet.")
        return

    def label(scenario_id: str) -> str:
        scenario = scenarios[scenario_id]
        return (
            f"{scenario_id} · {scenario.series_id} {scenario.timeframe} · "
            f"as of {scenario.as_of.date()} · {scenario.thesis[:40]}"
        )

    selected = st.selectbox(
        "Saved scenario", list(scenarios), key="scenario_pick", format_func=label
    )
    scenario = scenarios[selected]
    try:
        access = DataAccess("live", data_root, snapshot_id=scenario.snapshot_id)
        bars = _snapshot_bars(data_root, access.snapshot_id, access).filter(
            (pl.col("series_id") == scenario.series_id)
            & (pl.col("timeframe") == scenario.timeframe)
        )
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not open snapshot {scenario.snapshot_id}: {error}")
        return

    step_key = f"replay_step_{selected}"
    step = st.session_state.get(step_key, 0)
    visible, hidden = replay_window(bars, scenario.as_of, step)
    back, forward, reset = st.columns(3)
    for column, label_text, key, next_step in (
        (back, "Step back", "step_back", max(step - 1, 0)),
        (forward, "Step forward", "step_forward", min(step + 1, step + hidden)),
        (reset, "Reset", "step_reset", 0),
    ):
        column.button(
            label_text, key=key, on_click=st.session_state.__setitem__, args=(step_key, next_step)
        )
    st.plotly_chart(
        build_figure(
            visible,
            scenario.anchors,
            snapshot_id=scenario.snapshot_id,
            as_of=scenario.as_of,
            title=f"{scenario.series_id} {scenario.timeframe}",
            log_scale=log_scale,
        ),
        key="replay_chart",
    )
    st.caption(f"{hidden} later bars hidden")
    st.text(scenario.thesis)
    for branch in scenario.branches:
        condition = branch.invalidation
        ref = condition.anchor_id if condition.anchor_id is not None else condition.price
        targets = ", ".join(
            str(target.anchor_id if target.anchor_id is not None else target.price)
            for target in branch.targets
        )
        st.subheader(branch.label)
        st.text(f"Invalidation: {condition.timeframe} {condition.field} {condition.op} {ref}")
        st.text(f"Targets: {targets}")
        st.text(f"Expiry: {branch.expiry.isoformat()}")


def render() -> None:
    st.title("Chartbook")
    root = find_repo_root(Path.cwd())
    data_root = root / "data"
    try:
        access = DataAccess("live", data_root)
    except FileNotFoundError:
        st.info("Run tt data update to publish a live snapshot.")
        return

    try:
        bars = _snapshot_bars(data_root, access.snapshot_id, access)
    except FileNotFoundError:
        bars = pl.DataFrame()
    series_ids = [] if bars.is_empty() else sorted(bars["series_id"].unique().to_list())
    default_series = "BTC.spot.bitstamp"
    with st.sidebar:
        series_id = st.selectbox(
            "Series",
            series_ids,
            index=series_ids.index(default_series) if default_series in series_ids else 0,
            key="series",
        )
        timeframe = st.radio("Timeframe", ("1d", "1w", "1M"), index=1, key="timeframe")
        log_scale = st.checkbox("Log scale", value=True, key="log_scale")
        mode = st.radio("Mode", ("Draw", "Replay"), key="mode")

    draw_context = (series_id, timeframe)
    if st.session_state.get("draw_context") != draw_context:
        st.session_state["draw_context"] = draw_context
        _clear_drafts()

    config = load_config(root)
    store = ScenarioStore(
        data_root / "tt.duckdb", config.settings.holdout_start, config.settings.holdout_end
    )
    if mode == "Replay":
        _replay(data_root, store, log_scale)
    elif series_id is None:
        st.info("The live snapshot has no bars. Run tt data update.")
    else:
        selected_bars = bars.filter(
            (pl.col("series_id") == series_id) & (pl.col("timeframe") == timeframe)
        )
        method = _method_picker(root, access, series_id, timeframe)
        _draw(config, store, selected_bars, series_id, timeframe, access, log_scale, method)
