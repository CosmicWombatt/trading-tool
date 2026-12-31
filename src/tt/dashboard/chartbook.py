"""Draw, save, and replay scenarios on curated snapshots."""

from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from time import monotonic
from typing import Literal

import polars as pl
import streamlit as st
from duckdb import Error as DuckDBError

from tt.access import DataAccess
from tt.chartbook.chart import (
    OVERLAY_METHOD_NAMES,
    anchor_from_box,
    build_figure,
    build_replay_figure,
    parse_targets,
)
from tt.chartbook.drafts import draft_from_signal
from tt.chartbook.overlays import (
    Overlay,
    OverlayChoice,
    SignalPoint,
    build_overlay,
    overlay_choices,
    overlay_label,
)
from tt.chartbook.replay import (
    HoldoutAsOfError,
    check_as_of,
    default_as_of,
    is_practice,
    latest_available_at,
    replay_overlay,
    replay_window,
)
from tt.chartbook.scenarios import (
    Anchor,
    Branch,
    Invalidation,
    Scenario,
    ScenarioSignal,
    ScenarioStore,
)
from tt.config import Config, load_config
from tt.paths import find_repo_root
from tt.registry import Registry
from tt.registry.families import FamilyError, family_path, load_family
from tt.registry.reads import RegistryReader

DrawingKind = Literal["zone", "level", "window"]
_PRACTICE = "practice, replay only"
_COST_BASIS = "check.realised_price_filter@1"
_BRANCH_FIELDS = ("label", "field", "op", "timeframe", "ref", "price", "targets", "expiry")
_FORM_FIELDS = (
    "method",
    "thesis",
    "add_alternate",
    *(f"{branch}_{name}" for branch in ("primary", "alternate") for name in _BRANCH_FIELDS),
)
_SETTLING_SECONDS = 2.0


@dataclass
class _FormState:
    """The scenario form now on the page.

    A click can restart the page at any Streamlit call and brings the browser's old field
    values with it. Each form has its own number in its widget keys, so values and presses
    from an earlier form are ignored. This is a plain object because changing it is not a
    Streamlit call, so a restart cannot separate a save from its new form number.
    """

    number: int = 0
    last_number: int = 0
    saved_id: str | None = None
    # When a run first drew this form to the end; None until then.
    drawn_at: float | None = None
    clear_drafts: bool = False

    def reserve(self) -> int:
        """A number no form has used, so values left by an interrupted run stay unseen."""
        self.last_number += 1
        return self.last_number

    def renew(self, number: int | None = None) -> None:
        self.number = self.reserve() if number is None else number
        self.drawn_at = None

    def settling(self) -> bool:
        """Whether the browser may not have received this form yet."""
        return self.drawn_at is None or monotonic() - self.drawn_at < _SETTLING_SECONDS


def _form_state() -> _FormState:
    return st.session_state.setdefault("form_state", _FormState())


def _field(name: str) -> str:
    return f"{name}_{_form_state().number}"


def _renew_form(keep: Container[str] = _FORM_FIELDS) -> None:
    """Start a new form with the kept values; the others return to their defaults."""
    state, form = st.session_state, _form_state()
    number = form.reserve()
    for name in _FORM_FIELDS:
        for old in (name, f"{name}_edited"):
            if name in keep and f"{old}_{form.number}" in state:
                state[f"{old}_{number}"] = state[f"{old}_{form.number}"]
    form.renew(number)


def _clear_saved_drafts() -> None:
    """Clear a saved scenario's drawings. Its form is already new."""
    form = _form_state()
    if form.clear_drafts:
        st.session_state.pop("signal_draft", None)
        st.session_state["draft_anchors"] = []
        form.clear_drafts = False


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


def _expiry_at(day: date) -> datetime:
    return datetime.combine(day + timedelta(days=1), time.min, tzinfo=UTC)


def _expiry_date(expiry: datetime) -> date:
    return (expiry.astimezone(UTC) - timedelta(microseconds=1)).date()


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
    _clear_signal_draft()
    drafts: list[Anchor] = st.session_state.get("draft_anchors", [])
    if drafts:
        _renew_form()
    _remove_draft_anchors({anchor.anchor_id for anchor in drafts})


def _remove_draft_anchors(removed: set[str]) -> None:
    # Clear references before a new drawing can claim any of these ids.
    for prefix in ("primary", "alternate"):
        if st.session_state.get(_field(f"{prefix}_ref")) in removed:
            st.session_state[_field(f"{prefix}_price")] = None
            st.session_state[_field(f"{prefix}_ref")] = "price"
        targets = _field(f"{prefix}_targets")
        tokens = [token.strip() for token in st.session_state.get(targets, "").split(",")]
        if removed.intersection(tokens):
            st.session_state[targets] = ", ".join(token for token in tokens if token not in removed)
    drafts: list[Anchor] = st.session_state.get("draft_anchors", [])
    st.session_state["draft_anchors"] = [
        anchor for anchor in drafts if anchor.anchor_id not in removed
    ]


@dataclass(frozen=True)
class _SignalDraft:
    signal: ScenarioSignal
    snapshot_id: str
    bar_start: datetime
    anchor_ids: tuple[str, ...]
    needs_price: bool


def _clear_signal_draft() -> None:
    state = st.session_state
    started: _SignalDraft | None = state.get("signal_draft")
    if started is None:
        return
    # A dropped signal owns the primary branch. Keep the owner's alternate, including any
    # blank price left by removing a drawing reference.
    keep = {name for name in _FORM_FIELDS if name.startswith(("alternate_", "add_alternate"))}
    for name in ("alternate_price", "alternate_timeframe", "alternate_expiry"):
        if not state.get(_field(f"{name}_edited")) and state.get(_field(name)) is not None:
            keep.remove(name)
    _renew_form(keep)
    _remove_draft_anchors(set(started.anchor_ids))
    # Last, so an interrupted run drops the signal again.
    state.pop("signal_draft", None)


def _apply_signal_draft(
    overlay: Overlay, offered: Sequence[SignalPoint], as_of: datetime, snapshot_id: str
) -> None:
    point: SignalPoint | None = st.session_state.get("start_signal")
    if point is None or point not in offered:
        st.warning("That signal is no longer offered. Choose a visible signal to start a scenario.")
        return
    draft = draft_from_signal(overlay, point)
    # A press during a save gets here before the page has cleared the saved drawings.
    _clear_saved_drafts()
    # Without the old method, an interrupted start leaves a manual form, not a false signal.
    _renew_form(set(_FORM_FIELDS) - {"method"})
    started: _SignalDraft | None = st.session_state.pop("signal_draft", None)
    if started is not None:
        _remove_draft_anchors(set(started.anchor_ids))
    drafts: list[Anchor] = list(st.session_state["draft_anchors"])
    ids = {}
    for anchor in draft.anchors:
        assert anchor.type in ("level", "window")
        anchor_id = next_anchor_id(drafts, anchor.type)
        ids[anchor.anchor_id] = anchor_id
        drafts.append(replace(anchor, anchor_id=anchor_id))
    st.session_state["draft_anchors"] = drafts
    rule = draft.invalidation
    st.session_state.pop("editing_anchor", None)
    st.session_state[_field("primary_field")] = rule.field if rule else "close"
    st.session_state[_field("primary_op")] = rule.op if rule else "below"
    st.session_state[_field("primary_timeframe")] = (
        rule.timeframe if rule else overlay.choice.timeframe
    )
    st.session_state[_field("primary_ref")] = (
        ids[rule.anchor_id] if rule and rule.anchor_id else "price"
    )
    st.session_state[_field("primary_price")] = rule.price if rule else None
    st.session_state[_field("primary_targets")] = ", ".join(
        ids[target.anchor_id] if target.anchor_id else str(target.price) for target in draft.targets
    )
    st.session_state[_field("primary_expiry")] = _expiry_date(draft.expiry)
    if draft.expiry <= as_of:
        st.session_state["as_of_date"] = point.signal_at.astimezone(UTC).date()
    # Attach the signal after its fields, and name its method only once it is attached.
    st.session_state["signal_draft"] = _SignalDraft(
        ScenarioSignal(overlay.choice, point.signal_at),
        snapshot_id,
        point.bar_start,
        tuple(ids.values()),
        rule is None,
    )
    st.session_state[_field("method")] = draft.method


def _signal_picker(
    overlay: Overlay,
    latest_bar: datetime | None,
    as_of: datetime,
    snapshot_id: str,
    holdout: tuple[date, date],
) -> None:
    points = []
    for point in sorted(
        overlay.signals, key=lambda point: (point.signal_at, point.bar_start), reverse=True
    ):
        if overlay.choice.signal == _COST_BASIS and point.bar_start != latest_bar:
            continue
        if point.expiry <= as_of:
            try:
                check_as_of(point.signal_at, *holdout)
            except HoldoutAsOfError:
                continue
        points.append(point)
    if st.session_state.get("start_signal") not in points:
        st.session_state["start_signal"] = points[0] if points else None
    st.selectbox(
        "Start from signal",
        points,
        key="start_signal",
        format_func=lambda point: (
            f"{point.signal_at:%Y-%m-%d %H:%M} UTC · bar {point.bar_start.date()}"
        ),
        disabled=not points,
    )
    st.button(
        "Start scenario",
        key="start_signal_button",
        on_click=_apply_signal_draft,
        args=(overlay, points, as_of, snapshot_id),
        disabled=not points,
    )


def _anchor_form(
    box: Mapping[str, Sequence[str | float]], drafts: list[Anchor], log_scale: bool
) -> None:
    try:
        window = anchor_from_box(box, "window", next_anchor_id(drafts, "window"), "", y_log=False)
    except ValueError as error:
        st.error(str(error))
        return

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

    if (
        st.session_state.get("anchor_box") != (box, log_scale)
        or "anchor_kind" not in st.session_state
    ):
        st.session_state.update(
            anchor_box=(box, log_scale),
            anchor_kind="zone",
            anchor_label="",
            anchor_low=zone.price_1 if zone else None,
            anchor_high=zone.price_2 if zone else None,
            anchor_price=level.price_1 if level else None,
            anchor_start=window.time_1.date(),
            anchor_end=window.time_2.date(),
        )
    with st.form(key="add_anchor"):
        kind = st.radio(
            "Drawing type", ("zone", "level", "window"), key="anchor_kind", horizontal=True
        )
        label = st.text_input("Drawing label", key="anchor_label")
        low = st.number_input("Zone low", value=None, key="anchor_low", format="%.8g")
        high = st.number_input("Zone high", value=None, key="anchor_high", format="%.8g")
        price = st.number_input("Level price", value=None, key="anchor_price", format="%.8g")
        start = st.date_input(
            "Window start (UTC)",
            min_value=date.min,
            max_value=date.max,
            key="anchor_start",
        )
        end = st.date_input(
            "Window end (UTC, inclusive)",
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


def _edit_signal_drawing(drafts: list[Anchor], started: _SignalDraft) -> None:
    signal_drawings = {
        anchor.anchor_id: anchor for anchor in drafts if anchor.anchor_id in started.anchor_ids
    }
    if not signal_drawings:
        return
    if (
        "editing_anchor" not in st.session_state
        or st.session_state.get("edit_drawing_id") not in signal_drawings
    ):
        st.session_state["edit_drawing_id"] = next(iter(signal_drawings))
    selected = st.selectbox(
        "Edit signal drawing",
        list(signal_drawings),
        key="edit_drawing_id",
        format_func=lambda drawing_id: f"{drawing_id} · {signal_drawings[drawing_id].label}",
    )
    anchor = signal_drawings[selected]
    assert anchor.time_1 is not None
    original_end = _expiry_date(anchor.time_2) if anchor.time_2 is not None else None
    if st.session_state.get("editing_anchor") != anchor or "edit_label" not in st.session_state:
        st.session_state.update(
            editing_anchor=anchor,
            edit_label=anchor.label,
            edit_start=anchor.time_1.date(),
            edit_end=original_end,
            edit_price=anchor.price_1,
        )
    with st.form(f"edit_signal_drawing_{anchor.anchor_id}"):
        label = st.text_input("Drawing label", key="edit_label")
        start = st.date_input("Drawing start (UTC)", key="edit_start", min_value=date.min)
        end = None
        price = anchor.price_1
        if original_end is not None:
            end = st.date_input(
                "Window end (UTC, inclusive)",
                key="edit_end",
                min_value=date.min,
                max_value=date.max - timedelta(days=1),
            )
        else:
            price = st.number_input("Level price", value=None, key="edit_price", format="%.8g")
        submitted = st.form_submit_button("Apply drawing edits")
    if submitted:
        if (end is not None and end < start) or (end is None and price is None):
            st.error("Enter a level price or a window end on or after its start.")
            return
        edited = replace(
            anchor,
            label=label,
            time_1=(
                anchor.time_1
                if start == anchor.time_1.date()
                else datetime.combine(start, time.min, tzinfo=UTC)
            ),
            time_2=_expiry_at(end) if end is not None and end != original_end else anchor.time_2,
            price_1=price,
        )
        st.session_state["draft_anchors"] = [edited if item == anchor else item for item in drafts]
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
        return Branch(self.label, primary, self.invalidation, targets, _expiry_at(self.expiry))


def _prepare_scenario_fields(
    timeframe: str, last_close: float | None, expiry: date, started: _SignalDraft | None
) -> None:
    defaults: dict[str, object] = {"method": "manual", "thesis": "", "add_alternate": False}
    for branch in ("primary", "alternate"):
        defaults.update(
            {
                f"{branch}_label": branch,
                f"{branch}_field": "close",
                f"{branch}_op": "below",
                f"{branch}_timeframe": timeframe,
                f"{branch}_ref": "price",
                f"{branch}_price": last_close,
                f"{branch}_targets": "",
                f"{branch}_expiry": expiry,
            }
        )

    state = st.session_state
    if state.get("default_expiry") != expiry:
        untouched = {
            f"{branch}_expiry"
            for branch in ("primary", "alternate")
            if (branch == "alternate" or started is None)
            and not state.get(_field(f"{branch}_expiry_edited"))
        }
        if any(_field(name) in state for name in untouched):
            _renew_form(set(_FORM_FIELDS) - untouched)
        state["default_expiry"] = expiry
    settling = _form_state().settling()
    for name, value in defaults.items():
        if _field(name) not in state:
            state[_field(name)] = value
        elif settling:
            # Streamlit sends an assigned value to the browser only once. If a click
            # interrupted that run, the browser would show an empty field instead.
            state[_field(name)] = state[_field(name)]


def _remember_widgets(keys: Sequence[str]) -> None:
    # Hidden widget keys are cleaned up by Streamlit. Store their values separately
    # and assign them before the next render so the browser receives them on return.
    hidden = st.session_state.setdefault("hidden_draw_widgets", {})
    hidden.update({key: st.session_state[key] for key in keys if key in st.session_state})


def _hide_scenario_form() -> None:
    _clear_signal_draft()
    _remember_widgets([_field(name) for name in _FORM_FIELDS])


def _branch_fields(
    prefix: str,
    refs: list[str],
    window_ids: tuple[str, ...],
) -> _BranchForm:
    label = st.text_input("Branch label", key=_field(f"{prefix}_label"))
    fields: tuple[Literal["close", "high", "low"], ...] = ("close", "high", "low")
    ops: tuple[Literal["below", "above"], ...] = ("below", "above")
    field = st.selectbox("Invalidation field", fields, key=_field(f"{prefix}_field"))
    op = st.selectbox("Invalidation condition", ops, key=_field(f"{prefix}_op"))
    mark_alternate_edit = st.session_state.__setitem__ if prefix == "alternate" else None
    timeframes = ("1d", "1w", "1M")
    rule_frame = st.selectbox(
        "Invalidation timeframe",
        timeframes,
        key=_field(f"{prefix}_timeframe"),
        on_change=mark_alternate_edit,
        args=(_field("alternate_timeframe_edited"), True),
    )
    ref = st.selectbox("Invalidation reference", refs, key=_field(f"{prefix}_ref"))
    price = st.number_input(
        "Invalidation price",
        value=None,
        key=_field(f"{prefix}_price"),
        format="%.8g",
        on_change=mark_alternate_edit,
        args=(_field("alternate_price_edited"), True),
    )
    targets = st.text_input(
        "Targets (prices or drawing ids, comma-separated, e.g. 20000, L1)",
        key=_field(f"{prefix}_targets"),
    )
    expiry_date = st.date_input(
        "Expiry (UTC)",
        on_change=st.session_state.__setitem__,
        args=(_field(f"{prefix}_expiry_edited"), True),
        min_value=date.min,
        max_value=date.max - timedelta(days=1),
        key=_field(f"{prefix}_expiry"),
    )
    invalidation = (
        Invalidation(field, op, rule_frame, price=price)
        if ref == "price"
        else Invalidation(field, op, rule_frame, anchor_id=ref)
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
    last_close: float | None,
) -> None:
    form = _form_state()
    refs = ["price", *(anchor.anchor_id for anchor in drafts if anchor.type != "window")]
    window_ids = tuple(anchor.anchor_id for anchor in drafts if anchor.type == "window")
    started: _SignalDraft | None = st.session_state.get("signal_draft")
    expiry = as_of.date() + timedelta(days=90)
    # A new default expiry renews the form, which must not swallow a press of its Save button.
    pressed = bool(st.session_state.get(_field("save_scenario")))
    _prepare_scenario_fields(timeframe, last_close, expiry, started)
    for key in (_field("primary_ref"), _field("alternate_ref")):
        if st.session_state[key] not in refs:
            st.session_state[key] = "price"

    # Standalone inputs send edits on navigation as well as on Save.
    with st.container(border=True):
        method = st.text_input("Method", key=_field("method"), disabled=started is not None)
        thesis = st.text_area("Thesis", key=_field("thesis"))
        st.subheader("Primary branch")
        if started is not None and started.needs_price:
            st.caption("Type the invalidation")
        primary = _branch_fields("primary", refs, window_ids)
        submitted = st.button("Save scenario", key=_field("save_scenario")) or pressed

    with st.expander("Alternate branch"):
        add_alternate = st.checkbox("Save alternate branch", key=_field("add_alternate"))
        alternate = _branch_fields("alternate", refs, window_ids)

    if submitted:
        if st.session_state["draw_snapshot"] != snapshot_id:
            st.error("The live snapshot changed. Review the refreshed chart before saving.")
            return
        try:
            if last_close is None:
                raise ValueError("Saving requires a last visible close")
            if primary.invalidation.anchor_id is None and primary.invalidation.price is None:
                raise ValueError("Type the invalidation")
            branches = [primary.build(primary=True)]
            if add_alternate:
                branches.append(alternate.build(primary=False))
            saved_id = store.save(
                Scenario(
                    created_at=now(),
                    author="owner",
                    instrument=instrument_for_series(config, series_id),
                    series_id=series_id,
                    timeframe=timeframe,
                    snapshot_id=snapshot_id,
                    as_of=as_of,
                    method=started.signal.choice.signal if started is not None else method,
                    thesis=thesis,
                    anchors=tuple(drafts),
                    branches=tuple(branches),
                    signal=started.signal if started is not None else None,
                ),
                last_close=last_close,
            )
        except ValueError as error:
            st.error(str(error))
        else:
            # No Streamlit call may come between the save and these lines.
            form.renew()
            form.saved_id, form.clear_drafts = saved_id, True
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
        st.session_state["overlay_method"] = "None"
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
    form = _form_state()
    _clear_saved_drafts()
    if not form.settling():
        form.saved_id = None
    if form.saved_id is not None:
        st.success(f"Saved scenario {form.saved_id}")
    if bars.is_empty():
        _hide_scenario_form()
        st.info(f"No {timeframe} bars for {series_id}.")
        return

    # Reruns must not accept new data silently: only the button moves this to a later snapshot.
    if st.session_state.setdefault("draw_snapshot", access.snapshot_id) != access.snapshot_id:
        st.warning(
            "New data was published while this page was open, and the chart now shows it. "
            "Drawings started from a signal were cleared. Check the chart before saving."
        )
        st.button(
            "I have checked the new chart",
            key="accept_snapshot",
            on_click=st.session_state.__setitem__,
            args=("draw_snapshot", access.snapshot_id),
        )

    latest = default_as_of(bars).astimezone(UTC)
    default_day = latest.date()
    previous_default = st.session_state.get("default_as_of_date")
    if "as_of_date" not in st.session_state or (
        default_day != previous_default and st.session_state["as_of_date"] == previous_default
    ):
        st.session_state["as_of_date"] = default_day
    st.session_state["default_as_of_date"] = default_day
    day = st.date_input(
        "As-of date (UTC)",
        min_value=date.min,
        max_value=date.max - timedelta(days=90),
        key="as_of_date",
    )
    as_of = as_of_for_date(day, bars)
    holdout = config.settings.holdout_start, config.settings.holdout_end
    try:
        check_as_of(as_of, *holdout)
        visible, _ = replay_window(bars, as_of)
    except ValueError as error:
        _hide_scenario_form()
        st.error(str(error))
        return

    latest_bar = None if visible.is_empty() else visible["bar_start"][-1]
    started: _SignalDraft | None = st.session_state.get("signal_draft")
    if started is not None and (
        as_of < started.signal.signal_at
        or access.snapshot_id != started.snapshot_id
        or (started.signal.choice.signal == _COST_BASIS and started.bar_start != latest_bar)
    ):
        _clear_signal_draft()
        started = None

    overlay = None
    label = None
    if method is not None:
        choice, label = method
        try:
            overlay = build_overlay(access, config, choice, as_of)
        except (FileNotFoundError, ValueError) as error:
            st.sidebar.error(str(error))
    if overlay is not None:
        _signal_picker(overlay, latest_bar, as_of, access.snapshot_id, holdout)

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
    if started is not None:
        _edit_signal_drawing(drafts, started)

    if is_practice(as_of, latest):
        st.caption(_PRACTICE)
    _scenario_form(
        config,
        store,
        snapshot_id=access.snapshot_id,
        as_of=as_of,
        series_id=series_id,
        timeframe=timeframe,
        drafts=drafts,
        last_close=None if visible.is_empty() else float(visible["close"][-1]),
    )


def _replay_verdict(root: Path, access: DataAccess, choice: OverlayChoice) -> str:
    try:
        family = load_family(family_path(root, choice.family_id))
        variant = next((item for item in family.variants if item.id == choice.variant_id), None)
        if (
            variant is not None
            and variant.params == choice.params
            and family.signal == choice.signal
            and family.timeframe == choice.timeframe
            and family.outcome["series"] == choice.series_id
            and family.outcome.get("max_bars") == choice.horizon_bars
            and family.outcome.get("confirm_within_bars") == choice.confirm_bars
        ):
            reader = RegistryReader(Registry(access.data_root / "tt.duckdb"), access.mode)
            return overlay_label(reader, family, variant)
    except (FamilyError, DuckDBError, OSError):
        pass
    return "unvalidated"


def _replay(root: Path, config: Config, store: ScenarioStore, log_scale: bool) -> None:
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
    data_root = root / "data"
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
    overlay = None
    try:
        overlay = replay_overlay(access, config, scenario, visible)
    except (FileNotFoundError, ValueError):
        pass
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
        build_replay_figure(visible, scenario, overlay, log_scale=log_scale),
        key="replay_chart",
    )
    if scenario.signal is not None:
        if overlay is None:
            st.caption("overlay unavailable")
        verdict = (
            _replay_verdict(root, access, scenario.signal.choice) if overlay else "unvalidated"
        )
        st.caption(verdict)
    if is_practice(scenario.as_of, latest_available_at(bars)):
        st.caption(_PRACTICE)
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
    st.session_state.update(st.session_state.pop("hidden_draw_widgets", {}))
    st.title("Chartbook")
    root = find_repo_root(Path.cwd())
    data_root = root / "data"
    config = load_config(root)
    store = ScenarioStore(
        data_root / "tt.duckdb", config.settings.holdout_start, config.settings.holdout_end
    )
    with st.sidebar:
        draw_controls = st.container()
        log_scale = st.checkbox("Log scale", value=True, key="log_scale")
        mode = st.radio("Mode", ("Draw", "Replay"), key="mode")
    if mode == "Replay":
        # Keep Draw widgets across the switch without opening the current snapshot.
        _remember_widgets(("series", "timeframe", "overlay_method", "as_of_date"))
        _remember_widgets([_field(name) for name in _FORM_FIELDS])
        if (data_root / "tt.duckdb").is_file():
            _replay(root, config, store, log_scale)
        else:
            st.info("No saved scenarios yet.")
        return

    try:
        access = DataAccess("live", data_root)
    except FileNotFoundError:
        _hide_scenario_form()
        st.info("Run tt data update to publish a live snapshot.")
        return

    try:
        bars = _snapshot_bars(data_root, access.snapshot_id, access)
    except FileNotFoundError:
        bars = pl.DataFrame()
    if bars.is_empty():
        _hide_scenario_form()
        st.info("The live snapshot has no bars. Run tt data update.")
        return

    series_ids = sorted(bars["series_id"].unique().to_list())
    default_series = "BTC.spot.bitstamp"
    with draw_controls:
        series_id = st.selectbox(
            "Series",
            series_ids,
            index=series_ids.index(default_series) if default_series in series_ids else 0,
            key="series",
        )
        timeframe = st.radio("Timeframe", ("1d", "1w", "1M"), index=1, key="timeframe")

    if series_id is None:
        _hide_scenario_form()
        st.info("The live snapshot has no bars. Run tt data update.")
        return

    draw_context = (series_id, timeframe)
    if st.session_state.get("draw_context") != draw_context:
        _clear_drafts()
        st.session_state["draw_context"] = draw_context

    selected_bars = bars.filter(
        (pl.col("series_id") == series_id) & (pl.col("timeframe") == timeframe)
    )
    method = _method_picker(root, access, series_id, timeframe)
    _draw(config, store, selected_bars, series_id, timeframe, access, log_scale, method)
    # An interrupted run never gets here, so a late click cannot swallow the message.
    form = _form_state()
    if form.drawn_at is None:
        form.drawn_at = monotonic()
