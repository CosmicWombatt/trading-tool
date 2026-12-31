"""Render method evidence, data freshness and saved scenarios."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import polars as pl
import streamlit as st
from duckdb import Error as DuckDBError

from tt.chartbook.chart import OVERLAY_METHOD_NAMES
from tt.chartbook.overlays import OverlayChoice, overlay_label
from tt.chartbook.scenarios import ScenarioStore
from tt.config import Config
from tt.registry import Registry
from tt.registry.families import Family, FamilyError, family_path, load_family
from tt.registry.reads import RegistryReader
from tt.report.methods import (
    BranchReport,
    DataReport,
    MethodReport,
    ScenarioReport,
    VariantReport,
    data_report,
    method_reports,
    scenario_reports,
)

_MISSING = "–"
_DATABASE_BUSY = "The database is in use by another command. Try again in a moment."
_STAGES = {"dev": "development", "confirm": "confirmation", "forward": "forward"}


def saved_signal_verdict(root: Path, reader: RegistryReader, choice: OverlayChoice) -> str:
    """Use the current verdict only if the saved choice matches the current variant."""
    try:
        family = load_family(family_path(root, choice.family_id))
    except (FamilyError, OSError):
        return "unvalidated"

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
        return overlay_label(reader, family, variant)
    return "unvalidated"


def expiry_date(expiry: datetime) -> date:
    """Return the last UTC day counted by an exclusive expiry."""
    return (expiry.astimezone(UTC) - timedelta(microseconds=1)).date()


def _data_section(
    root: Path, config: Config, methods: list[MethodReport], now: datetime
) -> DataReport | None:
    st.header("Data")
    try:
        report = data_report(root / "data", config, methods, now)
    except (OSError, ValueError, KeyError, TypeError, pl.exceptions.PolarsError) as error:
        st.error("Could not read the current snapshot.")
        st.text(str(error))
        return None

    status = report.status
    if status.current_id is None:
        st.info("Run tt data update to publish a live snapshot.")
    else:
        age = _MISSING if status.age_hours is None else f"{status.age_hours:.1f} hours"
        st.text(f"Snapshot {status.current_id[:8]} · age {age}")
    if status.stale:
        st.warning("Snapshot is stale: " + "; ".join(status.stale_reasons))
        if status.failed_series and all(
            method.error is None
            and (inputs := report.inputs.get(method.family_id))
            and not any(item.fetch_failing for item in inputs)
            for method in methods
        ):
            st.text("None of the failed downloads is used by the methods below.")
    return report


def _variant_row(family: Family, report: VariantReport) -> dict[str, str]:
    variant, verdict = report.variant, report.verdict
    settings = ", ".join(f"{name} = {value}" for name, value in variant.params.items())
    points = family.claim_type in {"event", "timing_window", "state_filter"}

    def effect(value: float | None, *, signed: bool = True) -> str:
        if value is None:
            return _MISSING
        if points:
            return format(value * 100, "+.1f" if signed else ".1f")
        return f"{value:.3g}"

    measured = effect(verdict.effect if verdict else None)
    minimum = effect(family.minimum_worthwhile_effect, signed=False)
    interval = _MISSING
    if verdict and verdict.ci_low is not None and verdict.ci_high is not None:
        interval = f"{effect(verdict.ci_low)} to {effect(verdict.ci_high)}"

    cases = (
        _MISSING if verdict is None or verdict.n_independent is None else str(verdict.n_independent)
    )
    tests = _MISSING if verdict is None or verdict.n_tests is None else str(verdict.n_tests)
    q = _MISSING if verdict is None or verdict.q_value is None else f"{verdict.q_value:.3f}"
    q_limit = family.evidence_required["q_value_max"]
    limit = f"{q_limit:.2f}" if round(q_limit, 2) == q_limit else str(q_limit)
    return {
        "Variant": variant.id,
        "Verdict": verdict.verdict.replace("_", " ") if verdict else "not tested yet",
        "Stage": _STAGES[verdict.stage] if verdict else _MISSING,
        "Effect": f"{measured} points" if points and measured != _MISSING else measured,
        "95% range": interval,
        "Minimum effect": f"{minimum} points" if points else minimum,
        "Cases (minimum)": f"{cases} ({family.evidence_required['min_independent_events']})",
        "q (limit)": f"{q} ({limit})",
        "Tests counted": tests,
        "Run id": verdict.attempt_id if verdict else _MISSING,
        "Settings": settings or _MISSING,
    }


def _family_heading(family: Family) -> str:
    name = OVERLAY_METHOD_NAMES.get(family.signal, family.signal)
    return f"{family.id} · {name}"


def _method(family: Family, variants: tuple[VariantReport, ...], data: DataReport | None) -> None:
    st.subheader(_family_heading(family))
    st.text(family.question)
    if data is not None:
        inputs = data.inputs[family.id]
        if not inputs:
            st.text("This signal cannot be built.")
        descriptions = []
        for item in inputs:
            coverage = "unknown" if item.latest is None else f"to {item.latest}"
            failure = " (latest download failed)" if item.fetch_failing else ""
            descriptions.append(f"{item.series_id} {coverage}{failure}")
        if descriptions:
            st.text("Its own data: " + " · ".join(descriptions))
    st.dataframe([_variant_row(family, variant) for variant in variants], hide_index=True)
    if any(variant.family_file_changed for variant in variants):
        st.text(f"The family file changed after this run. Run tt dev run {family.id} again.")


def _evidence(methods: list[MethodReport], data: DataReport | None) -> None:
    st.header("Supported")
    if not any(report.supported for report in methods):
        st.info("No method has a supported verdict yet.")
    for report in methods:
        if report.family is not None and report.supported:
            _method(report.family, report.supported, data)

    st.header("Unvalidated")
    st.caption("No supported verdict. Treat these as ideas still being tested.")
    for report in methods:
        if report.error is not None:
            st.subheader(report.family_id)
            st.text(report.error)
        elif report.family is not None and report.unvalidated:
            _method(report.family, report.unvalidated, data)


def _price(value: float | None) -> str:
    if value is None:
        return _MISSING
    if value >= 1000:
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return format(Decimal(f"{value:.6g}"), "f")


def _branch_state(report: BranchReport) -> str:
    resolution = report.resolution
    if resolution is not None:
        outcome = report.state.replace("_", " ")
        end = resolution.bar_end.astimezone(UTC)
        return (
            f"{outcome} at {_price(resolution.price)} "
            f"({resolution.timeframe} bar ending {end:%Y-%m-%d %H:%M} UTC, "
            f"snapshot {resolution.snapshot_id[:8]})"
        )
    if report.state == "practice":
        return "practice, replay only"
    if report.past_expiry:
        return "open, past its expiry: run tt scenarios resolve"
    return "open"


def _open_replay(scenario_id: str) -> None:
    st.session_state["scenario_pick"] = scenario_id
    st.session_state["mode"] = "Replay"


def _scenario(root: Path, reader: RegistryReader, report: ScenarioReport) -> None:
    scenario = report.scenario
    scenario_id = scenario.scenario_id
    with st.container(border=True, gap="xxsmall"):
        drawn = scenario.created_at.astimezone(UTC).date()
        as_of = scenario.as_of.astimezone(UTC).date()
        st.text(
            f"{scenario_id} · drawn {drawn} · {scenario.series_id} {scenario.timeframe} · "
            f"as of {as_of}"
        )
        if scenario.thesis.strip():
            st.text(scenario.thesis)
        if scenario.signal is not None:
            choice = scenario.signal.choice
            label = saved_signal_verdict(root, reader, choice)
            st.text(f"from {choice.family_id} {choice.variant_id} · {label}")
        for branch in report.branches:
            condition = branch.branch.invalidation
            stop = _price(branch.invalidation_price)
            targets = ", ".join(map(_price, branch.target_prices)) or _MISSING
            st.text(
                f"{branch.branch.label}: {_branch_state(branch)} · "
                f"invalidation {condition.timeframe} {condition.field} {condition.op} {stop} · "
                f"targets {targets} · expires {expiry_date(branch.branch.expiry)}"
            )
            if branch.note is not None:
                st.text(branch.note)
        st.button(
            "Open in Replay",
            key=f"open_replay_{scenario_id}",
            on_click=_open_replay,
            args=(scenario_id,),
        )


def render(root: Path, config: Config, store: ScenarioStore, now: datetime) -> None:
    st.title("Methods")
    data_root = root / "data"
    try:
        registry = Registry(data_root / "tt.duckdb")
        methods = method_reports(root, registry)
        scenarios = scenario_reports(store, data_root, now)
        try:
            data = _data_section(root, config, methods, now)
        except RuntimeError:
            # snapshot.status wraps exhausted database connection retries.
            st.error(_DATABASE_BUSY)
            return
        _evidence(methods, data)

        st.header("Scenarios")
        if not scenarios:
            st.info("No saved scenarios yet.")
            return
        headings = {
            report.family_id: _family_heading(report.family) if report.family else report.family_id
            for report in methods
        }
        groups: dict[str | None, list[ScenarioReport]] = {family_id: [] for family_id in headings}
        groups[None] = []
        for scenario in sorted(
            reversed(scenarios), key=lambda report: report.scenario.created_at, reverse=True
        ):
            groups.get(scenario.family_id, groups[None]).append(scenario)
        reader = RegistryReader(registry, "live")
        for family_id, group in groups.items():
            if group:
                st.subheader(headings[family_id] if family_id is not None else "Other")
                for scenario in group:
                    _scenario(root, reader, scenario)
    except DuckDBError:
        st.error(_DATABASE_BUSY)
