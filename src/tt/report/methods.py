"""Gather visible method evidence, saved scenarios and data freshness."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import polars as pl

from tt.access import DataAccess
from tt.chartbook.replay import is_practice, latest_available_at
from tt.chartbook.scenarios import Branch, Outcome, Resolution, Scenario, ScenarioStore
from tt.config import Config, ConfigError
from tt.registry import Registry
from tt.registry.families import Family, FamilyError, Variant, check_family
from tt.registry.reads import RegistryReader, current_verdict
from tt.registry.runs import Verdict
from tt.signals import signal_for
from tt.store import snapshot
from tt.validate.scenario import scenario_levels


@dataclass(frozen=True)
class VariantReport:
    variant: Variant
    verdict: Verdict | None
    family_file_changed: bool


@dataclass(frozen=True)
class MethodReport:
    family_id: str
    family: Family | None
    error: str | None
    supported: tuple[VariantReport, ...]
    unvalidated: tuple[VariantReport, ...]


@dataclass(frozen=True)
class BranchReport:
    branch: Branch
    invalidation_price: float | None
    target_prices: tuple[float, ...]
    state: Outcome | Literal["practice", "open"]
    resolution: Resolution | None
    note: str | None
    past_expiry: bool


@dataclass(frozen=True)
class ScenarioReport:
    scenario: Scenario
    family_id: str | None
    branches: tuple[BranchReport, ...]


@dataclass(frozen=True)
class InputReport:
    series_id: str
    latest: date | None
    fetch_failing: bool


@dataclass(frozen=True)
class DataReport:
    status: snapshot.Status
    inputs: dict[str, tuple[InputReport, ...]]


def method_reports(repo_root: Path, registry: Registry) -> list[MethodReport]:
    """List every family file and classify its variants by the visible current verdict."""
    reader = RegistryReader(registry, "live")
    reports: list[MethodReport] = []
    for path in sorted((repo_root / "config/families").glob("*.yaml")):
        if not path.is_file():
            continue
        family_id = path.stem.partition("-")[0]
        try:
            family, sha256, _ = check_family(registry, repo_root, family_id)
        except (FamilyError, ConfigError) as error:
            reports.append(MethodReport(family_id, None, str(error), (), ()))
            continue
        verdicts = [
            (variant, current_verdict(reader, family, variant)) for variant in family.variants
        ]
        hashes = (
            dict(reader.runs(family_id).select("attempt_id", "family_sha256").iter_rows())
            if any(verdict is not None for _, verdict in verdicts)
            else {}
        )
        supported: list[VariantReport] = []
        unvalidated: list[VariantReport] = []
        for variant, verdict in verdicts:
            changed = verdict is not None and hashes[verdict.attempt_id] != sha256
            report = VariantReport(variant, verdict, changed)
            if verdict is not None and verdict.verdict == "supported":
                supported.append(report)
            else:
                unvalidated.append(report)
        reports.append(MethodReport(family_id, family, None, tuple(supported), tuple(unvalidated)))
    return reports


def _branch_report(
    scenario: Scenario,
    branch: Branch,
    resolution: Resolution | None,
    practice: bool,
    snapshot_note: str | None,
    now: datetime,
) -> BranchReport:
    state: Outcome | Literal["practice", "open"] = "practice" if practice else "open"
    if resolution is not None:
        state = resolution.outcome
    price = None
    targets: tuple[float, ...] = ()
    level_note = None
    try:
        levels = scenario_levels(scenario, branch)
    except Exception as error:
        level_note = f"Could not read scenario levels: {error}"
    else:
        if levels == "unsupported":
            level_note = "Trendline or window levels are unsupported."
        else:
            price, targets = levels.stop_price, levels.target_prices
    note = " ".join(message for message in (snapshot_note, level_note) if message)
    return BranchReport(
        branch,
        price,
        targets,
        state,
        resolution,
        note or None,
        # With a note, tt scenarios resolve leaves the branch open too.
        state == "open" and not note and branch.expiry <= now,
    )


def scenario_reports(store: ScenarioStore, data_root: Path, now: datetime) -> list[ScenarioReport]:
    """Read saved branches and check practice against each scenario's own snapshot."""
    scenarios = store.list()
    resolutions = store.resolutions()
    reports: list[ScenarioReport] = []
    for scenario in scenarios:
        practice = False
        note = None
        try:
            access = DataAccess("live", data_root, scenario.snapshot_id)
            latest = latest_available_at(access.bars(scenario.series_id, scenario.timeframe))
            practice = is_practice(scenario.as_of, latest)
        except (OSError, ValueError, pl.exceptions.PolarsError):
            note = f"Scenario snapshot {scenario.snapshot_id!r} is missing or unreadable."
        branches = tuple(
            _branch_report(
                scenario,
                branch,
                resolutions.get((scenario.scenario_id or "", position)),
                practice,
                note,
                now,
            )
            for position, branch in enumerate(scenario.branches)
        )
        family_id = scenario.signal.choice.family_id if scenario.signal else None
        reports.append(ScenarioReport(scenario, family_id, branches))
    return reports


def _latest(
    access: DataAccess, config: Config, series_id: str, timeframe: str, now: datetime
) -> date | None:
    visible = pl.col("available_at") <= now
    if series_id in config.observations:
        # Signals do not declare which fields they read, so report the field furthest behind.
        period = (
            access.observations(series_id)
            .group_by("field")
            .agg(pl.col("period_end").filter(visible & pl.col("value").is_not_null()).max())
        )["period_end"]
        oldest = None if period.has_nulls() else period.min()
        return oldest if isinstance(oldest, date) else None

    end = access.bars(series_id, timeframe).filter(visible)["bar_end"].max()
    if isinstance(end, datetime):
        return (end.astimezone(UTC) - timedelta(microseconds=1)).date()
    return None


def data_report(
    data_root: Path, config: Config, reports: Sequence[MethodReport], now: datetime
) -> DataReport:
    """Read snapshot health and the last covered day for each declared method input.

    A method whose signal cannot be built has no inputs, so the others still appear.
    """
    status = snapshot.status(data_root, now, config.settings.stale_after_hours)
    access = (
        DataAccess("live", data_root, status.current_id) if status.current_id is not None else None
    )
    inputs: dict[str, tuple[InputReport, ...]] = {}
    latest: dict[tuple[str, str], date | None] = {}
    failing = set(status.failed_series)
    for report in reports:
        family = report.family
        if family is None:
            continue
        try:
            series_ids = dict.fromkeys(
                series_id
                for variant in family.variants
                for series_id in signal_for(family, variant, config).spec.inputs
            )
        except ValueError:
            series_ids = {}
        items: list[InputReport] = []
        for series_id in series_ids:
            key = (series_id, family.timeframe)
            if key not in latest:
                latest[key] = (
                    _latest(access, config, series_id, family.timeframe, now)
                    if access is not None
                    else None
                )
            items.append(InputReport(series_id, latest[key], series_id in failing))
        inputs[family.id] = tuple(items)
    return DataReport(status, inputs)
