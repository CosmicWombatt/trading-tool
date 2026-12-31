"""Write the owner's summary of the last complete UTC week."""

import json
import re
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

from tt.access import DataAccess
from tt.alerts.rules import _Change, _describe_change
from tt.chartbook.scenarios import ScenarioStore
from tt.config import Config
from tt.registry import Registry
from tt.registry.reads import RegistryReader, current_verdict
from tt.registry.runs import Verdict
from tt.report.methods import MethodReport, data_report, method_reports, scenario_reports
from tt.store.snapshot import read_current

_PRICES = {
    "BTC.spot.bitstamp": "Bitcoin",
    "XAU.tradable.GLD": "Gold (GLD)",
    "XAG.tradable.SLV": "Silver (SLV)",
    "ASX200.spot.yahoo": "ASX 200",
    "AUDUSD.spot.fred": "AUD/USD",
}
_STAGES = {"dev": "development", "confirm": "confirmation", "forward": "forward"}
_MARKDOWN = re.compile(r"([\\`*|]|(?<!\w)_|_(?!\w)|<(?=[A-Za-z/!?])|\](?=\())")
_AUTOLINK = re.compile(r"\b(https?:/)(?=/)|\b(www)(?=\.)", re.IGNORECASE)
_LEADING_MARKDOWN = re.compile(
    r"^(\d{1,9})([.)])(?= |$)|^(#(?=#{0,5}(?: |$))|[+-](?= |$)|>|-(?=--+$)|\[(?=[ xX]\] ))"
)
_AUDUSD = "AUDUSD.spot.fred"


def _text(value: str, *, at_line_start: bool = False) -> str:
    inline = _MARKDOWN.sub(r"\\\1", " ".join(value.split()))
    inline = _AUTOLINK.sub(r"\1\2\\", inline)
    if at_line_start:
        # A Markdown list item can itself start with a heading or another list.
        inline = _LEADING_MARKDOWN.sub(r"\1\\\2\3", inline)
    return inline


def _price(value: float, series: str) -> str:
    decimals = 4 if series == _AUDUSD else 2
    return f"{value:,.{decimals}f}"


def _data(
    root: Path, config: Config, methods: list[MethodReport], now: datetime
) -> tuple[list[str], str | None]:
    try:
        data = data_report(root, config, methods, now)
        status = data.status
    except (OSError, ValueError, KeyError, TypeError, pl.exceptions.PolarsError) as error:
        try:
            current = read_current(root)
        except (OSError, ValueError):
            current = None
        return ["- Could not read snapshot health.", f"- {_text(str(error))}"], current
    lines = ["- No live snapshot yet."]
    if status.current_id is not None:
        age = "age unknown" if status.age_hours is None else f"{status.age_hours:.1f} hours old"
        lines = [f"- Live snapshot {_text(status.current_id[:8])} is {age}."]
    lines.extend(
        f"- Data needs attention ({_text(reason)})."
        for reason in status.stale_reasons
        if not reason.startswith("fetch failing: ")
    )
    if status.failed_series:
        lines.append(f"- Downloads failing: {_text(', '.join(status.failed_series))}.")
        inputs = {item.series_id for items in data.inputs.values() for item in items}
        if inputs.isdisjoint(status.failed_series):
            lines.append("- No method uses them.")
    else:
        lines.append("- No failing downloads recorded.")
    return lines, status.current_id


def _prices(
    root: Path, snapshot_id: str, start: datetime, end: datetime, now: datetime
) -> list[str]:
    try:
        access = DataAccess("live", root, snapshot_id)
    except (OSError, ValueError):
        return ["- Could not open the live snapshot for prices."]
    lines = []
    for series, name in _PRICES.items():
        try:
            if series == _AUDUSD:
                values = (
                    access.observations(series, "value")
                    .filter((pl.col("available_at") <= now) & (pl.col("period_date") < end.date()))
                    .sort("period_date", "available_at", "vintage")
                    .unique(subset="period_date", keep="last", maintain_order=True)
                    .select("period_date", "value")
                )
                in_week = pl.col("period_date") >= start.date()
            else:
                values = (
                    access.bars(series, "1d")
                    .filter((pl.col("available_at") <= now) & (pl.col("bar_end") <= end))
                    .sort("bar_end", "available_at")
                    .select("bar_end", "label_date", pl.col("close").alias("value"))
                )
                in_week = pl.col("bar_end") > start

            values = values.filter(pl.col("value").is_finite())
            latest = values.filter(in_week).select(pl.exclude("bar_end")).tail(1)
            if latest.is_empty():
                lines.append(f"- {name} ({series}) — no data for the week.")
                continue
            day, value = latest.row(0)
            before = values.filter(~in_week)["value"]
            change = "no earlier close for comparison"
            if not before.is_empty():
                previous = before[-1]
                change = f"{(value / previous - 1):+.1%}" if previous else "earlier close was zero"
            lines.append(f"- {name} ({series}) — {_price(value, series)} on {day}, {change}.")
        except (OSError, ValueError, pl.exceptions.PolarsError):
            lines.append(f"- {name} ({series}) — could not read price data.")
    return lines


def _verdict_lines(verdict: Verdict, claim_type: str | None, question: str | None) -> list[str]:
    points = claim_type in {"event", "state_filter", "timing_window"}

    def effect(value: float | None) -> str:
        if value is None or not isfinite(value):
            return "unavailable"
        return f"{value * 100:+.1f} points" if points else f"{value:.3g}"

    interval = (
        f"{effect(verdict.ci_low)} to {effect(verdict.ci_high)}"
        if verdict.ci_low is not None and verdict.ci_high is not None
        else "unavailable"
    )
    q = verdict.q_value
    q_value = f"{q:.3g}" if q is not None and isfinite(q) else "unavailable"
    rule = _text(f"{verdict.family_id}/{verdict.variant_id}")
    return [
        f"- {rule} — {_text(question)}" if question else f"- {rule}",
        f"  - {verdict.verdict.replace('_', ' ').capitalize()} in {_STAGES[verdict.stage]} "
        f"on {verdict.decided_at.date()}, effect {effect(verdict.effect)}, 95% range {interval}, "
        f"q-value {q_value}, run {_text(verdict.attempt_id)}.",
    ]


def _supported_state(
    rows: list[tuple[datetime, str, datetime]], claim_type: str, start: datetime
) -> list[str]:
    if not rows:
        return ["No forward state recorded."]
    latest_at, latest_state, _ = rows[0]
    previous = None
    changes = 0
    active = 0
    latest_active = None
    stateful = claim_type in ("state_filter", "strategy")
    for stamp, state, recorded_at in rows:
        if stamp >= latest_at:
            old = json.loads(latest_state)[0]["value"]
            new = json.loads(state)[0]["value"]
            if stateful and old != new and recorded_at >= start:
                previous = old
                changes += 1
            latest_at, latest_state = stamp, state
        if not stateful and recorded_at >= start:
            events = [row for row in json.loads(state) if row["value"] is True]
            if events:
                active += len(events)
                if latest_active is None or stamp > latest_active.signal_at:
                    latest_active = _Change(stamp, json.dumps(events))

    if not stateful:
        if latest_active is None:
            return ["No new signal recorded this week."]
        description = _describe_change(claim_type, latest_active).splitlines()
        return [
            f"{active} recorded this week.",
            f"{description[0]} ({latest_active.signal_at.date()}).",
            *description[1:],
        ]

    value = json.loads(latest_state)[0]["value"]
    if value is None:
        description = "State unavailable"
    else:
        description = _describe_change(
            claim_type, _Change(latest_at, latest_state, previous=previous)
        )
    summary = [f"{description} (signal dated {latest_at.date()})."]
    if changes > 1:
        summary.append(f"{changes} changes recorded this week.")
    if changes == 0:
        summary.append("No change recorded this week.")
    return summary


class _WeekReader(RegistryReader):
    def __init__(self, registry: Registry, end: datetime) -> None:
        super().__init__(registry, "live")
        self._end = end

    def verdicts(self, family_id: str | None = None) -> pl.DataFrame:
        return super().verdicts(family_id).filter(pl.col("decided_at") < self._end)


def _supported_verdicts(
    reader: _WeekReader, methods: list[MethodReport], end: datetime
) -> dict[tuple[str, str], Verdict]:
    verdicts: dict[tuple[str, str], Verdict] = {}
    for method in methods:
        family = method.family
        if family is None:
            continue
        for item in method.supported:
            verdict = item.verdict
            assert verdict is not None
            if verdict.decided_at >= end:
                verdict = current_verdict(reader, family, item.variant)
            if verdict is not None and verdict.verdict == "supported":
                verdicts[family.id, item.variant.id] = verdict
    return verdicts


def _check_note(checked_at: datetime, status: str, detail: str | None, old_gap: bool) -> list[str]:
    if status == "error":
        return [f"Latest check failed on {checked_at.date()}."]
    if status == "waiting":
        label = "Old gap" if old_gap else "Waiting for new data"
        reason = f" ({_text(detail.removeprefix('Waiting for '))})" if detail else ""
        return [f"{label}{reason}."]
    return []


def _monitoring(
    registry: Registry,
    methods: list[MethodReport],
    supported_verdicts: dict[tuple[str, str], Verdict],
    start: datetime,
    end: datetime,
) -> tuple[list[str], list[str], list[str]]:
    supported: list[str] = []
    unvalidated: list[str] = []
    families = {method.family_id: method.family for method in methods}
    with registry._connection() as conn:
        locked = {family for (family,) in conn.execute("SELECT family_id FROM families").fetchall()}
        counts = {
            (family, variant): count
            for family, variant, count in conn.execute(
                """
                SELECT family_id, variant_id, count(*) FROM forward_record
                WHERE recorded_at >= ? AND recorded_at < ? GROUP BY family_id, variant_id
                """,
                [start, end],
            ).fetchall()
        }
        check_rows = conn.execute(
            """
                SELECT c.family_id, c.variant_id, c.checked_at, c.status, c.detail, c.n_changed,
                    EXISTS (
                        SELECT 1 FROM forward_record r
                        WHERE r.family_id = c.family_id AND r.variant_id = c.variant_id
                            AND r.signal_at > c.held_from
                    )
                FROM forward_checks c WHERE c.checked_at >= ? AND c.checked_at < ?
                QUALIFY row_number() OVER (
                    PARTITION BY c.family_id, c.variant_id
                    ORDER BY c.checked_at DESC, c.status, c.detail, c.n_changed DESC,
                        c.held_from, c.held_to
                ) = 1
                """,
            [start, end],
        ).fetchall()
        checks = {
            (family, variant): (checked_at, status, detail, old_gap, changed)
            for family, variant, checked_at, status, detail, changed, old_gap in check_rows
        }
        for method in methods:
            family = method.family
            if family is None:
                unvalidated.append(f"- {_text(method.family_id)} — {_text(method.error or '')}")
                continue
            for item in method.supported:
                rule = (family.id, item.variant.id)
                verdict = supported_verdicts.get(rule)
                if verdict is None:
                    continue
                supported.append(f"- {_text('/'.join(rule))} — {_text(family.question)}")
                supported.append(
                    f"  - Supported in {_STAGES[verdict.stage]}, run {_text(verdict.attempt_id)}."
                )
                if family.id not in locked:
                    supported.append("  - Not locked, so nothing is recorded.")
                    continue
                rows = conn.execute(
                    """
                    WITH records AS (
                        SELECT signal_at, state, recorded_at FROM forward_record
                        WHERE family_id = ? AND variant_id = ? AND recorded_at < ?
                    ), baseline AS (
                        SELECT * FROM records WHERE recorded_at < ?
                        ORDER BY signal_at DESC LIMIT 1
                    )
                    SELECT * FROM baseline
                    UNION ALL
                    SELECT * FROM records WHERE recorded_at >= ?
                    ORDER BY recorded_at, signal_at
                    """,
                    [*rule, end, start, start],
                ).fetchall()
                details = _supported_state(rows, family.claim_type, start)
                supported.extend(f"  - {_text(line, at_line_start=True)}" for line in details)
                if rule in checks:
                    checked_at, status, detail, old_gap, changed = checks[rule]
                    supported.extend(
                        f"  - {line}" for line in _check_note(checked_at, status, detail, old_gap)
                    )
                    if changed:
                        supported.append(
                            f"  - Latest check would revise {changed} previously recorded "
                            f"{'state' if changed == 1 else 'states'}."
                        )

        alerts = [
            f"- {_text(f'{family}/{variant}')} — sent {sent_at:%Y-%m-%d %H:%M:%S} UTC "
            f"for the signal dated {signal_at.date()}."
            for family, variant, sent_at, signal_at in conn.execute(
                """
                SELECT family_id, variant_id, sent_at, signal_at FROM alerts
                WHERE status = 'sent' AND sent_at >= ? AND sent_at < ?
                ORDER BY sent_at, family_id, variant_id, day
                """,
                [start, end],
            ).fetchall()
        ]

    unvalidated_rules = {
        (method.family_id, item.variant.id)
        for method in methods
        for item in (*method.supported, *method.unvalidated)
    }
    for rule in sorted(
        (unvalidated_rules | counts.keys() | checks.keys()) - supported_verdicts.keys()
    ):
        family = families.get(rule[0])
        name = _text("/".join(rule))
        unvalidated.append(f"- {name} — {_text(family.question)}" if family else f"- {name}")
        if rule[0] not in locked:
            unvalidated.append("  - Not locked, so nothing is recorded.")
            continue
        count = counts.get(rule, 0)
        unvalidated.append(f"  - {count} {'state' if count == 1 else 'states'} recorded.")
        if rule in checks:
            checked_at, status, detail, old_gap, _ = checks[rule]
            unvalidated.extend(
                f"  - {line}" for line in _check_note(checked_at, status, detail, old_gap)
            )
    return supported, unvalidated, alerts


def _scenarios(
    root: Path, config: Config, start: datetime, end: datetime, now: datetime
) -> list[str]:
    settings = config.settings
    store = ScenarioStore(root / "tt.duckdb", settings.holdout_start, settings.holdout_end)
    saved: list[str] = []
    resolved: list[str] = []
    expiring: list[str] = []
    for item in scenario_reports(store, root, now):
        scenario = item.scenario
        name = f"{_text(scenario.scenario_id or '')} ({_text(scenario.series_id)})"
        if start <= scenario.created_at < end:
            practice = (
                " — practice, replay only"
                if any(branch.state == "practice" for branch in item.branches)
                else ""
            )
            saved.append(f"- {name}, saved {scenario.created_at.date()}{practice}.")
            if scenario.thesis.strip():
                saved.append(f"  - {_text(scenario.thesis, at_line_start=True)}")
        for info in item.branches:
            branch = info.branch
            label = _text(branch.label)
            result = info.resolution
            if result is not None and start <= result.resolved_at < end:
                day = (result.bar_end - timedelta(microseconds=1)).date()
                resolved.append(
                    f"- {name}, {label} — {result.outcome.replace('_', ' ')} at "
                    f"{_price(result.price, scenario.series_id)} "
                    f"(bar date {day}, resolved {result.resolved_at.date()})."
                )
            if info.state == "open" and now < branch.expiry <= now + timedelta(days=14):
                if info.note and info.note.startswith("Scenario snapshot "):
                    expiring.append(f"- {name}, {label} — {_text(info.note)}")
                else:
                    expires = branch.expiry.astimezone(UTC).isoformat(sep=" ")
                    expiring.append(f"- {name}, {label} — expires {expires}.")
    return [
        "### Saved",
        "",
        *(saved or ["No scenarios saved this week."]),
        "",
        "### Resolved",
        "",
        *(resolved or ["No scenarios resolved this week."]),
        "",
        "### Expiring in the next 14 days",
        "",
        *(expiring or ["No open scenarios expiring soon."]),
    ]


def write_weekly(repo_root: Path, config: Config, now: datetime) -> Path:
    """Write and return the report path using the caller's clock."""
    if now.utcoffset() is None:
        raise ValueError("Weekly report time must be timezone-aware")
    now = now.astimezone(UTC)
    end = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=now.weekday())
    start = end - timedelta(days=7)
    data_root = repo_root / "data"
    registry = Registry(data_root / "tt.duckdb")
    methods = method_reports(repo_root, registry)
    data, snapshot_id = _data(data_root, config, methods, now)
    prices = (
        _prices(data_root, snapshot_id, start, end, now)
        if snapshot_id
        else [f"- {name} ({series}) — no data for the week." for series, name in _PRICES.items()]
    )
    reader = _WeekReader(registry, end)
    supported_verdicts = _supported_verdicts(reader, methods, end)
    supported, unvalidated, alerts = _monitoring(registry, methods, supported_verdicts, start, end)
    new_supported: list[str] = []
    new_unvalidated: list[str] = []
    families = {item.family_id: item.family for item in methods}
    verdicts = (
        RegistryReader(registry, "live")
        .verdicts()
        .filter(pl.col("decided_at").is_between(start, end, closed="left"))
    )
    for row in verdicts.sort(
        "decided_at", "family_id", "variant_id", "stage", "attempt_id"
    ).iter_rows(named=True):
        verdict = Verdict(**row)
        group = new_supported if verdict.verdict == "supported" else new_unvalidated
        family = families.get(verdict.family_id)
        group.extend(
            _verdict_lines(
                verdict, family.claim_type if family else None, family.question if family else None
            )
        )

    sections = {
        "Data": data,
        "Prices": prices,
        "Supported methods": (supported or ["No methods currently have a supported verdict."])
        + ["", "### New supported verdicts", ""]
        + (new_supported or ["No new supported verdicts this week."]),
        "Unvalidated methods": (unvalidated or ["No unvalidated methods recorded."])
        + ["", "### New unvalidated verdicts", ""]
        + (new_unvalidated or ["No new unvalidated verdicts this week."]),
        "Alerts sent": alerts or ["No alerts sent this week."],
        "Scenarios": _scenarios(data_root, config, start, end, now),
    }
    lines = [f"# Weekly report — {start.date()} to {(end - timedelta(days=1)).date()} (UTC)"]
    for heading, body in sections.items():
        lines.extend(("", f"## {heading}", "", *body))
    return _write_atomic(
        repo_root / "reports" / f"weekly-{start.date()}.md", "\n".join(lines) + "\n"
    )


def _write_atomic(path: Path, markdown: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(markdown)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path
