"""Select and deliver alerts from immutable forward records."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from tt.config import Config, Secret
from tt.registry import Registry
from tt.registry.families import Family, check_family
from tt.registry.reads import RegistryReader, current_verdict
from tt.registry.runs import Verdict

from . import ntfy, record

MISSING_TOPIC = "Set NTFY_TOPIC in .env to enable phone alerts."
_DELIVERY_GRACE = timedelta(minutes=10)


@dataclass(frozen=True)
class AlertCheck:
    forward: record.RuleCheck
    delivery: str
    failed: bool = False


@dataclass(frozen=True)
class _Change:
    signal_at: datetime
    state: str
    count: int = 1
    previous: bool | float | None = None


@dataclass(frozen=True)
class _Attempt:
    day: date
    signal_at: datetime
    state: str
    status: str
    created_at: datetime


type _ForwardState = tuple[datetime, str, datetime]


def _state_change(
    rows: list[_ForwardState],
    last_sent: _Attempt | None,
    sending: list[_Attempt],
    decided_at: datetime,
) -> _Change | None:
    defined = [
        (stamp, state, recorded_at, value)
        for stamp, state, recorded_at in rows
        if (value := json.loads(state)[0]["value"]) is not None
    ]
    if not defined:
        return None

    stamp, state, _, value = defined[-1]
    if last_sent is None:
        reference = next(
            (value for stamp, _, _, value in reversed(defined) if stamp <= decided_at), None
        )
        if reference is None:
            reference = min(defined, key=lambda row: (row[2], row[0]))[3]
    else:
        if stamp < last_sent.signal_at:
            return None
        reference = json.loads(last_sent.state)[0]["value"]

    # Any attempt after the last confirmed delivery may have reached the phone.
    unconfirmed = [
        json.loads(attempt.state)[0]["value"]
        for attempt in sending
        if last_sent is None or attempt.created_at > last_sent.created_at
    ]
    if value != reference or any(value != candidate for candidate in unconfirmed):
        return _Change(stamp, state, previous=None if unconfirmed else reference)
    return None


def _event_change(
    rows: list[_ForwardState], decided_at: datetime, covered_through: datetime | None
) -> _Change | None:
    count = 0
    newest = None
    for stamp, state, recorded_at in rows:
        if stamp <= decided_at or (covered_through is not None and recorded_at <= covered_through):
            continue
        active = [row for row in json.loads(state) if row["value"] is True]
        if active:
            count += len(active)
            newest = _Change(
                stamp, json.dumps(active, sort_keys=True, separators=(",", ":")), count
            )
    return newest


def _reserve(
    registry: Registry,
    check: record.RuleCheck,
    family: Family,
    verdict: Verdict,
    topic: Secret | None,
    clock: Callable[[], datetime],
) -> tuple[datetime, str, datetime] | AlertCheck:
    rule = [check.family_id, check.variant_id]
    # DuckDB holds its interprocess writer lock for this connection, and Registry
    # serializes connections in-process. Release both before doing network I/O.
    with registry._connection() as conn:
        created_at = clock().astimezone(UTC)
        attempts = [
            _Attempt(*row)
            for row in conn.execute(
                "SELECT day, signal_at, state, status, created_at FROM alerts "
                "WHERE family_id = ? AND variant_id = ? AND status IN ('sent', 'sending') "
                "ORDER BY created_at DESC, day DESC",
                rule,
            ).fetchall()
        ]
        last_sent = next((attempt for attempt in attempts if attempt.status == "sent"), None)
        sending = [attempt for attempt in attempts if attempt.status == "sending"]
        is_state = family.claim_type in ("state_filter", "strategy")
        # A sent event alert covers all rows recorded by the time it was reserved.
        cutoff = check.checked_at if is_state else created_at
        rows = conn.execute(
            "SELECT signal_at, state, recorded_at FROM forward_record "
            "WHERE family_id = ? AND variant_id = ? "
            "AND signal_at <= ? AND recorded_at <= ? ORDER BY signal_at",
            [*rule, cutoff, cutoff],
        ).fetchall()
        if is_state:
            change = _state_change(rows, last_sent, sending, verdict.decided_at)
        else:
            change = _event_change(
                rows, verdict.decided_at, last_sent.created_at if last_sent else None
            )
        if change is None:
            return AlertCheck(check, "no alert due")

        day = created_at.date()
        if any(attempt.day == day for attempt in attempts):
            return AlertCheck(check, "held until the next UTC day")
        if any(attempt.created_at > created_at - _DELIVERY_GRACE for attempt in sending):
            return AlertCheck(check, "held while the previous delivery is unconfirmed")
        if topic is None:
            return AlertCheck(check, f"not sent. {MISSING_TOPIC}", failed=True)
        description = _describe_change(family.claim_type, change)
        conn.execute(
            """
            INSERT INTO alerts VALUES (?, ?, ?, ?, ?, 'sending', ?, NULL)
            ON CONFLICT (family_id, variant_id, day) DO UPDATE SET
                signal_at = excluded.signal_at, state = excluded.state,
                status = 'sending', created_at = excluded.created_at, sent_at = NULL
            """,
            [*rule, day, change.signal_at, change.state, created_at],
        )
    return change.signal_at, description, created_at


def _number(value: int | float) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _on_off(value: bool) -> str:
    return "ON" if value else "OFF"


def _describe_change(claim_type: str, change: _Change) -> str:
    latest = json.loads(change.state)[-1]
    previous = change.previous
    if claim_type == "state_filter":
        description = f"Now {_on_off(latest['value'])}"
        return description if previous is None else f"{description} (was {_on_off(bool(previous))})"
    if claim_type == "strategy":
        description = f"Weight now {_number(latest['value'] * 100)}%"
        return (
            description if previous is None else f"{description} (was {_number(previous * 100)}%)"
        )

    count = f" ({change.count} signals)" if change.count > 1 else ""
    if claim_type == "timing_window":
        return f"New window{count}: bars {latest['window_from']:,} to {latest['window_to']:,}"
    levels = [
        f"{name.replace('_', ' ')}: {_number(value)}"
        for name, value in sorted(latest.items())
        if type(value) in (int, float)
    ]
    return "\n".join([f"New signal{count}", *levels])


def _deliver(
    registry: Registry,
    check: record.RuleCheck,
    family: Family,
    verdict: Verdict,
    topic: Secret | None,
    clock: Callable[[], datetime],
) -> AlertCheck:
    reservation = _reserve(registry, check, family, verdict, topic, clock)
    if isinstance(reservation, AlertCheck):
        return reservation

    signal_at, description, created_at = reservation
    assert topic is not None  # A reservation requires a topic.
    title = f"{check.family_id}/{check.variant_id}"
    support = "the 2022-2025 holdout" if verdict.stage == "confirm" else "forward data"
    message = (
        f"{title}\n{family.question}\n{description}\n"
        f"Signal date: {signal_at.date().isoformat()}\n"
        f"Supported on {support}, run {verdict.attempt_id}"
    )
    error = None
    try:
        ntfy.send(topic, title, message)
    except ntfy.NtfyError as failure:
        if not failure.certain:
            return AlertCheck(check, f"delivery is unconfirmed ({failure})", failed=True)
        error = str(failure)

    try:
        sent_at = clock().astimezone(UTC) if error is None else None
        with registry._connection() as conn:
            conn.execute(
                "UPDATE alerts SET status = ?, sent_at = ? "
                "WHERE family_id = ? AND variant_id = ? AND day = ? AND status = 'sending'",
                [
                    "failed" if error else "sent",
                    sent_at,
                    check.family_id,
                    check.variant_id,
                    created_at.date(),
                ],
            )
    except Exception as failure:
        return AlertCheck(check, f"delivery is unconfirmed ({type(failure).__name__})", failed=True)
    if error:
        return AlertCheck(check, f"failed ({error})", failed=True)
    return AlertCheck(check, "sent")


def _check_alert(
    registry: Registry,
    repo_root: Path,
    reader: RegistryReader,
    check: record.RuleCheck,
    topic: Secret | None,
    clock: Callable[[], datetime],
) -> AlertCheck:
    if check.status == "error":
        return AlertCheck(check, "not sent", failed=True)
    family, _, locked_at = check_family(registry, repo_root, check.family_id)
    if locked_at is None:
        return AlertCheck(check, "not eligible (family is unlocked)")
    variant = next(variant for variant in family.variants if variant.id == check.variant_id)
    verdict = current_verdict(reader, family, variant)
    if verdict is None or verdict.stage == "dev" or verdict.decided_at > check.checked_at:
        return AlertCheck(check, "not eligible (no confirm or forward verdict)")
    if verdict.verdict != "supported":
        return AlertCheck(check, f"not eligible ({verdict.stage} verdict is {verdict.verdict})")
    return _deliver(registry, check, family, verdict, topic, clock)


def check_alerts(
    registry: Registry,
    repo_root: Path,
    data_root: Path,
    config: Config,
    clock: Callable[[], datetime],
    topic: Secret | None,
) -> list[AlertCheck]:
    """Update the forward record before evaluating any alert."""
    checks = record.check_rules(registry, repo_root, data_root, config, clock())
    reader = RegistryReader(registry, "live")
    results = []
    for check in checks:
        try:
            results.append(_check_alert(registry, repo_root, reader, check, topic, clock))
        except Exception as error:
            results.append(AlertCheck(check, f"failed ({type(error).__name__})", failed=True))
    return results
