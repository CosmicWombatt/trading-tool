import json
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event
from typing import Literal
from unittest.mock import Mock

import duckdb
import httpx
import polars as pl
import pytest
from alerts.test_record import (
    BITSTAMP,
    COMMIT,
    FIRST,
    SECOND,
    THIRD,
    Stub,
    Workspace,
    bars,
    bitcoin_daily,
    event,
    register,
    snapshot,
    state,
    utc,
)
from alerts.test_record import (
    work as work,
)
from duckdb import DuckDBPyConnection
from typer.testing import CliRunner, Result

from tt import cli
from tt.alerts import ntfy, record, rules
from tt.config import Secret
from tt.registry import Registry
from tt.registry.families import family_path, load_family, trial_sha256
from tt.signals import SIGNALS, SignalSpec

DECIDED = utc("2027-01-01")
TOPIC = "fake-ntfy-credential-987654321"
BEFORE_VERDICT = utc("2026-12-31 00:05")


@dataclass
class AlertCase:
    work: Workspace
    monkeypatch: pytest.MonkeyPatch
    requests: list[httpx.Request] = field(default_factory=list)
    replies: list[int | BaseException] = field(default_factory=list)
    snapshots: int = 0

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0) if self.replies else 200
        if isinstance(reply, BaseException):
            if isinstance(reply, httpx.TransportError):
                raise type(reply)(f"Quoted body {request.content!r}", request=request)
            raise reply
        return httpx.Response(reply, content=request.content)

    def verdict(
        self,
        stage: Literal["dev", "confirm", "forward"] = "confirm",
        verdict: str = "supported",
        *,
        family_id: str = "F0001",
        variant_id: str = "v1",
    ) -> None:
        family = load_family(family_path(self.work.root, family_id))
        variant = next(v for v in family.variants if v.id == variant_id)
        trial = trial_sha256(family, variant)
        attempt_id = f"run-{stage}-{family_id}-{variant_id}"
        with self.work.registry._connection() as conn:
            conn.execute(
                """
                INSERT INTO runs VALUES (
                    ?, 'key', ?, 'hash', ?, ?, ?, '2017-01-01', '2021-12-31', ?, false,
                    'S1', 'config', 42, 'owner', 'ok', NULL, NULL, ?, ?
                )
                """,
                [
                    attempt_id,
                    family_id,
                    variant_id,
                    trial,
                    "live" if stage == "forward" else stage,
                    COMMIT,
                    DECIDED,
                    DECIDED,
                ],
            )
            if stage == "confirm":
                conn.execute(
                    "UPDATE families SET confirmed_at = ? WHERE family_id = ?",
                    [DECIDED, family_id],
                )
            conn.execute(
                """
                INSERT INTO verdicts (family_id, variant_id, stage, verdict, attempt_id, decided_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [family_id, variant_id, stage, verdict, attempt_id, DECIDED],
            )

    def publish(
        self,
        rows: Sequence[tuple[datetime, float | None]],
        now: datetime,
        *,
        daily: bool = False,
    ) -> None:
        stamps, values = zip(*rows, strict=True)
        frame = bars(list(stamps), values, timeframe="1d" if daily else "1w")
        if not daily:
            frame = pl.concat([frame, bitcoin_daily(min(stamps) - timedelta(days=6), max(stamps))])
        self.snapshots += 1
        snapshot(self.work, f"Test-{self.snapshots}", frame, [(BITSTAMP, now)])

    def run(self, now: datetime) -> Result:
        self.monkeypatch.setattr(cli, "now", lambda: now)
        return CliRunner().invoke(cli.app, args=["alerts", "check"])

    def check(
        self, rows: Sequence[tuple[datetime, float | None]], at: datetime | None = None
    ) -> Result:
        now = at or rows[-1][0] + timedelta(minutes=25)
        self.publish(rows, now)
        return self.run(now)

    def messages(self) -> list[str]:
        return [json.loads(request.content)["message"] for request in self.requests]


@pytest.fixture
def case(work: Workspace, monkeypatch: pytest.MonkeyPatch) -> AlertCase:
    result = AlertCase(work, monkeypatch)
    monkeypatch.chdir(work.root)
    monkeypatch.setenv("NTFY_TOPIC", TOPIC)
    register(monkeypatch, state)
    send = ntfy.send

    def mocked_send(topic: Secret, title: str, message: str) -> None:
        send(topic, title, message, transport=httpx.MockTransport(result.respond))

    monkeypatch.setattr(ntfy, "send", mocked_send)
    return result


def supported(case: AlertCase) -> None:
    case.work.lock("F0001", at=DECIDED - timedelta(days=2))
    case.verdict()


def test_weekly_state_change_and_message(case: AlertCase) -> None:
    supported(case)
    rows = [(FIRST, 110.0), (SECOND, 110.0), (THIRD, 90.0)]
    for n, expected in enumerate((0, 0, 1), start=1):
        result = case.check(rows[:n])
        assert result.exit_code == 0, result.output
        assert "recorded 1" in result.output
        assert len(case.requests) == expected
        if expected:
            assert "sent" in result.output

    (message,) = case.messages()
    question = load_family(family_path(case.work.root, "F0001")).question
    for part in (
        "F0001",
        "v1",
        question,
        "Now OFF",
        "2027-01-18",
        "Supported on the 2022-2025 holdout",
        "run-confirm-F0001-v1",
    ):
        assert part in message
    assert "scenario" not in message.lower()
    assert case.run(THIRD + timedelta(hours=2)).exit_code == 0
    assert case.run(THIRD + timedelta(days=1)).exit_code == 0
    assert len(case.requests) == 1


@pytest.mark.parametrize("before", [False, True])
def test_verdict_reference(case: AlertCase, before: bool) -> None:
    supported(case)
    rows = [(BEFORE_VERDICT, 110.0), (FIRST, 90.0)] if before else [(FIRST, 90.0)]
    assert case.check(rows).exit_code == 0
    assert len(case.requests) == int(before)


@pytest.mark.parametrize("last, sends", [(110.0, 0), (None, 1)])
def test_latest_defined_state(case: AlertCase, last: float | None, sends: int) -> None:
    supported(case)
    assert case.check([(FIRST, 110.0)]).exit_code == 0
    assert case.check([(FIRST, 110.0), (SECOND, 90.0), (THIRD, last)]).exit_code == 0
    assert len(case.requests) == sends
    if sends:
        assert "2027-01-11" in case.messages()[0]


@pytest.mark.parametrize("flips_back", [False, True])
def test_daily_limit_and_held_change(case: AlertCase, flips_back: bool) -> None:
    path = family_path(case.work.root, "F0001")
    path.write_text(path.read_text().replace("timeframe: 1w", "timeframe: 1d"))
    supported(case)
    later = FIRST + timedelta(hours=9)
    tomorrow = FIRST + timedelta(days=1)
    rows: list[tuple[datetime, float | None]] = [
        (FIRST - timedelta(days=days), None) for days in range(7, 1, -1)
    ]
    rows.extend([(FIRST - timedelta(days=1), 110.0), (FIRST, 90.0)])
    case.publish(rows, FIRST, daily=True)
    assert case.run(FIRST).exit_code == 0
    assert len(case.requests) == 1
    # The signal can have multiple decision times on a UTC day.
    with case.work.registry._connection() as conn:
        conn.execute(
            "INSERT INTO forward_record VALUES ('F0001', 'v1', ?, ?, ?, 'S1', ?)",
            [later, '[{"value":true}]', later, COMMIT],
        )
    result = case.run(later)
    assert result.exit_code == 0 and "held until the next UTC day" in result.output
    assert len(case.requests) == 1

    if flips_back:
        case.publish([*rows, (tomorrow, 90.0)], tomorrow, daily=True)
    assert case.run(tomorrow).exit_code == 0
    assert len(case.requests) == (1 if flips_back else 2)


def test_event_deduplicates_and_counts_new_true_rows(case: AlertCase) -> None:
    register(case.monkeypatch, event, kind="event")
    case.work.lock("F0003", at=DECIDED - timedelta(days=2))
    case.verdict(family_id="F0003")
    fourth = THIRD + timedelta(weeks=1)
    rows = [(BEFORE_VERDICT, 110.0), (FIRST, 90.0), (SECOND, 110.0), (THIRD, 90.0), (fourth, 110.0)]
    assert case.check(rows).exit_code == 0
    (message,) = case.messages()
    assert "2 signals" in message and "2027-01-25" in message
    assert case.run(fourth + timedelta(days=1)).exit_code == 0
    assert len(case.requests) == 1


def test_events_at_or_before_verdict_do_not_send(case: AlertCase) -> None:
    register(case.monkeypatch, event, kind="event")
    case.work.lock("F0003", at=DECIDED - timedelta(days=2))
    case.verdict(family_id="F0003")
    result = case.check([(BEFORE_VERDICT - timedelta(days=1), 110.0), (BEFORE_VERDICT, 110.0)])
    assert result.exit_code == 0 and "recorded 2" in result.output

    # A signal can also become available exactly at decided_at.
    with case.work.registry._connection() as conn:
        conn.execute(
            "INSERT INTO forward_record VALUES ('F0003', 'v1', ?, ?, ?, 'S1', ?)",
            [DECIDED, '[{"value":true}]', DECIDED, COMMIT],
        )
    assert case.run(DECIDED + timedelta(hours=1)).exit_code == 0
    assert not case.requests


def test_each_new_window_can_alert(case: AlertCase) -> None:
    def window(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return state(data).with_columns(window_from=pl.lit(3), window_to=pl.lit(6))

    register(case.monkeypatch, window, kind="window")
    case.work.lock("F0002", at=DECIDED - timedelta(days=2))
    case.verdict(family_id="F0002")
    for step, stamp in enumerate((FIRST, FIRST + timedelta(days=1)), start=1):
        rows = [
            (FIRST - timedelta(days=6 - offset), 90.0 if offset < 6 else 110.0)
            for offset in range((stamp - FIRST).days + 7)
        ]
        case.publish(rows, stamp, daily=True)
        assert case.run(stamp).exit_code == 0
        assert len(case.requests) == step
        assert (
            "New window: bars 3 to 6" in case.messages()[-1]
            and "signals" not in case.messages()[-1]
        )
        assert case.run(stamp + timedelta(minutes=10)).exit_code == 0
        assert len(case.requests) == step


@pytest.mark.parametrize(
    "verdicts,reason",
    [
        ([], "no confirm or forward verdict"),
        ([("dev", "supported")], "no confirm or forward verdict"),
        ([("dev", "supported"), ("confirm", "not_supported")], "confirm verdict is not_supported"),
        ([("confirm", "insufficient_evidence")], "confirm verdict is insufficient_evidence"),
        (
            [("confirm", "supported"), ("forward", "not_supported")],
            "forward verdict is not_supported",
        ),
        ([("confirm", "supported")], None),
        ([("forward", "supported")], None),
    ],
)
def test_current_verdict_controls_alerts(
    case: AlertCase,
    verdicts: list[tuple[Literal["dev", "confirm", "forward"], str]],
    reason: str | None,
) -> None:
    case.work.lock("F0001", at=DECIDED - timedelta(days=2))
    for stage, verdict in verdicts:
        case.verdict(stage, verdict)
    result = case.check([(FIRST, 110.0), (SECOND, 90.0)])
    assert result.exit_code == 0, result.output
    assert len(case.requests) == int(reason is None)
    if reason:
        assert "not eligible" in result.output and reason in result.output


@pytest.mark.parametrize("kind", ["unlocked", "changed", "dirty"])
def test_lock_and_clean_tree_are_required(case: AlertCase, kind: str) -> None:
    if kind != "unlocked":
        supported(case)
    if kind == "changed":
        path = family_path(case.work.root, "F0001")
        path.write_text(path.read_text() + "\n# edited after lock\n")
    if kind == "dirty":
        case.monkeypatch.setattr(record, "git_state", lambda _: (COMMIT, True))
    result = case.check([(FIRST, 110.0), (SECOND, 90.0)])
    assert result.exit_code == (0 if kind == "unlocked" else 1), result.output
    assert not case.requests
    assert not case.work.rows("forward_record")
    assert not case.work.rows("alerts")
    if kind == "dirty":
        assert "dirty" in result.output


@pytest.mark.parametrize("topic", [TOPIC, "zQ9_x"])
@pytest.mark.parametrize("failure", [500, httpx.ConnectTimeout("discard")])
def test_retry_and_no_secret_leak(
    case: AlertCase, failure: int | BaseException, topic: str, caplog: pytest.LogCaptureFixture
) -> None:
    supported(case)
    case.monkeypatch.delenv("NTFY_TOPIC")
    (case.work.root / ".env").write_text(f"NTFY_TOPIC={topic}\n")
    case.replies.append(failure)
    failed = case.check([(FIRST, 110.0), (SECOND, 90.0)])
    assert failed.exit_code == 1 and "failed" in failed.output
    assert ("HTTP 500" if isinstance(failure, int) else "ConnectTimeout") in failed.output
    assert [row[5] for row in case.work.rows("alerts")] == ["failed"]

    retried = case.run(SECOND + timedelta(hours=1))
    assert retried.exit_code == 0 and "sent" in retried.output
    assert [row[5] for row in case.work.rows("alerts")] == ["sent"]
    assert len(case.requests) == 2
    for request in case.requests:
        body = json.loads(request.content)
        assert body.pop("topic") == topic
        assert topic not in str(body)
        assert topic not in str(request.url)
        assert topic not in str(request.headers)
    with case.work.registry._connection() as conn:
        names = [name for (name,) in conn.execute("SHOW TABLES").fetchall()]
    dump = {name: case.work.rows(name) for name in names}
    for text in (failed.output, retried.output, repr(dump), caplog.text):
        assert topic not in text


def test_interrupted_send_is_held_then_retried_next_day(case: AlertCase) -> None:
    class Crash(BaseException):
        pass

    supported(case)
    case.replies.append(Crash())
    with pytest.raises(Crash):
        case.check([(FIRST, 110.0), (SECOND, 90.0)])
    assert [row[5] for row in case.work.rows("alerts")] == ["sending"]
    result = case.run(SECOND + timedelta(hours=1))
    assert result.exit_code == 0 and "held" in result.output
    assert len(case.requests) == 1
    assert case.run(SECOND + timedelta(days=1)).exit_code == 0
    assert len(case.requests) == 2
    assert [row[5] for row in case.work.rows("alerts")] == ["sending", "sent"]


@pytest.mark.parametrize("first_reply", [200, 500])
def test_two_due_rules_are_independent(case: AlertCase, first_reply: int) -> None:
    supported(case)
    register(case.monkeypatch, event, kind="event")
    case.work.lock("F0003", at=DECIDED - timedelta(days=2))
    case.verdict(family_id="F0003")
    case.replies.append(first_reply)
    result = case.check([(FIRST, 90.0), (SECOND, 110.0)])
    assert result.exit_code == int(first_reply == 500), result.output
    assert len(case.requests) == 2
    assert "F0001" in case.messages()[0] and "F0003" in case.messages()[1]


def test_concurrent_check_respects_reservation(case: AlertCase) -> None:
    supported(case)
    now = SECOND + timedelta(hours=1)
    case.publish([(FIRST, 110.0), (SECOND, 90.0)], now)
    sending, release = Event(), Event()

    def send(_: Secret, title: str, message: str) -> None:
        sending.set()
        assert release.wait(25)
        sent.append((title, message))

    sent: list[tuple[str, str]] = []
    case.monkeypatch.setattr(ntfy, "send", send)

    def check() -> None:
        rules.check_alerts(
            case.work.registry,
            case.work.root,
            case.work.data,
            case.work.config,
            lambda: now,
            Secret(TOPIC),
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(check)
        try:
            assert sending.wait(10)
            second = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])

import pytest

from alerts.test_record import COMMIT, register, state, utc
from tt.alerts import ntfy, record, rules
from tt.config import Secret, load_config
from tt.registry import Registry

root = Path.cwd()
data = root / "data"
with pytest.MonkeyPatch.context() as patch:
    patch.setattr(record, "git_state", lambda _: (COMMIT, False))
    register(patch, state)
    patch.setattr(ntfy, "send", lambda *_: pytest.fail("duplicate send"))
    (result,) = rules.check_alerts(
        Registry(data / "tt.duckdb"), root, data, load_config(root), lambda: utc(sys.argv[2]),
        Secret("fake-ntfy-credential-987654321"),
    )
    assert result.delivery == "held until the next UTC day", result
""",
                    str(Path(__file__).resolve().parents[1]),
                    now.isoformat(),
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            assert second.returncode == 0, second.stderr
        finally:
            release.set()
        first.result(timeout=10)
    assert len(sent) == 1
    assert [row[5] for row in case.work.rows("alerts")] == ["sent"]


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ReadTimeout("lost reply"),
        httpx.ReadError("lost reply"),
        httpx.RemoteProtocolError("lost reply"),
        504,
    ],
)
def test_uncertain_delivery_is_only_retried_the_next_day(
    case: AlertCase, reply: int | httpx.TransportError
) -> None:
    supported(case)
    case.replies.append(reply)
    first = case.check([(FIRST, 110.0), (SECOND, 90.0)])
    assert first.exit_code == 1 and "delivery is unconfirmed" in first.output
    assert [row[5] for row in case.work.rows("alerts")] == ["sending"]
    for hours in (1, 2):
        held = case.run(SECOND + timedelta(hours=hours))
        assert held.exit_code == 0 and "held" in held.output
    assert len(case.requests) == 1
    assert json.loads(case.requests[0].content)["topic"] == TOPIC

    next_day = case.run(SECOND + timedelta(days=1))
    assert next_day.exit_code == 0 and "alert sent" in next_day.output
    assert len(case.requests) == 2
    assert [row[5] for row in case.work.rows("alerts")] == ["sending", "sent"]


@pytest.mark.parametrize("final_update_failed", [False, True])
def test_flip_back_corrects_a_possibly_delivered_state(
    case: AlertCase, final_update_failed: bool
) -> None:
    supported(case)
    original_connection = Registry._connection

    @contextmanager
    def fail_final_update(registry: Registry) -> Iterator[DuckDBPyConnection]:
        with original_connection(registry) as conn:
            proxy = Mock(wraps=conn)

            def execute(sql: str, parameters: object = None) -> DuckDBPyConnection:
                if sql.startswith("UPDATE alerts SET status"):
                    raise duckdb.IOException("simulated final update failure")
                return conn.execute(sql, parameters)

            proxy.execute.side_effect = execute
            yield proxy

    rows = [(FIRST, 110.0), (SECOND, 90.0)]
    with case.monkeypatch.context() as patch:
        if final_update_failed:
            patch.setattr(Registry, "_connection", fail_final_update)
        else:
            case.replies.append(httpx.ReadTimeout("lost reply"))
        first = case.check(rows)
    assert first.exit_code == 1 and "delivery is unconfirmed" in first.output
    assert [row[5] for row in case.work.rows("alerts")] == ["sending"]
    assert case.messages()[0].splitlines()[2] == "Now OFF (was ON)"

    tomorrow = SECOND + timedelta(days=1)
    add_forward(case, "F0001", tomorrow, tomorrow, '[{"value":true}]')
    correction = case.run(tomorrow + timedelta(minutes=1))
    assert correction.exit_code == 0, correction.output
    assert len(case.requests) == 2
    assert case.messages()[-1].splitlines()[2] == "Now ON"
    assert case.run(tomorrow + timedelta(days=1)).exit_code == 0
    assert len(case.requests) == 2
    assert [row[5] for row in case.work.rows("alerts")] == ["sending", "sent"]


def add_forward(
    case: AlertCase, family_id: str, signal_at: datetime, recorded_at: datetime, state: str
) -> None:
    with case.work.registry._connection() as conn:
        conn.execute(
            "INSERT INTO forward_record VALUES (?, 'v1', ?, ?, ?, 'S1', ?)",
            [family_id, signal_at, state, recorded_at, COMMIT],
        )


def test_late_older_event_alerts_once(case: AlertCase) -> None:
    register(case.monkeypatch, event, kind="event")
    case.work.lock("F0003", at=DECIDED - timedelta(days=2))
    case.verdict(family_id="F0003")
    assert case.check([(SECOND, 110.0)]).exit_code == 0
    assert len(case.requests) == 1

    tomorrow = SECOND + timedelta(days=1)
    late = case.check([(FIRST, 120.0), (SECOND, 110.0)], tomorrow)
    assert late.exit_code == 0 and "alert sent" in late.output
    assert "2027-01-04" in case.messages()[-1]
    assert len(case.requests) == 2
    assert case.run(tomorrow + timedelta(days=1)).exit_code == 0
    assert len(case.requests) == 2


def test_failed_and_held_events_count_once_after_success(case: AlertCase) -> None:
    register(case.monkeypatch, event, kind="event")
    case.work.lock("F0003", at=DECIDED - timedelta(days=2))
    case.verdict(family_id="F0003")
    assert case.check([(SECOND, 110.0)]).exit_code == 0
    at = SECOND + timedelta(hours=1)
    add_forward(case, "F0003", FIRST, at, '[{"value":true,"range_high":200}]')
    add_forward(case, "F0003", FIRST + timedelta(days=1), at, '[{"value":true,"range_high":300}]')
    held = case.run(at)
    assert held.exit_code == 0 and "held" in held.output
    case.replies.append(500)
    tomorrow = at + timedelta(days=1)
    assert case.run(tomorrow).exit_code == 1
    assert case.run(tomorrow + timedelta(minutes=1)).exit_code == 0
    assert len(case.requests) == 3
    assert all("2 signals" in message for message in case.messages()[1:])
    assert case.run(tomorrow + timedelta(days=1)).exit_code == 0
    assert len(case.requests) == 3


def test_first_recorded_state_sets_the_reference(case: AlertCase) -> None:
    supported(case)
    assert case.check([(SECOND, 110.0)]).exit_code == 0
    late = case.check([(FIRST, 90.0), (SECOND, 110.0)], SECOND + timedelta(days=1))
    assert late.exit_code == 0 and "recorded 1" in late.output
    assert not case.requests


def test_recent_sending_row_blocks_across_midnight(case: AlertCase) -> None:
    class Crash(BaseException):
        pass

    supported(case)
    before = SECOND.replace(hour=23, minute=59, second=58)
    case.replies.append(Crash())
    with pytest.raises(Crash):
        case.check([(FIRST, 110.0), (SECOND, 90.0)], before)
    assert [row[5] for row in case.work.rows("alerts")] == ["sending"]
    for elapsed in (timedelta(seconds=3), timedelta(minutes=9, seconds=59)):
        result = case.run(before + elapsed)
        assert result.exit_code == 0 and "held" in result.output
        assert len(case.requests) == 1
    assert case.run(before + timedelta(minutes=10)).exit_code == 0
    assert len(case.requests) == 2


def test_changed_family_cannot_send_an_existing_waiting_change(case: AlertCase) -> None:
    supported(case)
    case.monkeypatch.delenv("NTFY_TOPIC")
    waiting = case.check([(FIRST, 110.0), (SECOND, 90.0)])
    assert waiting.exit_code == 1 and "not sent" in waiting.output
    before = case.work.rows("forward_record")
    assert len(before) == 2
    path = family_path(case.work.root, "F0001")
    path.write_text(path.read_text() + "\n# changed after lock\n")
    case.monkeypatch.setenv("NTFY_TOPIC", TOPIC)
    result = case.run(SECOND + timedelta(days=1))
    assert result.exit_code == 1 and "error" in result.output
    assert case.work.rows("forward_record") == before
    assert not case.requests and not case.work.rows("alerts")


@pytest.mark.parametrize(
    "kind,family_id,stage,expected_change,expected_date",
    [
        ("state", "F0001", "confirm", "Now ON (was OFF)", "2027-01-11"),
        ("strategy", "F0001", "forward", "Weight now 50% (was 0%)", "2027-01-11"),
        (
            "event",
            "F0003",
            "confirm",
            "New signal\nrange high: 12,345.68\nstop: 9,000",
            "2027-01-11",
        ),
        (
            "three events",
            "F0003",
            "confirm",
            "New signal (3 signals)\nrange high: 12,345.68\nstop: 9,000",
            "2027-01-18",
        ),
        ("window", "F0002", "forward", "New window: bars 3 to 6", "2027-01-11"),
    ],
)
def test_plain_notification_text(
    case: AlertCase,
    kind: str,
    family_id: str,
    stage: Literal["confirm", "forward"],
    expected_change: str,
    expected_date: str,
) -> None:
    path = family_path(case.work.root, family_id)
    if kind == "strategy":
        text = path.read_text().replace("claim_type: state_filter", "claim_type: strategy")
        text = text.replace(
            "kind: forward_return, series: BTC.spot.bitstamp, direction: higher, max_bars: 4",
            "kind: sharpe_difference, series: BTC.spot.bitstamp",
        ).replace("kind: complement_state", "kind: buy_and_hold")
        path.write_text(text)

        def strategy(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
            return data[BITSTAMP].select("available_at", value=pl.lit(0.0))

        def factory(params: Mapping[object, object], _: str, timeframe: str) -> Stub:
            spec = SignalSpec(
                "check.realised_price_filter",
                "1",
                [BITSTAMP],
                timeframe,
                dict(params),
                "score",
                "Test",
            )
            return Stub(spec, strategy)

        case.monkeypatch.setitem(SIGNALS, "check.realised_price_filter@1", factory)
    elif kind == "window":

        def window(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
            return state(data).with_columns(window_from=pl.lit(3), window_to=pl.lit(6))

        register(case.monkeypatch, window, kind="window")
    elif kind != "state":
        register(case.monkeypatch, event, kind="event")

    case.work.lock(family_id, at=DECIDED - timedelta(days=2))
    case.verdict(stage, family_id=family_id)
    at = THIRD + timedelta(hours=1)
    snapshot_signal = SECOND if kind in ("state", "strategy") else THIRD
    case.publish([(snapshot_signal, 90.0)], at)
    if kind == "state":
        payloads = [(FIRST, '[{"value":false}]'), (SECOND, '[{"value":true}]')]
    elif kind == "strategy":
        payloads = [(FIRST, '[{"value":0.0}]'), (SECOND, '[{"value":0.5}]')]
    elif kind == "window":
        payloads = [(SECOND, '[{"value":true,"window_from":3,"window_to":6}]')]
    else:
        payload = '[{"value":true,"range_high":12345.678,"stop":9000.0}]'
        payloads = [(SECOND, payload)]
        if kind == "three events":
            payloads.extend([(FIRST, payload), (THIRD, payload)])
    for signal_at, value in payloads:
        add_forward(case, family_id, signal_at, at, value)

    result = case.run(at)
    assert result.exit_code == 0, result.output
    (message,) = case.messages()
    support = "the 2022-2025 holdout" if stage == "confirm" else "forward data"
    assert message == (
        f"{family_id}/v1\n{load_family(path).question}\n{expected_change}\n"
        f"Signal date: {expected_date}\nSupported on {support}, run run-{stage}-{family_id}-v1"
    )
    assert all(raw not in message for raw in ("[", "]", "{", "}", "true", "false"))
