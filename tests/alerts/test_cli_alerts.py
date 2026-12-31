import json
from datetime import timedelta

import httpx
import pytest
from alerts.test_record import work as work
from alerts.test_rules import FIRST, SECOND, AlertCase, supported
from alerts.test_rules import case as case
from typer.testing import CliRunner

from tt import cli
from tt.alerts import record


def test_no_locked_families(case: AlertCase) -> None:
    result = case.run(FIRST)
    assert result.exit_code == 0
    assert result.output.strip() == "No locked families, so nothing to record."
    assert not case.requests


def test_fixed_test_message_does_not_open_database(case: AlertCase) -> None:
    case.work.registry._db_path.unlink()
    result = CliRunner().invoke(cli.app, ["alerts", "test"])
    assert result.exit_code == 0, result.output
    (request,) = case.requests
    body = json.loads(request.content)
    assert (body["title"], body["message"]) == ("Trading Tool", "Trading Tool test alert")
    assert not case.work.registry._db_path.exists()


def test_missing_topic_on_test_explains_setup(case: AlertCase) -> None:
    case.monkeypatch.delenv("NTFY_TOPIC")
    result = CliRunner().invoke(cli.app, ["alerts", "test"])
    assert result.exit_code == 1
    assert "NTFY_TOPIC" in result.output and ".env" in result.output
    assert not case.requests
    assert not case.work.rows("alerts")


def test_missing_topic_records_and_only_fails_for_due_alert(case: AlertCase) -> None:
    supported(case)
    case.monkeypatch.delenv("NTFY_TOPIC")
    first = case.check([(FIRST, 110.0)])
    assert first.exit_code == 0
    due = case.check([(FIRST, 110.0), (SECOND, 90.0)])
    assert due.exit_code == 1
    assert "recorded 1" in due.output and "not sent" in due.output and "NTFY_TOPIC" in due.output
    assert len(case.work.rows("forward_record")) == 2
    assert not case.work.rows("alerts") and not case.requests
    case.monkeypatch.setenv("NTFY_TOPIC", "zQ9_x")
    assert case.run(SECOND + timedelta(hours=2)).exit_code == 0
    assert len(case.requests) == 1


def test_record_error_and_waiting_details_are_printed(
    case: AlertCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        record,
        "check_rules",
        lambda *_: [
            record.RuleCheck("F0001", "v1", FIRST, "S1", "error", "broken signal"),
            record.RuleCheck("F0002", "v1", FIRST, "S1", "waiting", "data not downloaded"),
        ],
    )
    result = case.run(FIRST)
    assert result.exit_code == 1
    lines = result.output.splitlines()
    assert len(lines) == 2
    assert all("recorded 0" in line for line in lines)
    assert "error" in lines[0] and "broken signal" in lines[0]
    assert "waiting" in lines[1] and "data not downloaded" in lines[1]
    assert not case.requests


def test_delivery_uses_utc_day_after_recording_crosses_midnight(case: AlertCase) -> None:
    supported(case)
    before_midnight = SECOND.replace(hour=23, minute=59)
    after_midnight = SECOND.replace(hour=0, minute=1) + timedelta(days=1)
    case.publish([(FIRST, 110.0), (SECOND, 90.0)], before_midnight)
    times = iter((before_midnight, after_midnight))
    case.monkeypatch.setattr(cli, "now", lambda: next(times, after_midnight))

    result = CliRunner().invoke(cli.app, ["alerts", "check"])

    assert result.exit_code == 0 and "sent" in result.output
    (alert,) = case.work.rows("alerts")
    assert alert[2] == after_midnight.date()
    assert alert[7] == after_midnight


@pytest.mark.parametrize("failure", [500, httpx.ConnectError("server unreachable")])
def test_test_command_failure_keeps_topic_private(
    case: AlertCase, failure: int | httpx.ConnectError
) -> None:
    topic = "zQ9_x"
    case.monkeypatch.setenv("NTFY_TOPIC", topic)
    case.replies.append(failure)
    result = CliRunner().invoke(cli.app, ["alerts", "test"])
    assert result.exit_code == 1
    assert ("HTTP 500" if failure == 500 else "ConnectError") in result.output
    assert topic not in result.output and topic not in repr(result.exception)
    assert len(case.requests) == 1 and not case.work.rows("alerts")
