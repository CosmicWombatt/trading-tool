from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from tt.registry import Registry
from tt.registry.families import lock_family
from tt.registry.reads import RegistryReader
from tt.registry.runs import Runner, execute


def test_registry_read_modes(registry: Registry, run_repo: Path, count_runner: Runner) -> None:
    now = datetime(2026, 12, 9, 10, tzinfo=UTC)
    lock_family(registry, run_repo, "F0003", now)
    dev_attempt = execute(
        registry,
        run_repo,
        run_repo / "data",
        "F0003",
        "v1",
        "dev",
        date(2013, 1, 1),
        date(2021, 12, 31),
        initiator="codex",
        now=lambda: now,
        runner=count_runner,
    )
    assert dev_attempt.status == "ok"

    with registry._connection() as conn:
        conn.execute(
            """
            INSERT INTO runs SELECT * REPLACE (
                'confirm-attempt' AS attempt_id, 'confirm' AS mode, 'v2' AS variant_id
            ) FROM runs WHERE attempt_id = ?
            """,
            [dev_attempt.attempt_id],
        )
        conn.execute(
            "INSERT INTO metrics VALUES ('confirm-attempt', 'BTC.spot.test', 'n', 3, NULL, NULL)"
        )
        conn.execute(
            "INSERT INTO trades VALUES ('confirm-attempt', ?, 'BTC.spot.test', ?, 'spot', 0, 0)",
            [now, now],
        )
        conn.execute(
            "INSERT INTO verdicts (family_id, variant_id, stage, verdict, attempt_id) "
            "VALUES ('F0003', 'v2', 'confirm', 'supported', 'confirm-attempt')"
        )
        conn.execute("INSERT INTO trials VALUES ('F0003', 'v2', 'confirm-attempt')")

    def assert_hidden(reader: RegistryReader) -> None:
        assert reader.runs()["attempt_id"].to_list() == [dev_attempt.attempt_id]
        assert reader.runs("F0004").is_empty()
        assert reader.metrics(dev_attempt.attempt_id).height == 2
        assert reader.metrics("confirm-attempt").is_empty()
        assert reader.trades("confirm-attempt").is_empty()
        assert reader.verdicts("F0003").is_empty()
        assert reader.trials("F0003")["first_attempt_id"].to_list() == [dev_attempt.attempt_id]

    dev = RegistryReader(registry, "dev")
    live = RegistryReader(registry, "live")
    assert_hidden(dev)
    assert_hidden(live)

    with registry._connection() as conn:
        conn.execute("UPDATE families SET confirmed_at = ? WHERE family_id = 'F0003'", [now])

    assert set(live.runs("F0003")["attempt_id"]) == {dev_attempt.attempt_id, "confirm-attempt"}
    assert live.metrics("confirm-attempt")["value"].to_list() == [3.0]
    assert live.trades("confirm-attempt").height == 1
    assert live.verdicts()["stage"].to_list() == ["confirm"]
    assert live.trials().height == 2
    assert_hidden(dev)

    with pytest.raises(ValueError):
        RegistryReader(registry, "confirm")
