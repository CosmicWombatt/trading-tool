from datetime import UTC, date, datetime
from pathlib import Path
from shutil import copytree

import pytest
from chartbook.test_overlays import mark_confirmed, record_verdict
from registry.conftest import DEV_START

from tt.registry import Registry
from tt.registry.families import family_path, load_family, lock_family
from tt.registry.reads import RegistryReader, current_verdict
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
        DEV_START,
        date(2021, 12, 31),
        initiator="codex",
        now=lambda: now,
        runner=count_runner,
    )
    assert dev_attempt.status == "ok"

    with registry._connection() as conn:
        conn.execute(
            "INSERT INTO verdicts (family_id, variant_id, stage, verdict, p_value, q_value, "
            "n_tests, attempt_id, decided_at) VALUES ('F0003', 'v1', 'dev', 'supported', "
            "0.01, 0.02, 2, ?, ?)",
            [dev_attempt.attempt_id, now],
        )
        for mode, variant, stage in (("confirm", "v2", "confirm"), ("live", "v3", "forward")):
            attempt_id = f"{mode}-attempt"
            conn.execute(
                """
                INSERT INTO runs SELECT * REPLACE (
                    ? AS attempt_id, ? AS mode, ? AS variant_id
                ) FROM runs WHERE attempt_id = ?
                """,
                [attempt_id, mode, variant, dev_attempt.attempt_id],
            )
            conn.execute(
                "INSERT INTO metrics VALUES (?, 'BTC.spot.test', 'n', 3, NULL, NULL)", [attempt_id]
            )
            conn.execute(
                "INSERT INTO trades VALUES (?, ?, 'BTC.spot.test', ?, 101, 'spot', "
                "0, 1, 1, 0, FALSE, 0)",
                [attempt_id, now, now],
            )
            conn.execute(
                "INSERT INTO verdicts (family_id, variant_id, stage, verdict, p_value, q_value, "
                "n_tests, attempt_id, decided_at) VALUES ('F0003', ?, ?, 'supported', "
                "0.02, 0.06, 3, ?, ?)",
                [variant, stage, attempt_id, now],
            )
            conn.execute(
                "INSERT INTO trials SELECT * REPLACE (? AS variant_id, ? AS first_attempt_id) "
                "FROM trials WHERE first_attempt_id = ?",
                [variant, attempt_id, dev_attempt.attempt_id],
            )

    def assert_dev() -> None:
        assert dev.runs()["attempt_id"].to_list() == [dev_attempt.attempt_id]
        assert dev.runs("F0004").is_empty()
        assert dev.metrics(dev_attempt.attempt_id).height == 2
        for attempt_id in ("confirm-attempt", "live-attempt"):
            assert dev.metrics(attempt_id).is_empty()
            assert dev.trades(attempt_id).is_empty()
        assert dev.verdicts("F0003")["stage"].to_list() == ["dev"]
        assert dev.verdicts().select(
            "p_value", "q_value", "n_tests", "deflated_sharpe", "decided_at"
        ).rows() == [(0.01, 0.02, 2, None, now)]
        assert dev.trials("F0003")["first_attempt_id"].to_list() == [dev_attempt.attempt_id]

    dev = RegistryReader(registry, "dev")
    live = RegistryReader(registry, "live")
    assert_dev()
    live_attempts = {dev_attempt.attempt_id, "live-attempt"}
    assert set(live.runs()["attempt_id"]) == live_attempts
    assert set(live.trials("F0003")["first_attempt_id"]) == live_attempts
    assert live.metrics("live-attempt")["value"].to_list() == [3.0]
    assert live.trades("live-attempt").height == 1
    assert live.metrics("confirm-attempt").is_empty()
    assert live.trades("confirm-attempt").is_empty()
    assert live.verdicts()["stage"].to_list() == ["dev", "forward"]

    with registry._connection() as conn:
        conn.execute("UPDATE families SET confirmed_at = ? WHERE family_id = 'F0003'", [now])

    assert set(live.runs("F0003")["attempt_id"]) == live_attempts | {"confirm-attempt"}
    assert live.metrics("confirm-attempt")["value"].to_list() == [3.0]
    assert live.trades("confirm-attempt").height == 1
    assert live.verdicts()["stage"].to_list() == ["dev", "confirm", "forward"]
    assert live.verdicts().filter(stage="confirm").select(
        "p_value", "q_value", "n_tests", "deflated_sharpe", "decided_at"
    ).rows() == [(0.02, 0.06, 3, None, now)]
    assert set(live.trials()["first_attempt_id"]) == live_attempts | {"confirm-attempt"}
    assert_dev()

    with pytest.raises(ValueError):
        RegistryReader(registry, "confirm")


def test_current_verdict_uses_highest_visible_stage_and_current_trial(
    tmp_path: Path, registry: Registry
) -> None:
    copytree(Path(__file__).parents[2] / "config", tmp_path / "config", dirs_exist_ok=True)
    family = load_family(family_path(tmp_path, "F0003"))
    variant = family.variants[0]
    live = RegistryReader(registry, "live")
    dev = RegistryReader(registry, "dev")
    now = datetime(2026, 12, 9, tzinfo=UTC)
    lock_family(registry, tmp_path, family.id, now)

    record_verdict(registry, family, "old", "dev", "supported", trial="old")
    assert current_verdict(live, family, variant) is None
    record_verdict(registry, family, "dev", "dev", "supported")
    record_verdict(registry, family, "confirm", "confirm", "not_supported", decided_at=now)
    verdict = current_verdict(live, family, variant)
    assert verdict is not None and verdict.attempt_id == "dev"
    mark_confirmed(registry)
    verdict = current_verdict(live, family, variant)
    assert verdict is not None and verdict.attempt_id == "confirm"

    record_verdict(registry, family, "forward", "forward", "supported", decided_at=now)
    verdict = current_verdict(live, family, variant)
    assert verdict is not None and verdict.attempt_id == "forward"
    verdict = current_verdict(dev, family, variant)
    assert verdict is not None and verdict.attempt_id == "dev"
