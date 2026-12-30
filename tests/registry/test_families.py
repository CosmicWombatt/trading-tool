import hashlib
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import pytest

from tt.chartbook.scenarios import ScenarioStore
from tt.registry import Registry
from tt.registry.families import (
    FamilyError,
    FamilyLockError,
    check_family,
    family_path,
    family_sha256,
    load_family,
    lock_family,
)

LOCKED_AT = datetime(2026, 12, 9, 10, tzinfo=UTC)
NEXT_DAY = datetime(2026, 12, 10, tzinfo=UTC)


def test_load_family(family_file: Path) -> None:
    family = load_family(family_file)
    assert family.id == "F0003"
    assert family.claim_type == "event"
    assert [variant.id for variant in family.variants] == ["v1", "v2"]
    assert family.variants[0].params == {"min_range_weeks": 8, "reclaim_closes": 1}
    assert family.registered_at == date(2026, 12, 10)
    assert family.supersedes is None


@pytest.mark.parametrize(
    ("old", "new", "key"),
    [
        (
            "comparator: { kind: matched_random_events, match_on: [trend_state, vol_tercile], "
            "draws: 2000 }\n",
            "",
            "comparator",
        ),
        ("claim_type: event", "claim_type: vibes", "claim_type"),
        ("id: v2", "id: v1", "variants"),
        (
            "variants:                       # every variant to be evaluated, fixed up front\n"
            "  - { id: v1, params: { min_range_weeks: 8,  reclaim_closes: 1 } }\n"
            "  - { id: v2, params: { min_range_weeks: 12, reclaim_closes: 2 } }",
            "variants: []",
            "variants",
        ),
        ("registered_at: 2026-12-10", "registered_at: 2026-12-10\nnotes: extra", "notes"),
        (
            "minimum_worthwhile_effect: 0.10",
            "minimum_worthwhile_effect: true",
            "minimum_worthwhile_effect",
        ),
        ("registered_at: 2026-12-10", "registered_at: 2026-12-10\nsupersedes: F0003", "supersedes"),
        (", min_independent_events: 20", "", "min_independent_events"),
        ("timeframe: 1w", "timeframe: 4h", "timeframe"),
        ("timeframe: 1w", "timeframe: 1w\ntimeframe: 1d", "timeframe"),
        ("instrument: BTC", "instrument: ''", "instrument"),
        ("signal: donalt.range_reclaim@1", "signal: donalt.range_reclaim@latest", "signal"),
        ("kind: target_before_invalidation", "kind: ''", "outcome.kind"),
        ("q_value_max: 0.10", "q_value_max: 0", "q_value_max"),
        ("effect_ci_excludes: 0", "effect_ci_excludes: true", "effect_ci_excludes"),
        ("min_independent_events: 20", "min_independent_events: true", "min_independent_events"),
        ("registered_at: 2026-12-10", "registered_at: 2026-12-10T12:00:00Z", "registered_at"),
        ("effect_ci_excludes: 0", "effect_ci_excludes: .nan", "effect_ci_excludes"),
        ("q_value_max: 0.10", "q_value_max: .nan", "q_value_max"),
        (
            "minimum_worthwhile_effect: 0.10",
            "minimum_worthwhile_effect: .inf",
            "minimum_worthwhile_effect",
        ),
        ("signal: donalt.range_reclaim@1", "signal: donalt.range_reclaim@\u0661", "signal"),
    ],
)
def test_invalid_family(family_file: Path, old: str, new: str, key: str) -> None:
    yaml = family_file.read_text(encoding="utf-8")
    assert old in yaml
    family_file.write_text(yaml.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(FamilyError) as error:
        load_family(family_file)
    assert str(family_file) in str(error.value)
    assert key in str(error.value).removeprefix(str(family_file))


def test_id_must_match_file_name(family_file: Path) -> None:
    renamed = family_file.rename(family_file.with_name("F0004-x.yaml"))
    with pytest.raises(FamilyError, match=r"F0004-x\.yaml.*id"):
        load_family(renamed)


def test_family_path(tmp_path: Path, family_file: Path) -> None:
    assert family_path(tmp_path, "F0003") == family_file
    with pytest.raises(FamilyError, match="F0009"):
        family_path(tmp_path, "F0009")
    family_file.with_name("F0003-other.yaml").write_bytes(family_file.read_bytes())
    with pytest.raises(FamilyError, match="F0003"):
        family_path(tmp_path, "F0003")


def test_family_sha256(family_file: Path) -> None:
    family_file.write_bytes(family_file.read_bytes().replace(b"\n", b"\r\n"))
    assert family_sha256(family_file) == hashlib.sha256(family_file.read_bytes()).hexdigest()


def test_lock_and_check_family(tmp_path: Path, family_file: Path) -> None:
    contents = family_file.read_bytes().replace(b"\n", b"\r\n")
    family_file.write_bytes(contents)
    db_path = tmp_path / "data/tt.duckdb"
    registry = Registry(db_path)
    sha256 = family_sha256(family_file)

    first = lock_family(registry, tmp_path, "F0003", LOCKED_AT)
    assert (first.family_id, first.sha256, first.locked_at) == ("F0003", sha256, LOCKED_AT)
    assert first.already_locked is False
    family, checked_sha256, checked_at = check_family(registry, tmp_path, "F0003")
    assert (family.id, checked_sha256, checked_at) == ("F0003", sha256, LOCKED_AT)

    second = lock_family(registry, tmp_path, "F0003", NEXT_DAY)
    assert (second.family_id, second.sha256, second.locked_at) == ("F0003", sha256, LOCKED_AT)
    assert second.already_locked is True
    with duckdb.connect(str(db_path)) as connection:
        assert connection.execute(
            "SELECT family_id, yaml, sha256, locked_at, confirmed_at, supersedes FROM families"
        ).fetchall() == [("F0003", contents.decode("utf-8"), sha256, LOCKED_AT, None, None)]

    family_file.write_bytes(contents + b"\n# edit\n")
    with pytest.raises(FamilyLockError, match="new family"):
        lock_family(registry, tmp_path, "F0003", NEXT_DAY)
    with pytest.raises(FamilyLockError, match="locked file changed"):
        check_family(registry, tmp_path, "F0003")

    new_family, new_sha256, locked_at = check_family(
        Registry(tmp_path / "unlocked.duckdb"), tmp_path, "F0003"
    )
    assert new_family.id == "F0003"
    assert new_sha256 == family_sha256(family_file) != sha256
    assert locked_at is None


def test_registry_schema_coexists_with_scenario_store(tmp_path: Path) -> None:
    db_path = tmp_path / "tt.duckdb"
    scenarios = ScenarioStore(db_path, date(2022, 1, 1), date(2025, 12, 31))
    assert scenarios.list() == []
    Registry(db_path)
    Registry(db_path)
    assert scenarios.list() == []

    expected = {
        "families": "family_id yaml sha256 locked_at confirmed_at supersedes",
        "runs": (
            "attempt_id run_key family_id family_sha256 variant_id mode start end git_commit "
            "git_dirty snapshot_id config_hash seed initiator status error replay_of started_at "
            "finished_at"
        ),
        "trials": "family_id variant_id params_sha256 first_attempt_id",
        "metrics": "attempt_id series metric value ci_low ci_high",
        "trades": (
            "attempt_id decision_at fill_series fill_bar_end fill_price price_type weight_before "
            "weight_after traded cost_bps synthetic_fill first_return"
        ),
        "verdicts": (
            "family_id variant_id stage verdict q_value effect ci_low ci_high n_independent "
            "attempt_id"
        ),
        "forward_record": "rule recorded_at state snapshot_id",
        "holdout_events": "family_id grant_id opened_at attempt_ids secret_sha256",
    }
    with duckdb.connect(str(db_path)) as connection:
        for table, columns in expected.items():
            rows = connection.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = ? "
                "ORDER BY ordinal_position",
                [table],
            ).fetchall()
            assert [column for (column,) in rows] == columns.split(), table
        assert connection.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'trades' AND is_nullable = 'YES'"
        ).fetchall() == [("first_return",)]
