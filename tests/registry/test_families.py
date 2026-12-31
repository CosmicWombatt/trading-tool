import hashlib
import re
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import pytest
import yaml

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
    trial_sha256,
)

LOCKED_AT = datetime(2026, 12, 9, 10, tzinfo=UTC)
NEXT_DAY = datetime(2026, 12, 10, tzinfo=UTC)
MISSING = object()
CLAIM_SETTINGS = {
    "event-target": (
        "event",
        "{kind: target_before_invalidation, direction: up, max_bars: 26, "
        "target: range_high, invalidation: reclaim_bar_low}",
        "matched_random_events",
    ),
    "event-return": (
        "event",
        "{kind: forward_return, direction: down, max_bars: 1}",
        "matched_random_events",
    ),
    "timing": (
        "timing_window",
        "{kind: turn_in_window, direction: low, detector: turn.swing@1, "
        "span: {from_bars: 1, to_bars: 8}, confirm_within_bars: 1}",
        "same_window_other_dates",
    ),
    "state-return": (
        "state_filter",
        "{kind: forward_return, direction: higher, max_bars: 3}",
        "complement_state",
    ),
    "state-drawdown": (
        "state_filter",
        "{kind: max_drawdown, direction: lower, max_bars: 3}",
        "complement_state",
    ),
    "strategy-sharpe": ("strategy", "{kind: sharpe_difference}", "buy_and_hold"),
    "strategy-drawdown": ("strategy", "{kind: drawdown_difference}", "buy_and_hold"),
    "scenario": ("scenario_record", "{kind: target_before_invalidation}", "matched_random_starts"),
}


def write_settings(
    path: Path,
    case: str,
    *,
    instrument: str = "BTC",
    series: str = "BTC.spot.bitstamp",
    key: str | None = None,
    value: object = MISSING,
) -> dict:
    claim_type, outcome, comparator_kind = CLAIM_SETTINGS[case]
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["claim_type"] = claim_type
    data["instrument"] = instrument
    data["outcome"] = {"series": series, **yaml.safe_load(outcome)}
    data["comparator"] = {"kind": comparator_kind, "draws": 1000}
    if comparator_kind == "matched_random_events":
        data["comparator"]["match_on"] = ["trend_state", "vol_tercile"]
    if comparator_kind == "matched_random_starts":
        data["comparator"]["match_on"] = ["vol_tercile", "trend_state"]
    if key is not None:
        *parents, name = key.split(".")
        settings = data
        for parent in parents:
            settings = settings[parent]
        if value is MISSING:
            del settings[name]
        else:
            settings[name] = value
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return data


def test_load_family(family_file: Path) -> None:
    family = load_family(family_file)
    assert family.id == "F0003"
    assert family.claim_type == "event"
    assert [variant.id for variant in family.variants] == ["v1", "v2"]
    assert family.variants[0].params == {"min_range_weeks": 8, "reclaim_closes": 1}
    assert family.registered_at == date(2026, 12, 10)
    assert family.supersedes is None
    assert family.start is None


@pytest.mark.parametrize("start", ["2022-01-01", "2022-01-02", "tomorrow", "null"])
def test_reject_invalid_family_start(family_file: Path, start: str) -> None:
    family_file.write_text(family_file.read_text() + f"\nstart: {start}\n")
    with pytest.raises(FamilyError, match="start"):
        load_family(family_file)


def test_trial_identity(family_file: Path) -> None:
    original = family_file.read_text()
    family = load_family(family_file)
    variant = family.variants[0]
    digest = trial_sha256(family, variant)
    assert (
        trial_sha256(family, replace(variant, params={**variant.params, "min_range_weeks": 9}))
        != digest
    )
    for modified in (
        replace(family, claim_type="state_filter"),
        replace(family, instrument="XAU"),
        replace(family, signal="donalt.range_reclaim@2"),
        replace(family, outcome={**family.outcome, "max_bars": 27}),
        replace(family, comparator={**family.comparator, "draws": 2001}),
        replace(family, timeframe="1d"),
    ):
        assert trial_sha256(modified, variant) != digest
    for modified in (
        replace(family, question="Edited question"),
        replace(family, minimum_worthwhile_effect=0.15),
        replace(family, evidence_required={**family.evidence_required, "q_value_max": 0.05}),
    ):
        assert trial_sha256(modified, variant) == digest

    family_file.write_text(yaml.safe_dump(yaml.safe_load(original), sort_keys=True))
    reordered = load_family(family_file)
    assert trial_sha256(reordered, reordered.variants[0]) == digest

    family_file.write_text(original + "\nstart: 2021-12-31\n")
    dated = load_family(family_file)
    assert dated.start == date(2021, 12, 31)
    assert trial_sha256(dated, dated.variants[0]) != digest


def test_trial_date_has_a_distinct_identity_from_text(family_file: Path) -> None:
    original = family_file.read_text()
    family_file.write_text(
        original.replace("reclaim_closes: 1", "reclaim_closes: 1, since: 2020-01-01")
    )
    dated = load_family(family_file)
    family_file.write_text(
        original.replace("reclaim_closes: 1", 'reclaim_closes: 1, since: "2020-01-01"')
    )
    text = load_family(family_file)
    assert dated.variants[0].params["since"] == date(2020, 1, 1)
    assert text.variants[0].params["since"] == "2020-01-01"
    assert trial_sha256(dated, dated.variants[0]) != trial_sha256(text, text.variants[0])
    literal = replace(
        dated.variants[0], params={**dated.variants[0].params, "since": {"date": "2020-01-01"}}
    )
    assert trial_sha256(dated, dated.variants[0]) != trial_sha256(dated, literal)


@pytest.mark.parametrize(
    "old, new",
    [
        ("min_range_weeks: 8", "1: 8"),
        ("min_range_weeks: 8", "nested: [{1: 8}]"),
        ("outcome: {", "outcome: {1: anything, "),
        ("comparator: {", "comparator: {1: anything, "),
    ],
)
def test_family_refuses_nonstring_trial_keys(family_file: Path, old: str, new: str) -> None:
    family_file.write_text(family_file.read_text().replace(old, new, 1))
    with pytest.raises(FamilyError, match="strings|expected str"):
        load_family(family_file)


def test_trial_hash_refuses_numeric_keys(family_file: Path) -> None:
    family = load_family(family_file)
    variant = family.variants[0]
    assert trial_sha256(family, replace(variant, params={"1": 8}))
    with pytest.raises(ValueError, match="keys must be strings"):
        trial_sha256(family, replace(variant, params={1: 8}))


@pytest.mark.parametrize("case", CLAIM_SETTINGS)
def test_load_claim_settings(family_file: Path, case: str) -> None:
    data = write_settings(family_file, case)
    family = load_family(family_file)
    assert family.claim_type == data["claim_type"]
    assert family.outcome == data["outcome"]
    assert family.comparator == data["comparator"]


@pytest.mark.parametrize(
    ("case", "key", "value"),
    [
        ("event-target", "outcome.kind", MISSING),
        ("event-target", "outcome.kind", "max_drawdown"),
        ("event-target", "outcome.series", MISSING),
        ("event-target", "outcome.series", "XAU.spot.dukascopy"),
        ("event-target", "outcome.series", "BTC.futures.cme"),
        ("event-target", "outcome.series", "BTC.monthly_context.pink_sheet"),
        ("event-target", "outcome.series", "BTC.macro.test"),
        ("event-target", "outcome.series", "BTC.bitstamp"),
        ("event-target", "outcome.series", "BTC.spot."),
        ("event-target", "outcome.series", "BTC.spot.bitstamp.daily"),
        ("event-target", "outcome.direction", "higher"),
        ("event-target", "outcome.direction", MISSING),
        ("event-target", "outcome.max_bars", True),
        ("event-target", "outcome.max_bars", 0),
        ("event-return", "outcome.max_bars", MISSING),
        ("event-target", "outcome.extra", 1),
        ("event-target", "outcome.target", MISSING),
        ("event-target", "outcome.target", "RangeHigh"),
        ("event-target", "outcome.target", "available_at"),
        ("event-target", "outcome.invalidation", "value"),
        ("event-target", "outcome.invalidation", "range-high"),
        ("event-target", "outcome.invalidation", "range_high"),
        ("event-target", "outcome.invalidation", MISSING),
        ("event-return", "outcome.target", "range_high"),
        ("scenario", "outcome.invalidation", "range_low"),
        ("scenario", "outcome.direction", "up"),
        ("strategy-sharpe", "outcome.direction", "higher"),
        ("state-return", "outcome.direction", "up"),
        ("timing", "outcome.direction", "down"),
        ("timing", "outcome.detector", MISSING),
        ("timing", "outcome.detector", "turn.swing@latest"),
        ("timing", "outcome.span", MISSING),
        ("timing", "outcome.span", [1, 8]),
        ("timing", "outcome.span.from_bars", MISSING),
        ("timing", "outcome.span.to_bars", MISSING),
        ("timing", "outcome.span.extra", 1),
        ("timing", "outcome.span.from_bars", 0),
        ("timing", "outcome.span.to_bars", True),
        ("timing", "outcome.span.to_bars", 1),
        ("timing", "outcome.span.to_bars", 0),
        ("timing", "outcome.confirm_within_bars", MISSING),
        ("timing", "outcome.confirm_within_bars", True),
        ("timing", "outcome.confirm_within_bars", 0),
        ("event-target", "comparator.kind", MISSING),
        ("event-target", "comparator.kind", "matched_random_starts"),
        ("event-target", "comparator.extra", 1),
        ("event-target", "comparator.draws", MISSING),
        ("event-target", "comparator.draws", 999),
        ("event-target", "comparator.draws", 1000.0),
        ("event-target", "comparator.draws", True),
        ("event-target", "comparator.match_on", MISSING),
        ("event-target", "comparator.match_on", ["trend_state"]),
        ("event-target", "comparator.match_on", ["trend_state", "trend_state"]),
        ("scenario", "comparator.match_on", ["trend_state", "volatility"]),
        ("timing", "comparator.match_on", ["trend_state", "vol_tercile"]),
    ],
)
def test_refuse_claim_settings(family_file: Path, case: str, key: str, value: object) -> None:
    write_settings(family_file, case, key=key, value=value)
    with pytest.raises(FamilyError, match=re.escape(f"{family_file}: {key}:")):
        load_family(family_file)


def test_refuse_reversed_span(family_file: Path) -> None:
    write_settings(family_file, "timing", key="outcome.span.from_bars", value=9)
    with pytest.raises(FamilyError, match=re.escape(f"{family_file}: outcome.span.to_bars:")):
        load_family(family_file)


def test_refuse_asx200_strategy(family_file: Path) -> None:
    write_settings(
        family_file, "strategy-sharpe", instrument="ASX200", series="ASX200.tradable.STW"
    )
    with pytest.raises(
        FamilyError, match=re.escape(f"{family_file}: instrument:") + ".*dividends.*currency"
    ):
        load_family(family_file)


def test_load_asx200_event(family_file: Path) -> None:
    write_settings(family_file, "event-return", instrument="ASX200", series="ASX200.spot.yahoo")
    assert load_family(family_file).instrument == "ASX200"


def test_cannot_lock_invalid_family(tmp_path: Path, family_file: Path) -> None:
    write_settings(family_file, "event-target", key="outcome.series")
    db_path = tmp_path / "tt.duckdb"
    registry = Registry(db_path)
    with pytest.raises(FamilyError, match=re.escape(f"{family_file}: outcome.series:")):
        lock_family(registry, tmp_path, "F0003", LOCKED_AT)
    with duckdb.connect(str(db_path)) as connection:
        assert connection.execute("SELECT family_id FROM families").fetchall() == []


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
        ("effect_ci_excludes: 0", "effect_ci_excludes: -0.01", "effect_ci_excludes"),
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


def test_lock_and_check_family(run_repo: Path, family_file: Path) -> None:
    tmp_path = run_repo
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
            "attempt_id run_key family_id family_sha256 variant_id trial_sha256 mode start end "
            "git_commit git_dirty snapshot_id config_hash seed initiator status error replay_of "
            "started_at finished_at"
        ),
        "trials": "family_id variant_id trial_sha256 first_attempt_id",
        "metrics": "attempt_id series metric value ci_low ci_high",
        "trades": (
            "attempt_id decision_at fill_series fill_bar_end fill_price price_type weight_before "
            "weight_after traded cost_bps synthetic_fill first_return"
        ),
        "verdicts": (
            "family_id variant_id stage verdict p_value q_value n_tests effect ci_low ci_high "
            "n_independent deflated_sharpe attempt_id decided_at"
        ),
        "forward_record": "family_id variant_id signal_at state recorded_at snapshot_id git_commit",
        "forward_checks": (
            "family_id variant_id checked_at snapshot_id status detail complete_through "
            "held_from held_to n_recorded n_changed"
        ),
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
            "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
            "WHERE table_name = 'forward_checks' AND column_name IN ('held_from', 'held_to') "
            "ORDER BY ordinal_position"
        ).fetchall() == [
            ("held_from", "TIMESTAMP WITH TIME ZONE", "YES"),
            ("held_to", "TIMESTAMP WITH TIME ZONE", "YES"),
        ]
        assert connection.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'trades' AND is_nullable = 'YES'"
        ).fetchall() == [("first_return",)]


@pytest.mark.parametrize("value", ["!!set {a, b}", "!!binary aGk="])
def test_family_refuses_parameters_that_cannot_be_hashed(family_file: Path, value: str) -> None:
    text = family_file.read_text(encoding="utf-8")
    edited, count = re.subn(r"params: \{", f"params: {{ odd: {value}, ", text, count=1)
    if not count:
        edited, count = re.subn(
            r"( +)params:\n( +)", rf"\1params:\n\2odd: {value}\n\2", text, count=1
        )
    assert count == 1
    family_file.write_text(edited, encoding="utf-8")
    with pytest.raises(FamilyError, match="variant"):
        load_family(family_file)
