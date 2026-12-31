from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from shutil import copytree, rmtree

import duckdb
import polars as pl
import pytest
from chartbook.test_overlays import bars, check_inputs, mark_confirmed, publish, record_verdict, utc

from tt.chartbook.overlays import OverlayChoice
from tt.chartbook.scenarios import (
    Anchor,
    Branch,
    Invalidation,
    Resolution,
    Scenario,
    ScenarioSignal,
    ScenarioStore,
    Target,
)
from tt.config import load_config
from tt.registry import Registry
from tt.registry.families import family_path, family_sha256, load_family, lock_family
from tt.report.methods import data_report, method_reports, scenario_reports
from tt.store.manifest import Manifest

NOW = utc("2026-12-31")
TICK = timedelta(microseconds=1)
DAY = timedelta(days=1)
SERIES = "BTC.spot.bitstamp"
ONCHAIN = "BTC.onchain.coinmetrics"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    copytree(Path(__file__).parents[2] / "config", tmp_path / "config")
    return tmp_path


@pytest.fixture
def registry(repo: Path) -> Registry:
    return Registry(repo / "data/tt.duckdb")


@pytest.fixture
def store(repo: Path) -> ScenarioStore:
    settings = load_config(repo).settings
    return ScenarioStore(repo / "data/tt.duckdb", settings.holdout_start, settings.holdout_end)


@pytest.fixture
def scenario(repo: Path) -> Scenario:
    chart = bars(NOW - 2 * DAY, "1d", [(101, 99, 100)])
    publish(repo, chart.with_columns(available_at=pl.lit(NOW)))
    return Scenario(
        NOW,
        "owner",
        "BTC",
        SERIES,
        "1d",
        "S1",
        NOW,
        "manual",
        "range",
        (
            Anchor("L1", "level", "target", None, 120),
            Anchor("L2", "level", "stop", None, 90),
            Anchor("Z1", "zone", "upper", NOW - DAY, 110, NOW, 115),
            Anchor("Z2", "zone", "lower", NOW - DAY, 80, NOW, 85),
        ),
        (
            Branch(
                "long",
                True,
                Invalidation("low", "below", "1d", anchor_id="L2"),
                (Target(anchor_id="L1"), Target(anchor_id="Z1")),
                NOW + DAY,
            ),
            Branch(
                "short",
                False,
                Invalidation("close", "above", "1d", anchor_id="Z1"),
                (Target(anchor_id="Z2"),),
                NOW + TICK,
            ),
        ),
    )


def test_variants_and_stored_evidence(repo: Path, registry: Registry) -> None:
    path = family_path(repo, "F0003")
    family = load_family(path)
    empty = method_reports(repo, registry)[2]
    assert empty.supported == ()
    assert [(item.variant.id, item.verdict) for item in empty.unvalidated] == [
        ("v1", None),
        ("v2", None),
    ]

    record_verdict(registry, family, "v1-attempt", "dev", "supported", decided_at=NOW)
    record_verdict(
        registry,
        replace(family, variants=(family.variants[1],)),
        "v2-attempt",
        "dev",
        "not_supported",
        decided_at=NOW,
    )
    with registry._connection() as conn:
        conn.execute(
            "UPDATE runs SET family_sha256 = ? WHERE attempt_id = 'v1-attempt'",
            [family_sha256(path)],
        )
        conn.execute(
            "UPDATE verdicts SET effect = 0.0644, ci_low = -0.0376, ci_high = 0.1659, "
            "p_value = 0.3568, q_value = 0.8856, n_tests = 5, n_independent = 19 "
            "WHERE attempt_id = 'v1-attempt'"
        )

    report = method_reports(repo, registry)[2]
    (supported,) = report.supported
    (unvalidated,) = report.unvalidated
    assert supported.variant.id == "v1"
    assert unvalidated.variant.id == "v2"
    assert unvalidated.verdict is not None and unvalidated.verdict.verdict == "not_supported"
    verdict = supported.verdict
    assert verdict is not None
    assert (
        verdict.effect,
        verdict.ci_low,
        verdict.ci_high,
        verdict.p_value,
        verdict.q_value,
        verdict.n_tests,
        verdict.n_independent,
        verdict.attempt_id,
    ) == (0.0644, -0.0376, 0.1659, 0.3568, 0.8856, 5, 19, "v1-attempt")
    assert not supported.family_file_changed

    path.write_text(
        path.read_text().replace("min_independent_events: 10", "min_independent_events: 11")
    )
    (changed,) = method_reports(repo, registry)[2].supported
    assert changed.family_file_changed
    assert changed.verdict == verdict


def test_current_trial_and_latest_dev(repo: Path, registry: Registry) -> None:
    family = load_family(family_path(repo, "F0003"))
    record_verdict(registry, family, "old-trial", "dev", "supported", trial="old")
    assert method_reports(repo, registry)[2].unvalidated[0].verdict is None
    record_verdict(registry, family, "early", "dev", "supported", decided_at=NOW)
    record_verdict(
        registry,
        family,
        "a-later",
        "dev",
        "insufficient_evidence",
        decided_at=NOW + DAY,
    )
    report = method_reports(repo, registry)[2]
    assert report.supported == ()
    verdict = report.unvalidated[0].verdict
    assert verdict is not None and verdict.verdict == "insufficient_evidence"
    assert verdict.attempt_id == "a-later"


def test_confirmation_is_hidden_until_complete(repo: Path, registry: Registry) -> None:
    family = load_family(family_path(repo, "F0003"))
    lock_family(registry, repo, family.id, NOW)
    record_verdict(registry, family, "dev", "dev", "supported")
    before = method_reports(repo, registry)
    record_verdict(registry, family, "confirm", "confirm", "not_supported")
    assert method_reports(repo, registry) == before
    verdict = before[2].supported[0].verdict
    assert verdict is not None and verdict.stage == "dev"
    mark_confirmed(registry)
    report = method_reports(repo, registry)[2]
    assert report.supported == ()
    verdict = report.unvalidated[0].verdict
    assert verdict is not None and verdict.stage == "confirm"
    assert verdict.verdict == "not_supported"


@pytest.mark.parametrize("locked", [True, False])
def test_bad_family_is_reported_in_isolation(repo: Path, registry: Registry, locked: bool) -> None:
    path = family_path(repo, "F0003")
    if locked:
        lock_family(registry, repo, "F0003", NOW)
        path.write_text(path.read_text() + "\n# changed\n")
    else:
        path.write_text("id: [")
    reports = method_reports(repo, registry)
    assert [item.family_id for item in reports] == ["F0001", "F0002", "F0003"]
    assert all(item.family is not None and item.unvalidated for item in reports[:2])
    failed = reports[2]
    assert failed.error and failed.family is None
    assert failed.supported == failed.unvalidated == ()
    if locked:
        assert "locked file changed" in failed.error


def test_branch_levels_practice_and_expiry(repo: Path, store: ScenarioStore, scenario: Scenario):
    store.save(scenario, last_close=100)
    expiring = (replace(scenario.branches[0], expiry=NOW), scenario.branches[1])
    store.save(replace(scenario, as_of=NOW - TICK, branches=expiring), last_close=100)
    chart = bars(NOW - 3 * DAY, "1d", [(101, 99, 100)])
    publish(repo, chart.with_columns(available_at=pl.lit(NOW - DAY)), sid="S2")
    store.save(replace(scenario, as_of=NOW - DAY, snapshot_id="S2", branches=expiring))
    live, practice, expiry = scenario_reports(store, repo / "data", NOW)
    long, short = live.branches
    assert long.invalidation_price == 90
    assert long.target_prices == (120, 110)
    assert short.invalidation_price == 115
    assert short.target_prices == (85,)
    assert long.state == short.state == "open"
    assert all(branch.state == "open" for branch in expiry.branches)
    assert expiry.branches[0].past_expiry and not expiry.branches[1].past_expiry
    assert all(
        branch.state == "practice" and not branch.past_expiry for branch in practice.branches
    )


def test_resolution_and_saved_signal(repo: Path, store: ScenarioStore, scenario: Scenario):
    choice = OverlayChoice("F0003", "v1", "donalt.range_reclaim@1", {}, SERIES, "1d", 13, None)
    signal = ScenarioSignal(choice, NOW - DAY)
    sid = store.save(replace(scenario, signal=signal))
    manual_id = store.save(scenario)
    result = Resolution("target_hit", "1d", NOW - DAY, NOW, 120, "S2", NOW)
    assert store.record_resolution(sid, 0, result)
    started, manual = scenario_reports(store, repo / "data", NOW)
    assert started.scenario.scenario_id == sid and manual.scenario.scenario_id == manual_id
    assert started.family_id == "F0003" and manual.family_id is None
    hit, still_open = started.branches
    assert (hit.state, hit.resolution, hit.past_expiry) == ("target_hit", result, False)
    assert (still_open.state, still_open.resolution) == ("open", None)


@pytest.mark.parametrize("broken", ["missing", "corrupt"])
def test_unreadable_snapshot_isolated(
    repo: Path, store: ScenarioStore, scenario: Scenario, broken: str
) -> None:
    past = (replace(scenario.branches[0], expiry=NOW),)
    store.save(replace(scenario, as_of=NOW - TICK, branches=past))
    chart = bars(NOW - 2 * DAY, "1d", [(101, 99, 100)])
    publish(repo, chart.with_columns(available_at=pl.lit(NOW)), sid="S2")
    store.save(replace(scenario, snapshot_id="S2", as_of=NOW - TICK))
    path = repo / "data/curated/snapshots/S1"
    if broken == "missing":
        rmtree(path)
    else:
        (path / "bars.parquet").write_text("invalid")
    missing, other = scenario_reports(store, repo / "data", NOW)
    assert all(
        branch.state == "open"
        and not branch.past_expiry
        and branch.note
        and "snapshot" in branch.note.lower()
        for branch in missing.branches
    )
    assert all(branch.state == "practice" and branch.note is None for branch in other.branches)


@pytest.mark.parametrize("legacy_type", ["trendline", "unknown anchor"])
def test_legacy_level_errors_are_isolated(
    repo: Path, store: ScenarioStore, scenario: Scenario, legacy_type: str
) -> None:
    sid = store.save(scenario)
    store.save(scenario)
    with duckdb.connect(str(repo / "data/tt.duckdb")) as conn:
        if legacy_type == "trendline":
            conn.execute(
                "UPDATE anchors SET type = 'trendline' WHERE scenario_id = ? AND anchor_id = 'L1'",
                [sid],
            )
        else:
            conn.execute(
                "UPDATE scenario_branches SET targets = "
                "[{'price': NULL, 'anchor_id': 'missing'}] WHERE scenario_id = ? "
                "AND branch_position = 0",
                [sid],
            )
    old, other = scenario_reports(store, repo / "data", NOW)
    branch = old.branches[0]
    assert (branch.invalidation_price, branch.target_prices) == (None, ())
    assert branch.note
    assert other.branches[0].target_prices == (120, 110)
    assert other.branches[0].note is None


def test_reports_leave_records_intact(
    repo: Path, registry: Registry, store: ScenarioStore, scenario: Scenario
) -> None:
    config = load_config(repo)
    family = load_family(family_path(repo, "F0003"))
    record_verdict(registry, family, "v1-attempt", "dev", "supported")
    sid = store.save(scenario)
    result = Resolution("target_hit", "1d", NOW - DAY, NOW, 120, "S1", NOW)
    assert store.record_resolution(sid, 0, result)
    _add_snapshot_inputs(repo)

    def rows() -> list[list[tuple]]:
        tables = ("scenarios", "scenario_branches", "scenario_resolutions", "verdicts", "runs")
        with registry._connection() as conn:
            return [
                conn.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall() for table in tables
            ]

    before = rows()
    methods = method_reports(repo, registry)
    scenario_reports(store, repo / "data", NOW)
    data_report(repo / "data", config, methods, NOW)
    assert rows() == before


def _add_snapshot_inputs(repo: Path) -> None:
    (repo / "data/curated/snapshots/S1/inputs.json").write_text(
        '{"raw":[{"file":"20261230T000000000000Z.csv"}]}'
    )


def test_latest_and_fetch_failures(repo: Path, registry: Registry) -> None:
    config = load_config(repo)
    weekly = bars(utc("2026-12-21"), "1w", [(101, 99, 100), (101, 99, 100)])
    daily = bars(NOW - 2 * DAY, "1d", [(101, 99, 100)])
    _, observations = check_inputs()
    observations = observations.with_columns(
        period_date=pl.Series([date(2026, 12, 28), date(2026, 12, 30)]),
        period_end=pl.Series([date(2026, 12, 29), date(2026, 12, 30)]),
        available_at=pl.Series([NOW, NOW + TICK]),
    )
    publish(repo, pl.concat([weekly, daily]), observations)
    _add_snapshot_inputs(repo)
    root = repo / "data"
    manifest = Manifest(root / "tt.duckdb")
    manifest.record_error("dukascopy", "XAU.spot.dukascopy", NOW, "https://example.com", "failed")
    methods = method_reports(repo, registry)
    fresh = data_report(root, config, methods, NOW)
    assert fresh.status.stale
    assert fresh.status.failed_series == ["XAU.spot.dukascopy"]
    assert [(item.series_id, item.latest) for item in fresh.inputs["F0001"]] == [
        (SERIES, date(2026, 12, 27)),
        (ONCHAIN, date(2026, 12, 29)),
    ]
    assert not any(item.fetch_failing for inputs in fresh.inputs.values() for item in inputs)
    manifest.record_error("coinmetrics", ONCHAIN, NOW, "https://example.com", "failed")
    failing = data_report(root, config, methods, NOW)
    assert [item.fetch_failing for item in failing.inputs["F0001"]] == [False, True]


def test_no_published_snapshot(repo: Path, registry: Registry) -> None:
    config = load_config(repo)
    methods = method_reports(repo, registry)
    data = data_report(repo / "data", config, methods, NOW)
    assert data.status.current_id is None
    assert list(data.inputs) == ["F0001", "F0002", "F0003"]
    assert all(inputs for inputs in data.inputs.values())
    assert all(item.latest is None for inputs in data.inputs.values() for item in inputs)


def test_unknown_signal_does_not_hide_other_methods(repo: Path, registry: Registry) -> None:
    path = family_path(repo, "F0003")
    path.write_text(path.read_text().replace("donalt.range_reclaim@1", "donalt.unknown@1"))
    data = data_report(repo / "data", load_config(repo), method_reports(repo, registry), NOW)
    assert data.inputs["F0003"] == ()
    assert data.inputs["F0001"] and data.inputs["F0002"]


def test_daily_bars_do_not_make_a_weekly_scenario_practice(
    repo: Path, store: ScenarioStore, scenario: Scenario
) -> None:
    weekly = bars(utc("2026-12-21"), "1w", [(101, 99, 100)])
    daily = bars(NOW - 2 * DAY, "1d", [(101, 99, 100)])
    publish(repo, pl.concat([weekly, daily]), sid="S2")
    as_of = weekly["available_at"][0]
    assert daily["available_at"][0] > as_of
    store.save(replace(scenario, timeframe="1w", snapshot_id="S2", as_of=as_of))
    (report,) = scenario_reports(store, repo / "data", NOW)
    assert all(branch.state == "open" for branch in report.branches)


@pytest.mark.parametrize("lag", ["stopped", "null"])
def test_latest_follows_the_field_furthest_behind(repo: Path, registry: Registry, lag: str) -> None:
    _, rows = check_inputs()
    rows = rows.with_columns(
        period_end=pl.Series([date(2026, 12, 1), date(2026, 12, 29)]), available_at=pl.lit(NOW)
    )
    price = rows.with_columns(field=pl.lit("price_usd"))
    derived = rows.head(1)
    if lag == "null":
        derived = rows.with_columns(value=pl.Series([100.0, None]))
    publish(repo, bars(NOW - 2 * DAY, "1d", [(101, 99, 100)]), pl.concat([price, derived]))
    _add_snapshot_inputs(repo)
    data = data_report(repo / "data", load_config(repo), method_reports(repo, registry), NOW)
    assert data.inputs["F0001"][1].latest == date(2026, 12, 1)
