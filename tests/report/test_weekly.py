from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from shutil import copytree

import polars as pl
import pytest
import typer
from chartbook.test_overlays import bars, publish, record_verdict, utc
from typer.testing import CliRunner

from tt import cli
from tt.chartbook.scenarios import Branch, Invalidation, Resolution, Scenario, ScenarioStore, Target
from tt.config import load_config
from tt.registry import Registry
from tt.registry.families import family_path, load_family, lock_family
from tt.report.weekly import write_weekly
from tt.store.curate import OBSERVATIONS_SCHEMA
from tt.store.manifest import Manifest

NOW = utc("2027-01-20 12:00")
START = utc("2027-01-11")
END = utc("2027-01-18")
FETCHED = utc("2027-01-19")
TICK = timedelta(microseconds=1)
BTC = "BTC.spot.bitstamp"
HEADINGS = (
    "Data",
    "Prices",
    "Supported methods",
    "Unvalidated methods",
    "Alerts sent",
    "Scenarios",
)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    copytree(Path(__file__).parents[2] / "config", tmp_path / "config")
    return tmp_path


def _write(repo: Path) -> Path:
    return write_weekly(repo, load_config(repo), NOW)


def _section(markdown: str, name: str) -> str:
    return markdown.split(f"\n## {name}\n", 1)[1].split("\n## ", 1)[0]


@pytest.mark.parametrize(
    ("now", "monday"),
    [(NOW, "2027-01-11"), (END, "2027-01-11"), (END - TICK, "2027-01-04")],
)
def test_cli_week(repo: Path, monkeypatch: pytest.MonkeyPatch, now: datetime, monday: str) -> None:
    monkeypatch.setattr(cli, "_repo_root", lambda: repo)
    monkeypatch.setattr(cli, "now", lambda: now)
    result = CliRunner().invoke(cli.app, ["report", "weekly"])
    path = repo / f"reports/weekly-{monday}.md"
    assert result.exit_code == 0, result.exception
    assert Path(result.stdout.strip()) == path
    assert f"{monday} to {(date.fromisoformat(monday) + timedelta(days=6))}" in path.read_text()


def _publish_prices(
    repo: Path,
    prices: pl.DataFrame,
    observations: pl.DataFrame | None = None,
    *,
    fetched: datetime = FETCHED,
) -> None:
    publish(repo, prices, observations)
    (repo / "data/curated/snapshots/S1/inputs.json").write_text(
        f'{{"raw":[{{"file":"{fetched:%Y%m%dT%H%M%S%fZ}.csv"}}]}}'
    )


def test_daily_rewrites_report_after_update_recovers(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monday = END + timedelta(minutes=30)
    tuesday = monday + timedelta(days=1)
    monkeypatch.setattr(cli, "_repo_root", lambda: repo)
    monkeypatch.setattr(cli, "resolve", lambda: None)
    monkeypatch.setattr(cli, "alerts_check", lambda: None)
    monkeypatch.setattr(cli, "now", lambda: monday)

    def fail() -> None:
        raise typer.Exit(1)

    monkeypatch.setattr(cli, "update", fail)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["daily"]).exit_code == 1
    path = repo / "reports/weekly-2027-01-11.md"
    prices = _section(path.read_text(), "Prices")
    assert f"Bitcoin ({BTC}) — no data for the week." in prices

    def update() -> None:
        _publish_prices(repo, bars(END - timedelta(days=1), "1d", [(111, 109, 110)]))

    monkeypatch.setattr(cli, "update", update)
    monkeypatch.setattr(cli, "now", lambda: tuesday)
    assert runner.invoke(cli.app, ["daily"]).exit_code == 0
    assert f"Bitcoin ({BTC}) — 110.00 on 2027-01-17" in _section(path.read_text(), "Prices")


def test_daily_report_uses_write_time_and_start_week(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = END - timedelta(minutes=30)
    fetched = END + timedelta(minutes=15)
    write_at = fetched + timedelta(minutes=30)
    clock = iter((started, write_at))
    monkeypatch.setattr(cli, "_repo_root", lambda: repo)
    monkeypatch.setattr(cli, "now", lambda: next(clock, write_at))
    monkeypatch.setattr(cli, "resolve", lambda: None)
    monkeypatch.setattr(cli, "alerts_check", lambda: None)

    def update() -> None:
        prices = pl.concat(
            [
                bars(utc("2027-01-09"), "1d", [(111, 109, 110)]).with_columns(
                    available_at=pl.lit(fetched)
                ),
                bars(utc("2027-01-10"), "1d", [(999, 998, 999)]).with_columns(
                    available_at=pl.lit(write_at + TICK)
                ),
            ]
        )
        _publish_prices(repo, prices, fetched=fetched)

    monkeypatch.setattr(cli, "update", update)
    result = CliRunner().invoke(cli.app, ["daily"])
    assert result.exit_code == 0, result.output
    markdown = (repo / "reports/weekly-2027-01-04.md").read_text()
    assert "0.5 hours old" in _section(markdown, "Data")
    prices = _section(markdown, "Prices")
    assert "110.00 on 2027-01-09" in prices
    assert "999" not in prices


def test_data_age_cannot_be_negative(repo: Path) -> None:
    _publish_prices(repo, bars(START, "1d", [(111, 109, 110)]), fetched=NOW + timedelta(hours=1))
    assert " is 0.0 hours old." in _section(_write(repo).read_text(), "Data")


@pytest.mark.parametrize(
    ("prior", "change"),
    [("2026-12-04", "+6.1% since 2026-12-04"), ("2027-01-03", "+6.1%")],
)
def test_price_change_dates_an_old_close(repo: Path, prior: str, change: str) -> None:
    prices = pl.concat(
        [bars(utc(prior), "1d", [(101, 99, 100)]), bars(START, "1d", [(107, 105, 106.1)])]
    )
    _publish_prices(repo, prices)
    assert f"106.10 on 2027-01-11, {change}." in _section(_write(repo).read_text(), "Prices")


def test_prices(repo: Path) -> None:
    prices = pl.concat(
        [
            bars(utc(day), "1d", [(close + 1, close - 1, close)])
            for day, close in (("2027-01-10", 100), ("2027-01-17", 110), ("2027-01-18", 999))
        ]
    )
    observations = pl.DataFrame(
        [
            (
                "AUDUSD.spot.fred",
                "value",
                day.date(),
                day.date(),
                release.date(),
                value,
                release,
                False,
                "ok",
            )
            for day, release, value in [
                (utc("2027-01-08"), utc("2027-01-11"), 0.60),
                (utc("2027-01-15"), utc("2027-01-19"), 0.66),
                (utc("2027-01-18"), NOW, 0.99),
                (utc("2027-01-15"), NOW + TICK, 0.88),
            ]
        ],
        schema=OBSERVATIONS_SCHEMA,
        orient="row",
    )
    _publish_prices(repo, prices, observations)
    markdown = _write(repo).read_text()
    lines = _section(markdown, "Prices").splitlines()
    btc = next(line for line in lines if BTC in line)
    assert all(value in btc for value in ("110", "2027-01-17", "+10.0%"))
    assert "999" not in markdown
    fx = next(line for line in lines if "AUDUSD.spot.fred" in line)
    assert all(value in fx for value in ("0.66", "2027-01-15", "+10.0%"))
    for series in ("XAU.tradable.GLD", "XAG.tradable.SLV", "ASX200.spot.yahoo"):
        missing = next(line for line in lines if series in line)
        assert "no data" in missing.lower()
        assert "%" not in missing
    assert "36.0 hours" in _section(markdown, "Data")


def test_price_precision(repo: Path) -> None:
    prices = pl.concat(
        [
            bars(utc("2027-01-17"), "1d", [(close + 1, close - 1, close)]).with_columns(
                series_id=pl.lit(series)
            )
            for series, close in (
                ("XAU.tradable.GLD", 332.4400024),
                ("ASX200.spot.yahoo", 9026.900391),
            )
        ]
    )
    day = utc("2027-01-15").date()
    observations = pl.DataFrame(
        [("AUDUSD.spot.fred", "value", day, day, day, 0.6525, NOW, False, "ok")],
        schema=OBSERVATIONS_SCHEMA,
        orient="row",
    )
    _publish_prices(repo, prices, observations)
    lines = _section(_write(repo).read_text(), "Prices")
    assert "332.44 on" in lines
    assert "9,026.90 on" in lines
    assert "0.6525 on" in lines


@pytest.mark.parametrize("used", [False, True])
def test_data_lists_failing_downloads(repo: Path, used: bool) -> None:
    failed = BTC if used else "XAU.spot.dukascopy"
    Registry(repo / "data/tt.duckdb")
    manifest = Manifest(repo / "data/tt.duckdb")
    for series in (failed, "XAG.spot.dukascopy"):
        manifest.record_error("test", series, NOW, "https://example.com", "failed")
    data = _section(_write(repo).read_text(), "Data")
    assert all(line.startswith("- ") for line in data.splitlines() if line)
    series_list = ", ".join(sorted((failed, "XAG.spot.dukascopy")))
    assert f"- Downloads failing: {series_list}." in data
    assert ("- No method uses them." in data) is not used
    assert "fetch failing" not in data


def test_unvalidated_rule_questions_and_lock_status(repo: Path) -> None:
    registry = Registry(repo / "data/tt.duckdb")
    locked = load_family(family_path(repo, "F0001"))
    unlocked = load_family(family_path(repo, "F0002"))
    lock_family(registry, repo, locked.id, START - TICK)
    methods = _section(_write(repo).read_text(), "Unvalidated methods")
    assert f"- F0001/v1 — {locked.question}\n  - Not checked this week." in methods
    assert "0 states recorded" not in methods
    assert (f"- F0002/v1 — {unlocked.question}\n  - Not locked, so nothing is recorded.") in methods


def test_supported_rule_retains_last_state_when_unchecked(repo: Path) -> None:
    registry = Registry(repo / "data/tt.duckdb")
    family = load_family(family_path(repo, "F0001"))
    last = START - timedelta(days=2)
    lock_family(registry, repo, family.id, last - TICK)
    record_verdict(registry, family, "supported", "dev", "supported", decided_at=last)
    with registry._connection() as conn:
        conn.execute(
            "INSERT INTO forward_record VALUES ('F0001', 'v1', ?, ?, ?, 'S1', 'git')",
            [last, '[{"value":true}]', last],
        )
        conn.execute(
            "INSERT INTO forward_checks VALUES ('F0001', 'v1', ?, 'S1', 'ok', "
            "NULL, NULL, NULL, NULL, 1, 0)",
            [last],
        )
    supported = _section(_write(repo).read_text(), "Supported methods")
    assert "Now ON (signal dated 2027-01-09)." in supported
    assert "Not checked this week." in supported
    assert "No change recorded" not in supported


@pytest.mark.parametrize("supported", [False, True])
def test_counts_failed_checks_even_after_recovery(repo: Path, supported: bool) -> None:
    registry = Registry(repo / "data/tt.duckdb")
    family = load_family(family_path(repo, "F0001"))
    lock_family(registry, repo, family.id, START - TICK)
    if supported:
        record_verdict(registry, family, "supported", "dev", "supported", decided_at=START)
    with registry._connection() as conn:
        conn.executemany(
            "INSERT INTO forward_checks VALUES ('F0001', 'v1', ?, 'S1', ?, "
            "NULL, NULL, NULL, NULL, 0, 0)",
            [(START + timedelta(days=day), "error" if day < 2 else "ok") for day in range(7)]
            + [(END, "error")],
        )
    section = "Supported methods" if supported else "Unvalidated methods"
    assert "2 of 7 checks failed this week." in _section(_write(repo).read_text(), section)


def test_development_support_cannot_alert(repo: Path) -> None:
    registry = Registry(repo / "data/tt.duckdb")
    family = load_family(family_path(repo, "F0001"))
    lock_family(registry, repo, family.id, START - TICK)
    record_verdict(registry, family, "dev-run", "dev", "supported", decided_at=START)
    supported = _section(_write(repo).read_text(), "Supported methods")
    assert "Supported in development only, so it cannot alert (run dev-run)." in supported


@pytest.mark.parametrize(
    ("old", "new", "recorded_at", "wording"),
    [
        (True, False, START + timedelta(days=2), "Old gap (gap detail)."),
        (False, True, START + timedelta(days=2), "Waiting for new data (gap detail)."),
        (
            True,
            True,
            START + timedelta(days=2),
            "Waiting for new data. An older gap also remains. gap detail.",
        ),
        (True, False, None, "Waiting for new data (gap detail)."),
        (True, False, END, "Old gap (gap detail)."),
    ],
)
def test_waiting_and_old_gaps(
    repo: Path, old: bool, new: bool, recorded_at: datetime | None, wording: str
) -> None:
    registry = Registry(repo / "data/tt.duckdb")
    lock_family(registry, repo, "F0002", START - TICK)
    latest = START + timedelta(days=2)
    with registry._connection() as conn:
        if recorded_at is not None:
            conn.execute(
                "INSERT INTO forward_record VALUES ('F0002', 'v1', ?, ?, ?, 'S1', 'git')",
                [latest, '[{"value":true}]', recorded_at],
            )
        conn.execute(
            "INSERT INTO forward_checks VALUES ('F0002', 'v1', ?, 'S1', 'waiting', "
            "'Waiting for gap detail', NULL, ?, ?, 0, 0)",
            [
                latest + 2 * TICK,
                latest - TICK if old else latest + TICK,
                latest + TICK if new else latest - TICK,
            ],
        )
    assert wording in _section(_write(repo).read_text(), "Unvalidated methods")


@pytest.mark.parametrize(
    ("held", "filled", "wording"),
    [
        ((1, 1), (1,), "The held signal was recorded since."),
        ((1, 3), (1, 3), "Held signals were recorded since. The next check shows any gap left."),
        ((1, 3), (1,), "Waiting for new data (gap detail)."),
        ((1, 3), (3,), "Old gap (gap detail)."),
        ((1, 2), (1, 3), "Old gap (gap detail)."),
    ],
)
def test_filled_gap_is_not_reported_as_a_gap(
    repo: Path, held: tuple[int, int], filled: tuple[int, ...], wording: str
) -> None:
    registry = Registry(repo / "data/tt.duckdb")
    lock_family(registry, repo, "F0002", START - TICK)
    times = [START + timedelta(days=day) for day in held]
    with registry._connection() as conn:
        conn.execute(
            "INSERT INTO forward_checks VALUES ('F0002', 'v1', ?, 'S1', 'waiting', "
            "'Waiting for gap detail', NULL, ?, ?, 0, 0)",
            [START + timedelta(days=5), *times],
        )
        for day in filled:
            conn.execute(
                "INSERT INTO forward_record VALUES ('F0002', 'v1', ?, ?, ?, 'S1', 'git')",
                [START + timedelta(days=day), '[{"value":true}]', END],
            )
    unvalidated = _section(_write(repo).read_text(), "Unvalidated methods")
    assert wording in unvalidated
    assert ("gap detail" in unvalidated) == ("gap detail" in wording)


def test_verdicts_states_checks_and_alerts(repo: Path) -> None:
    registry = Registry(repo / "data/tt.duckdb")
    family = load_family(family_path(repo, "F0001"))
    lock_family(registry, repo, family.id, START - timedelta(days=7))
    record_verdict(registry, family, "visible-run", "confirm", "supported", decided_at=START)
    other = load_family(family_path(repo, "F0003"))
    lock_family(registry, repo, other.id, START - timedelta(days=7))
    record_verdict(registry, other, "hidden-run", "confirm", "supported", decided_at=START)
    record_verdict(registry, other, "at-week-end", "dev", "supported", decided_at=END)
    record_verdict(registry, family, "forward-at-week-end", "forward", "supported", decided_at=END)
    check = utc("2027-01-16 12:00")
    lock_family(registry, repo, "F0002", START - TICK)
    with registry._connection() as conn:
        conn.execute("UPDATE families SET confirmed_at = ? WHERE family_id = 'F0001'", [START])
        conn.execute(
            "UPDATE verdicts SET effect = 0.1, ci_low = 0.05, ci_high = 0.2, q_value = 0.02 "
            "WHERE attempt_id = 'visible-run'"
        )
        conn.executemany(
            "INSERT INTO forward_record VALUES (?, 'v1', ?, ?, ?, 'S1', 'git')",
            [
                ("F0001", START - TICK, '[{"value":false}]', START - TICK),
                ("F0001", check, '[{"value":true}]', check),
                ("F0001", END, '[{"value":false}]', END),
                ("F0003", check - TICK, '[{"value":"private-state-marker"}]', check),
                ("F0002", check - 2 * TICK, '[{"value":true}]', check),
            ],
        )
        conn.executemany(
            "INSERT INTO forward_checks VALUES (?, ?, ?, 'S1', ?, ?, ?, ?, ?, ?, 0)",
            [
                ("F0001", "v1", check, "ok", None, None, None, None, 1),
                ("F0003", "v1", START, "error", "superseded-error", None, None, None, 0),
                (
                    "F0003",
                    "v1",
                    check,
                    "waiting",
                    f"Waiting for {BTC}: missing daily bar for 2027-01-14",
                    check,
                    check,
                    check,
                    1,
                ),
                (
                    "F0003",
                    "v2",
                    check,
                    "error",
                    "failed-check-with-private-state-marker",
                    None,
                    None,
                    None,
                    0,
                ),
                (
                    "F0002",
                    "v1",
                    check,
                    "waiting",
                    f"Waiting for {BTC}: missing daily bar for 2027-01-13",
                    check,
                    check - 3 * TICK,
                    check - TICK,
                    1,
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO alerts VALUES ('F0001', 'v1', ?, ?, '[]', ?, ?, ?)",
            [
                (check.date(), check, "sent", check, check),
                ((check + timedelta(days=1)).date(), check, "failed", check, None),
                (END.date(), check, "sent", END, END),
            ],
        )

    markdown = _write(repo).read_text()
    supported = _section(markdown, "Supported methods")
    assert "visible-run" in supported and "confirmation" in supported
    assert all(value in supported for value in ("+10.0", "+5.0", "+20.0", "0.02"))
    assert f"- F0001/v1 — {family.question}\n" in supported
    assert "\n  - Now ON (was OFF)" in supported
    assert "\n  - Supported in confirmation, run visible-run." in supported
    unvalidated = _section(markdown, "Unvalidated methods")
    assert "1 state recorded" in unvalidated
    assert f"Waiting for new data ({BTC}: missing daily bar for 2027-01-14)." in unvalidated
    assert "check failed" in unvalidated
    assert (
        f"Waiting for new data. An older gap also remains. {BTC}: missing daily bar for 2027-01-13."
    ) in unvalidated
    assert unvalidated.count("Waiting for new data") == 2
    assert "cannot tell" not in unvalidated
    assert _write(repo).read_text() == markdown
    assert all(
        value not in markdown
        for value in ("private-state-marker", "hidden-run", "at-week-end", "superseded-error")
    )
    alerts = _section(markdown, "Alerts sent")
    assert alerts.count("F0001/v1") == 1 and "2027-01-16" in alerts


@pytest.mark.parametrize("database", [False, True])
def test_empty_report(repo: Path, database: bool) -> None:
    for path in (repo / "config/families").glob("*.yaml"):
        path.unlink()
    if database:
        Registry(repo / "data/tt.duckdb")
    else:
        assert not (repo / "data/tt.duckdb").exists()
    markdown = _write(repo).read_text()
    assert [line[3:] for line in markdown.splitlines() if line.startswith("## ")] == list(HEADINGS)
    for section in HEADINGS:
        assert "no " in _section(markdown, section).lower()


def test_bad_family_is_reported(repo: Path) -> None:
    family_path(repo, "F0001").write_bytes(b"\xff")
    markdown = _write(repo).read_text()
    methods = _section(markdown, "Unvalidated methods")
    assert "F0001" in methods and "utf-8" in methods.lower()
    assert "F0002" in methods
    assert "No scenarios" in _section(markdown, "Scenarios")


@pytest.mark.parametrize(
    ("series", "price", "shown"),
    [(BTC, 9026.900391, "9,026.90"), ("AUDUSD.spot.fred", 0.6525, "0.6525")],
)
def test_scenarios(repo: Path, series: str, price: float, shown: str) -> None:
    Registry(repo / "data/tt.duckdb")
    settings = load_config(repo).settings
    store = ScenarioStore(repo / "data/tt.duckdb", settings.holdout_start, settings.holdout_end)
    chart = bars(START - timedelta(days=2), "1d", [(101, 99, 100)]).with_columns(
        series_id=pl.lit(series)
    )
    _publish_prices(repo, chart.with_columns(available_at=pl.lit(START)))
    branch = Branch(
        "at limit",
        True,
        Invalidation("low", "below", "1d", price=90),
        (Target(price=120),),
        NOW + timedelta(days=14),
    )
    scenario = Scenario(
        START,
        "owner",
        "BTC",
        series,
        "1d",
        "S1",
        START,
        "manual",
        "A thesis: @owner & friends! [plain] (plain).\n"
        "## Heading\n- Bulleted\n1. Numbered\n[link](guide.md) <b>bold</b>\n"
        "| a | b | `code` *emphasis* _more_",
        (),
        (branch,),
    )
    at_limit = store.save(scenario)
    beyond = store.save(replace(scenario, branches=(replace(branch, expiry=branch.expiry + TICK),)))
    practice = store.save(replace(scenario, as_of=START - TICK))
    store.save(replace(scenario, thesis="## Leading heading", as_of=START - TICK))
    store.save(replace(scenario, thesis="- Leading list", as_of=START - TICK))
    store.save(replace(scenario, thesis="1. Leading ordered list", as_of=START - TICK))
    publish(repo, chart.with_columns(available_at=pl.lit(START - TICK)), sid="S2")
    resolved = store.save(
        replace(
            scenario,
            created_at=START - TICK,
            as_of=START - TICK,
            snapshot_id="S2",
            branches=(replace(branch, label="hit *target*"),),
        )
    )
    assert store.record_resolution(
        resolved,
        0,
        Resolution("target_hit", "1d", utc("2027-01-12"), utc("2027-01-13"), price, "S1", START),
    )
    result = _section(_write(repo).read_text(), "Scenarios")
    saved, outcomes = result.split("### Resolved", 1)
    outcomes, expiry = outcomes.split("### Expiring", 1)
    assert all(sid in saved for sid in (at_limit, beyond, practice))
    assert resolved not in saved
    assert "practice, replay only" in saved
    assert "A thesis: @owner & friends! [plain] (plain)." in saved
    assert all(token not in saved for token in ("\n## Heading", "\n- Bulleted", "\n1. Numbered"))
    assert r"[link\](guide.md)" in saved and r"\<b>bold\</b>" in saved
    assert r"\| a \| b \| \`code\` \*emphasis\* \_more\_" in saved
    assert r"  - \## Leading heading" in saved
    assert r"  - \- Leading list" in saved
    assert r"  - 1\. Leading ordered list" in saved
    assert resolved in outcomes and f"target hit at {shown} (bar date " in outcomes
    assert "2027-01-12" in outcomes and r"hit \*target\*" in outcomes
    assert at_limit in expiry
    assert all(sid not in expiry for sid in (beyond, practice, resolved))


def test_repeat_and_interrupted_replace(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(repo)
    earlier = path.read_bytes()
    assert _write(repo).read_bytes() == earlier

    def interrupt(_source: Path, _target: Path) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _write(repo)
    assert path.read_bytes() == earlier
    assert list(path.parent.iterdir()) == [path]
