from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copytree

import duckdb
import pytest
from typer.testing import CliRunner

from tt import cli
from tt.access import DataAccess
from tt.chartbook.scenarios import Branch, Invalidation, Scenario, ScenarioStore, Target
from tt.config import load_config
from tt.store.snapshot import publish as set_current

SERIES = "BTC.spot.bitstamp"
NOW = datetime(2026, 1, 10, tzinfo=UTC)
type DailyRow = tuple[date, float | None, float | None, float | None]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    copytree(Path(__file__).parents[1] / "config", tmp_path / "config")
    monkeypatch.setattr(cli, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "now", lambda: NOW)
    return tmp_path


def test_resolve_without_snapshot(root: Path) -> None:
    result = CliRunner().invoke(cli.app, ["scenarios", "resolve"])
    assert result.exit_code == 1
    assert "tt data update" in result.output


def test_resolve_command(
    root: Path, publish: Callable[[Sequence[DailyRow], str], DataAccess]
) -> None:
    as_of = datetime(2026, 1, 5, 0, 5, tzinfo=UTC)
    current = publish([(date(2026, 1, 4), 105, 95, 100)], SERIES)
    live = publish(
        [
            (date(2026, 1, 5), 105, 95, 100),
            (date(2026, 1, 6), 120, 95, 100),
        ],
        SERIES,
    )
    data_root = root / "data"
    for access, name in ((current, "own"), (live, "current")):
        copytree(access.data_root / "curated/snapshots/S1", data_root / "curated/snapshots" / name)
    set_current(data_root, "current")

    runner = CliRunner()
    empty = runner.invoke(cli.app, ["scenarios", "resolve"])
    assert empty.exit_code == 0
    assert "no scenarios" in empty.stdout.lower()

    config = load_config(root)
    store = ScenarioStore(
        data_root / "tt.duckdb", config.settings.holdout_start, config.settings.holdout_end
    )
    branch = Branch(
        "primary",
        True,
        Invalidation("low", "below", "1d", price=90),
        (Target(price=120),),
        as_of + timedelta(days=14),
    )
    store.save(
        Scenario(
            as_of + timedelta(hours=10),
            "owner",
            "BTC",
            SERIES,
            "1d",
            "current",
            as_of,
            "manual",
            "",
            (),
            (branch,),
        )
    )
    store.save(
        Scenario(
            as_of + timedelta(hours=10),
            "owner",
            "BTC",
            SERIES,
            "1d",
            "own",
            as_of,
            "manual",
            "",
            (),
            (branch,),
        )
    )
    store.save(
        Scenario(
            as_of + timedelta(hours=10),
            "owner",
            "BTC",
            SERIES,
            "1d",
            "own",
            as_of,
            "manual",
            "",
            (),
            (Branch("primary", True, branch.invalidation, (Target(price=130),), branch.expiry),),
        )
    )

    result = runner.invoke(cli.app, ["scenarios", "resolve"])
    assert result.exit_code == 0, result.exception
    assert result.stdout.splitlines() == [
        "S0001: practice, replay only",
        "S0002 primary: target hit at 120 on 2026-01-06 (1d bar)",
        "S0003 primary: still open",
        "1 resolved, 1 still open, 1 practice",
    ]
    repeat = runner.invoke(cli.app, ["scenarios", "resolve"])
    assert repeat.exit_code == 0
    assert repeat.stdout.splitlines() == [
        "S0001: practice, replay only",
        "S0003 primary: still open",
        "0 resolved, 1 still open, 1 practice",
    ]


def test_resolve_reports_a_busy_database(
    root: Path,
    publish: Callable[[Sequence[DailyRow], str], DataAccess],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = publish([(date(2026, 1, 4), 105, 95, 100)], SERIES)
    source = current.data_root / "curated/snapshots/S1"
    copytree(source, root / "data/curated/snapshots/current")
    set_current(root / "data", "current")

    def busy(self: ScenarioStore) -> list[Scenario]:
        raise duckdb.IOException("Could not set lock on file")

    monkeypatch.setattr(ScenarioStore, "list", busy)
    result = CliRunner().invoke(cli.app, ["scenarios", "resolve"])
    assert result.exit_code == 1
    assert "run this again" in result.output
