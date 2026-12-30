from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tt import cli
from tt.access import DataAccess
from tt.config import Config, load_config
from tt.engine.simulator import buy_and_hold
from tt.registry import Registry, runs
from tt.registry.confirm import confirm
from tt.registry.families import Family, Variant
from tt.registry.reads import RegistryReader

SERIES = "BTC.spot.test"
START = date(2021, 12, 30)
END = date(2021, 12, 31)
NOW = datetime(2026, 12, 10, tzinfo=UTC)


@pytest.fixture
def trade_config(run_repo: Path) -> Config:
    config = load_config(run_repo)
    btc = config.instruments["BTC"]
    bitstamp = btc.series["BTC.spot.bitstamp"]
    return replace(
        config,
        instruments={"BTC": replace(btc, series={SERIES: replace(bitstamp, id=SERIES)})},
        settings=replace(config.settings, costs_bps={SERIES: 25.0}),
    )


@pytest.fixture
def trade_runner(trade_config: Config) -> runs.Runner:
    def run(
        access: DataAccess,
        family: Family,
        variant: Variant,
        config: Config,
        start: date,
        end: date,
        seed: int,
    ) -> runs.RunOutput:
        simulation = buy_and_hold(
            access,
            trade_config,
            SERIES,
            datetime.combine(start, time.min, UTC),
            datetime.combine(end + timedelta(days=1), time.min, UTC),
        )
        return runs.RunOutput(
            [runs.Metric(SERIES, "return", simulation.total_return(1))], simulation.trades
        )

    return run


@pytest.fixture
def run_dev_trades(registry: Registry, run_repo: Path) -> Callable[..., runs.Attempt]:
    def run(runner: runs.Runner) -> runs.Attempt:
        return runs.execute(
            registry,
            run_repo,
            run_repo / "data",
            "F0003",
            "v1",
            "dev",
            START,
            END,
            initiator="owner",
            now=lambda: NOW,
            runner=runner,
        )

    return run


@pytest.mark.parametrize(("end", "first_return"), [(END, 0.0), (START, None)])
def test_simulator_trades_round_trip_and_replay(
    registry: Registry,
    run_repo: Path,
    trade_config: Config,
    trade_runner: runs.Runner,
    run_dev_trades: Callable[..., runs.Attempt],
    end: date,
    first_return: float | None,
) -> None:
    expected = buy_and_hold(
        DataAccess("dev", run_repo / "data"),
        trade_config,
        SERIES,
        datetime(2021, 12, 30, tzinfo=UTC),
        datetime.combine(end + timedelta(days=1), time.min, UTC),
    ).trades
    (trade,) = expected
    assert trade.first_return == first_return

    def run_comparison(
        access: DataAccess,
        family: Family,
        variant: Variant,
        config: Config,
        start: date,
        registered_end: date,
        seed: int,
    ) -> runs.RunOutput:
        assert registered_end == END
        return trade_runner(access, family, variant, config, start, end, seed)

    attempt = run_dev_trades(run_comparison)
    assert attempt.status == "ok", attempt.error
    assert attempt.trades == expected

    result = runs.replay(
        registry,
        run_repo,
        run_repo / "data",
        attempt.attempt_id,
        initiator="owner",
        now=lambda: NOW,
        runner=run_comparison,
    )
    assert result.identical is True
    assert result.differences == []
    assert result.attempt.attempt_id != attempt.attempt_id
    assert result.attempt.trades == expected

    reader = RegistryReader(registry, "dev")
    for attempt_id in (attempt.attempt_id, result.attempt.attempt_id):
        expected_row = {"attempt_id": attempt_id, **asdict(trade)}
        stored = reader.trades(attempt_id)
        assert stored.columns == list(expected_row)
        assert stored.to_dicts() == [expected_row]


@pytest.mark.parametrize("change", ["fill_price", "missing", "added"])
def test_replay_reports_trade_difference(
    registry: Registry,
    run_repo: Path,
    trade_runner: runs.Runner,
    run_dev_trades: Callable[..., runs.Attempt],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    original = run_dev_trades(trade_runner)
    assert original.status == "ok", original.error
    (trade,) = original.trades
    label = f"{SERIES}/{trade.fill_bar_end.isoformat()}"
    added = replace(trade, fill_bar_end=trade.fill_bar_end + timedelta(days=1))
    if change == "fill_price":
        price = trade.fill_price + 1.0
        trades = (replace(trade, fill_price=price),)
        difference = f"{label} fill_price: {trade.fill_price!r} -> {price!r}"
    elif change == "missing":
        trades = ()
        difference = f"{label}: missing"
    else:
        trades = (added, trade)
        difference = f"{SERIES}/{added.fill_bar_end.isoformat()}: added"

    def changed(*args) -> runs.RunOutput:
        return replace(trade_runner(*args), trades=trades)

    result = runs.replay(
        registry,
        run_repo,
        run_repo / "data",
        original.attempt_id,
        initiator="owner",
        now=lambda: NOW,
        runner=changed,
    )
    assert result.identical is False
    assert result.differences == [difference]

    monkeypatch.chdir(run_repo)
    monkeypatch.setattr(cli, "now", lambda: NOW)
    monkeypatch.setitem(runs.RUNNERS, "event", changed)
    cli_result = CliRunner().invoke(cli.app, ["run", "replay", original.attempt_id])
    assert cli_result.exit_code == 1, cli_result.output
    headline, *differences = cli_result.output.splitlines()
    assert headline.endswith(": differs")
    assert differences == [difference]


def test_duplicate_trade_rolls_back_results(
    registry: Registry, trade_runner: runs.Runner, run_dev_trades: Callable[..., runs.Attempt]
) -> None:
    def duplicate(*args) -> runs.RunOutput:
        output = trade_runner(*args)
        (trade,) = output.trades
        return replace(output, trades=(trade, replace(trade, fill_price=trade.fill_price + 1.0)))

    attempt = run_dev_trades(duplicate)
    assert attempt.status == "error"
    assert attempt.error is not None and "duplicate" in attempt.error.lower()
    assert attempt.metrics == []
    assert attempt.trades == ()
    with registry._connection() as conn:
        assert conn.execute("SELECT status FROM runs").fetchall() == [("error",)]
        assert conn.execute("SELECT * FROM metrics").fetchall() == []
        assert conn.execute("SELECT * FROM trades").fetchall() == []
        assert conn.execute("SELECT * FROM trials").fetchall() == []


def test_trade_reads_order_by_fill_time_then_series(
    registry: Registry, trade_runner: runs.Runner, run_dev_trades: Callable[..., runs.Attempt]
) -> None:
    def out_of_order(*args) -> runs.RunOutput:
        output = trade_runner(*args)
        (trade,) = output.trades
        later = replace(
            trade,
            decision_at=trade.decision_at - timedelta(minutes=1),
            fill_bar_end=trade.fill_bar_end + timedelta(days=1),
        )
        earlier_series = replace(trade, fill_series="BTC.spot.bitstamp")
        return replace(output, trades=(later, trade, earlier_series))

    attempt = run_dev_trades(out_of_order)
    assert attempt.status == "ok", attempt.error
    later, trade, earlier_series = attempt.trades
    stored = RegistryReader(registry, "dev").trades(attempt.attempt_id)
    assert stored.select("fill_bar_end", "fill_series").rows() == [
        (item.fill_bar_end, item.fill_series) for item in (earlier_series, trade, later)
    ]


def test_confirm_trades_use_registry_visibility(
    registry: Registry, run_repo: Path, ready: list[runs.Attempt], trade_runner: runs.Runner
) -> None:
    dev = RegistryReader(registry, "dev")
    live = RegistryReader(registry, "live")

    def check_during_confirm(*args) -> runs.RunOutput:
        if args[2].id == "v2":
            with registry._connection() as conn:
                (([first_id],),) = conn.execute("SELECT attempt_ids FROM holdout_events").fetchall()
            assert dev.trades(first_id).is_empty()
            assert live.trades(first_id).is_empty()
        return trade_runner(*args)

    result = confirm(
        registry,
        run_repo,
        run_repo / "data",
        "F0003",
        "F0003",
        now=lambda: NOW,
        runner=check_during_confirm,
    )
    assert len(result.attempts) == 2
    for attempt in result.attempts:
        assert attempt.status == "ok", attempt.error
        (trade,) = attempt.trades
        assert live.trades(attempt.attempt_id).to_dicts() == [
            {"attempt_id": attempt.attempt_id, **asdict(trade)}
        ]
        assert dev.trades(attempt.attempt_id).is_empty()
