"""Command-line entry point for tt."""

import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import duckdb
import typer

from tt.access import DataAccess, load_holdout_settings
from tt.config import load_config
from tt.data_update import fetch_all
from tt.paths import find_repo_root
from tt.registry import Registry
from tt.registry import confirm as confirmation
from tt.registry.families import FamilyError, lock_family
from tt.registry.runs import replay
from tt.sources.http import HttpClient, redact_error
from tt.store import snapshot

# Tracebacks must never print local variables: they can hold revealed credentials.
app = typer.Typer(pretty_exceptions_show_locals=False)
data = typer.Typer(help="Fetch, build, check and inspect curated data.")
app.add_typer(data, name="data")
families = typer.Typer(help="Manage hypothesis families.")
app.add_typer(families, name="families")
run = typer.Typer(help="Inspect and replay evaluation attempts.")
app.add_typer(run, name="run")


def _show_version(requested: bool) -> None:
    if requested:
        typer.echo(f"tt {version('tt')}")
        raise typer.Exit()


@app.callback()
def _root(
    show_version: Annotated[
        bool, typer.Option("--version", callback=_show_version, is_eager=True)
    ] = False,
) -> None:
    """Personal market analysis tools."""


def make_client(min_interval_s: dict[str, float]) -> HttpClient:
    return HttpClient(min_interval_s=min_interval_s)


def now() -> datetime:
    return datetime.now(UTC)


def _repo_root() -> Path:
    try:
        return find_repo_root(Path.cwd())
    except FileNotFoundError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error


@families.command()
def lock(family_id: str) -> None:
    """Lock a hypothesis family to the exact contents of its YAML file."""
    root = _repo_root()
    try:
        result = lock_family(Registry(root / "data/tt.duckdb"), root, family_id, now())
    except FamilyError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error

    if result.already_locked:
        typer.echo(f"{result.family_id} is already locked (since {result.locked_at.isoformat()})")
    else:
        typer.echo(f"Locked {result.family_id} (sha256 {result.sha256[:12]})")


@app.command("confirm")
def confirm_family(family_id: str) -> None:
    """Run a locked family once on the holdout or finalize an interrupted confirmation."""
    root = _repo_root()
    data_root = root / "data"
    registry = Registry(data_root / "tt.duckdb")
    family = None
    try:
        pending = confirmation.confirmation_pending(registry, family_id)
        if not pending:
            family = confirmation.preflight(registry, root, family_id)
    except confirmation.ConfirmError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error

    if family is None:
        typer.echo(f"Finish the interrupted confirmation for {family_id}?")
    else:
        holdout = load_holdout_settings()
        typer.echo(family.question)
        typer.echo("Variants: " + ", ".join(variant.id for variant in family.variants))
        typer.echo(
            f"This uses the holdout ({holdout.holdout_start} to {holdout.holdout_end}) "
            "for this family once. It cannot be undone."
        )

    try:
        typed = typer.prompt(f"Type {family_id} to confirm", default="", show_default=False)
    except typer.Abort:
        typed = ""
    if typed != family_id:
        typer.echo("Not confirmed.")
        raise typer.Exit(1)

    try:
        result = confirmation.confirm(registry, root, data_root, family_id, typed, now=now)
    except BaseException as error:
        recovery = confirmation.recovery_message(family_id)
        if recovery in getattr(error, "__notes__", ()):
            pending = True
        else:
            try:
                pending = confirmation.confirmation_pending(registry, family_id)
            except Exception:
                # Preserve the original failure if the registry is still unavailable.
                pass
        if pending:
            typer.echo(recovery, err=True)
        if not isinstance(error, Exception):
            raise
        typer.echo(redact_error(str(error)), err=True)
        raise typer.Exit(1) from error

    for attempt in result.attempts:
        typer.echo(f"{attempt.variant_id} {attempt.status}")
        if attempt.error is not None:
            typer.echo(f"  {redact_error(attempt.error)}")
        for metric in attempt.metrics:
            typer.echo(f"  {metric.series} {metric.metric} {metric.value}")

    for variant_id in result.not_run:
        typer.echo(f"{variant_id} not run (confirmation was interrupted)")
    incomplete = bool(result.not_run) or any(attempt.status != "ok" for attempt in result.attempts)
    if result.finished_only or incomplete:
        typer.echo(f"Confirmation for {family_id} is final.")
    if incomplete:
        raise typer.Exit(1)


@run.command("replay")
def replay_run(attempt_id: str) -> None:
    """Run a recorded dev attempt again and compare its metrics and trades."""
    root = _repo_root()
    data_root = root / "data"
    try:
        result = replay(
            Registry(data_root / "tt.duckdb"),
            root,
            data_root,
            attempt_id,
            initiator="owner",
            now=now,
        )
    except Exception as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error

    label = f"Replayed {result.original_id} as {result.attempt.attempt_id}"
    if result.identical:
        attempt = result.attempt
        counts = f"{len(attempt.metrics)} metrics, {len(attempt.trades)} trades"
        typer.echo(f"{label}: identical ({counts})")
    else:
        typer.echo(f"{label}: differs")
        for difference in result.differences:
            typer.echo(difference)
        raise typer.Exit(1)


def _print_cross_check(pair: dict, close_pct: float) -> None:
    share = pair["share_within"]
    formatted_share = "n/a" if share is None else f"{share:.2%}"
    typer.echo(
        f"{pair['left']} vs {pair['right']}: {pair['status']}, "
        f"{pair['n_overlap']} aligned closes, {formatted_share} within {close_pct:.2%}, "
        f"{len(pair['exceptions'])} exceptions"
    )


def _refresh(repo_root: Path, data_root: Path, command: str) -> None:
    try:
        result = snapshot.refresh(repo_root, data_root, now, command=command)
    except Exception as error:
        typer.echo(f"refresh failed: {redact_error(str(error))}")
        typer.echo(f"still using snapshot {snapshot.read_current(data_root) or 'none'}")
        raise typer.Exit(1) from error

    typer.echo(f"published snapshot {result.snapshot_id}")
    close_pct = load_config(repo_root).curation.cross_check_close_pct
    for pair in result.report.cross_checks:
        _print_cross_check(asdict(pair), close_pct)


@data.command()
def update() -> None:
    """Fetch configured series and publish a snapshot."""
    repo_root = _repo_root()
    data_root = repo_root / "data"
    for outcome in fetch_all(repo_root, data_root, load_config(repo_root), make_client, now):
        if not outcome.ok:
            typer.echo(f"fetch failed: {outcome.series_id}: {outcome.error}")
    _refresh(repo_root, data_root, command="update")


@data.command()
def rebuild() -> None:
    """Publish a snapshot from the raw downloads on disk."""
    repo_root = _repo_root()
    _refresh(repo_root, repo_root / "data", command="rebuild")


def _print_last_failure(data_root: Path) -> None:
    # Status exposes the error text but the timestamp is only in the log.
    with duckdb.connect(str(data_root / "tt.duckdb")) as connection:
        failure = connection.execute(
            "SELECT finished_at, error FROM snapshot_log WHERE status = 'error' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
    if failure:
        finished_at, error = failure
        typer.echo(f"last failure: {finished_at.astimezone(UTC).isoformat()} {redact_error(error)}")


@data.command()
def status() -> None:
    """Show the current snapshot and its freshness."""
    repo_root = _repo_root()
    data_root = repo_root / "data"
    state = snapshot.status(data_root, now(), load_config(repo_root).settings.stale_after_hours)
    if not state.current_id:
        typer.echo("no snapshot yet")
        raise typer.Exit(1)

    typer.echo(f"snapshot {state.current_id}")
    published = state.published_at.isoformat() if state.published_at is not None else "unknown"
    typer.echo(f"published {published}")
    if state.age_hours is not None:
        typer.echo(f"age {max(state.age_hours, 0.0):.2f} hours")
    if state.stale:
        typer.echo(f"stale: yes ({'; '.join(state.stale_reasons)})")
    else:
        typer.echo("stale: no")
    if state.last_failure is not None:
        _print_last_failure(data_root)
    if state.failed_series:
        typer.echo(f"fetch failing: {', '.join(state.failed_series)}")


def _echo_single_source_run(series_id: str, run: list[date]) -> None:
    if run:
        typer.echo(f"{series_id} single_source: {run[0]}..{run[-1]} ({len(run)} days)")


def _print_observations(
    access: DataAccess, series_ids: Iterable[str], notes: dict[str, dict[str, object]]
) -> None:
    groups = access.observations().partition_by("series_id", as_dict=True)
    single_source = []
    for series_id in sorted(series_ids):
        rows = groups.get((series_id,))
        if rows is None:
            typer.echo(f"{series_id}: no observations")
            continue
        periods = rows["period_date"]
        early_lag = notes.get(series_id, {}).get("early_lag_days")
        lag = "" if early_lag is None else f", early lag {early_lag} days"
        typer.echo(
            f"{series_id}: {periods.min()}..{periods.max()}, {periods.n_unique()} periods, "
            f"{rows.height} vintages, {rows['estimated'].sum()} estimated{lag}"
        )
        if "single_source" in rows["quality"]:
            single_source.append(series_id)
    for series_id in single_source:
        typer.echo(f"{series_id} single_source (no cross-check)")


@data.command()
def check() -> None:
    """Show the live snapshot's quality and cross-check report."""
    repo_root = _repo_root()
    try:
        access = DataAccess(mode="live", data_root=repo_root / "data")
    except FileNotFoundError as error:
        typer.echo("no snapshot yet")
        raise typer.Exit(1) from error

    config = load_config(repo_root)
    report = access.quality()
    pairs = report["cross_checks"]
    for pair in pairs:
        _print_cross_check(pair, config.curation.cross_check_close_pct)
        for bar_end, left, right, deviation in pair["exceptions"][:20]:
            # Cross-checks pair daily bars; show the candle's own date, not its end.
            day = (datetime.fromisoformat(bar_end) - timedelta(days=1)).date()
            typer.echo(f"  {day} {left} {right} {deviation:.2%}")

    daily = access.bars(timeframe="1d")
    groups = daily.partition_by("series_id", as_dict=True)
    series_ids = dict.fromkeys(
        series_id for instrument in config.instruments.values() for series_id in instrument.series
    )
    series_ids.update(dict.fromkeys(series_id for (series_id,) in groups))
    for series_id in series_ids:
        bars = groups.get((series_id,))
        if bars is None:
            typer.echo(f"{series_id} 1d: no bars")
            continue
        dates = bars["label_date"]
        typer.echo(f"{series_id} 1d: {dates.min()}..{dates.max()}")
        # Runs over the series' own bars, so weekends and holidays do not split a run.
        ordered = bars.sort("label_date")
        run: list[date] = []
        for day, quality in ordered.select("label_date", "quality").iter_rows():
            if quality == "single_source":
                run.append(day)
                continue
            _echo_single_source_run(series_id, run)
            run = []
        _echo_single_source_run(series_id, run)

    _print_observations(access, config.observations, report.get("observations", {}))
    warnings = Counter(
        issue["check"] for issue in report["issues"] if issue["severity"] == "warning"
    )
    if warnings:
        typer.echo("warnings:")
        for name, count in sorted(warnings.items()):
            typer.echo(f"  {name}: {count}")
    else:
        typer.echo("warnings: none")
    if any(pair["status"] == "fail" for pair in pairs):
        raise typer.Exit(1)


@app.command()
def dashboard() -> None:
    """Open the local Streamlit chartbook."""
    root = _repo_root()
    script = Path(__file__).with_name("dashboard") / "app.py"
    typer.echo("Chartbook: open http://localhost:8501 in your browser. Press Ctrl+C to stop.")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(script),
            "--server.address",
            "localhost",
            "--server.port",
            "8501",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=root,
    )
    raise typer.Exit(result.returncode)


def main() -> None:
    app()
