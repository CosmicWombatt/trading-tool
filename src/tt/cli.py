"""Command-line entry point for tt."""

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import duckdb
import polars as pl
import typer

from tt.access import DataAccess
from tt.config import load_config
from tt.data_update import fetch_all
from tt.paths import find_repo_root
from tt.sources.http import HttpClient, redact_error
from tt.store import snapshot

# Tracebacks must never print local variables: they can hold revealed credentials.
app = typer.Typer(pretty_exceptions_show_locals=False)
data = typer.Typer(help="Fetch, build, check and inspect curated data.")
app.add_typer(data, name="data")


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


def _date_ranges(days: list[date]) -> Iterator[tuple[date, date]]:
    remaining = iter(days)
    first = next(remaining, None)
    if first is None:
        return
    last = first
    for day in remaining:
        if day - last != timedelta(days=1):
            yield first, last
            first = day
        last = day
    yield first, last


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
        single_source = bars.filter(pl.col("quality") == "single_source")["label_date"]
        for first, last in _date_ranges(sorted(set(single_source))):
            count = (last - first).days + 1
            typer.echo(f"{series_id} single_source: {first}..{last} ({count} days)")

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


def main() -> None:
    app()
