"""Command-line entry point for tt."""

import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import duckdb
import typer

from tt.access import DataAccess, load_holdout_settings
from tt.alerts import ntfy, record, rules
from tt.chartbook.resolve import resolve_scenarios
from tt.chartbook.scenarios import ScenarioStore
from tt.config import load_config, load_secrets
from tt.daily import run_daily
from tt.data_update import fetch_all
from tt.paths import find_repo_root
from tt.registry import Registry
from tt.registry import confirm as confirmation
from tt.registry.families import Family, FamilyError, check_family, lock_family
from tt.registry.runs import (
    Attempt,
    Metric,
    Verdict,
    check_runner,
    dev_start,
    execute,
    git_state,
    replay,
)
from tt.registry.verdicts import write_dev_verdicts
from tt.report.weekly import write_weekly
from tt.setup import run_setup
from tt.sources.http import HttpClient, redact_error
from tt.store import snapshot
from tt.validate.deflated import deflated_sharpe

# Tracebacks must never print local variables: they can hold revealed credentials.
app = typer.Typer(pretty_exceptions_show_locals=False)
data = typer.Typer(help="Fetch, build, check and inspect curated data.")
app.add_typer(data, name="data")
families = typer.Typer(help="Manage hypothesis families.")
app.add_typer(families, name="families")
run = typer.Typer(help="Inspect and replay evaluation attempts.")
app.add_typer(run, name="run")
dev = typer.Typer(help="Run hypothesis families on development data.")
app.add_typer(dev, name="dev")
scenarios = typer.Typer(help="Manage saved chart scenarios.")
app.add_typer(scenarios, name="scenarios")
alerts = typer.Typer(help="Record forward signals and send phone alerts.")
app.add_typer(alerts, name="alerts")
report = typer.Typer(help="Write market monitoring reports.")
app.add_typer(report, name="report")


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


def make_client(
    min_interval_s: dict[str, float], sleep: Callable[[float], None] = time.sleep
) -> HttpClient:
    return HttpClient(min_interval_s=min_interval_s, sleep=sleep)


def _announced_sleep(seconds: float) -> None:
    if seconds >= 2:  # shorter waits would only clutter the output
        typer.echo(f"  waiting {seconds:.0f} seconds before the next request")
    time.sleep(seconds)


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


class Initiator(StrEnum):
    owner = "owner"
    codex = "codex"
    ai = "ai"


def _number(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.6g}"


def _deflated_sharpe_text(verdict: Verdict | None, metrics: dict[str, Metric]) -> str:
    if verdict is None:
        return "unavailable without a verdict"
    if verdict.deflated_sharpe is not None:
        return _number(verdict.deflated_sharpe)
    if "sharpe_daily" not in metrics:
        return "unavailable because the daily Sharpe is undefined"
    required = ("sharpe_daily", "return_days", "return_skewness", "return_kurtosis")
    if not all(name in metrics for name in required):
        return "unavailable because the return statistics are incomplete"
    sharpe, days, skewness, kurtosis = (metrics[name].value for name in required)
    if deflated_sharpe(sharpe, 0.0, days, skewness, kurtosis) is None:
        return "unavailable because the return statistics give no Sharpe variance estimate"
    return (
        "unavailable because the spread could not be estimated. "
        "This needs at least two trials with defined daily Sharpe ratios when there are several."
    )


def _print_attempts(
    family: Family,
    attempts: Iterable[Attempt],
    verdicts: Iterable[Verdict],
    *,
    missing_reason: str = "the verdict write failed",
) -> bool:
    by_attempt = {verdict.attempt_id: verdict for verdict in verdicts}
    minimum = int(family.evidence_required["min_independent_events"])
    missing_verdict = False
    for attempt in attempts:
        typer.echo(f"{attempt.variant_id} {attempt.status} (attempt {attempt.attempt_id})")
        verdict = by_attempt.get(attempt.attempt_id)
        label = verdict.verdict.replace("_", " ") if verdict else "unavailable"
        if attempt.status == "ok" and verdict is None:
            missing_verdict = True
            reason = (
                "the run was recorded from a dirty working tree"
                if attempt.git_dirty
                else missing_reason
            )
            label += f" ({reason})"
        typer.echo(f"  Verdict: {label}")
        if attempt.error is not None:
            typer.echo(f"  {redact_error(attempt.error)}")
            continue

        metrics = {metric.metric: metric for metric in attempt.metrics}
        effect = metrics.get("effect")
        interval = "unavailable"
        if effect is not None and effect.ci_low is not None and effect.ci_high is not None:
            interval = f"[{_number(effect.ci_low)}, {_number(effect.ci_high)}]"
        typer.echo(f"  Effect {_number(effect.value if effect else None)}, 95% interval {interval}")
        p = metrics.get("p_value")
        correction = "q unavailable"
        if verdict is not None:
            n_tests = verdict.n_tests
            tests = "test" if n_tests == 1 else "tests"
            correction = f"q {_number(verdict.q_value)} (corrected for {n_tests} {tests})"
        typer.echo(f"  p {_number(p.value if p else None)}, {correction}")
        count = metrics.get("n_independent")
        typer.echo(f"  Independent cases {int(count.value) if count else 0}, minimum {minimum}")
        drops = ", ".join(
            f"{name.removeprefix('cases_').replace('_', ' ')} {int(metric.value)}"
            for name, metric in metrics.items()
            if name.startswith("cases_") and name != "cases_used"
        )
        typer.echo(f"  Dropped cases: {drops or 'none'}")
        if family.claim_type == "strategy":
            typer.echo(f"  Deflated Sharpe: {_deflated_sharpe_text(verdict, metrics)}")
    return missing_verdict


@dev.command("run")
def dev_run(
    family_id: str,
    initiator: Annotated[Initiator, typer.Option()] = Initiator.owner,
) -> None:
    """Evaluate all registered variants and write development verdicts."""
    root = _repo_root()
    data_root = root / "data"
    try:
        registry = Registry(data_root / "tt.duckdb")
        family, _, _ = check_family(registry, root, family_id)
        check_runner(family, load_config(root))
        _, dirty_at_start = git_state(root)
        attempts = []
        failed = False
        # Keep CURRENT stable while execute checks that every attempt uses the live snapshot.
        with snapshot._snapshot_lock(data_root):
            access = DataAccess("dev", data_root)
            start = dev_start(access, family)
            end = access.holdout[0].date() - timedelta(days=1)
            for variant in family.variants:
                try:
                    attempt = execute(
                        registry,
                        root,
                        data_root,
                        family.id,
                        variant.id,
                        "dev",
                        start,
                        end,
                        initiator=initiator.value,
                        now=now,
                        snapshot_id=access.snapshot_id,
                    )
                except Exception as error:
                    typer.echo(
                        f"{variant.id} error recording the attempt: {redact_error(str(error))}",
                        err=True,
                    )
                    failed = True
                else:
                    attempts.append(attempt)
                    failed |= attempt.status != "ok"
    except Exception as error:
        typer.echo(redact_error(str(error)), err=True)
        raise typer.Exit(1) from error

    verdicts = []
    successful = [attempt.attempt_id for attempt in attempts if attempt.status == "ok"]
    missing_reason = "the verdict write failed"
    try:
        if dirty_at_start:
            missing_reason = "the working tree was dirty at the start of the batch"
            typer.echo(
                "No verdicts were written because the working tree was dirty at the start.",
                err=True,
            )
        elif git_state(root)[1]:
            missing_reason = "the working tree was dirty at the end of the batch"
            typer.echo("No verdicts were written because the working tree is dirty.", err=True)
        elif not successful:
            typer.echo("No verdicts were written because no variant succeeded.", err=True)
        else:
            verdicts = write_dev_verdicts(registry, root, family.id, successful, now)
            if not verdicts:
                typer.echo("No verdicts were written because no run was eligible.", err=True)
    except Exception as error:
        typer.echo(f"No verdicts were written: {redact_error(str(error))}", err=True)

    missing = _print_attempts(family, attempts, verdicts, missing_reason=missing_reason)
    if failed or missing or not verdicts:
        raise typer.Exit(1)


@app.command("confirm")
def confirm_family(family_id: str) -> None:
    """Run a locked family once on the holdout or finalize an interrupted confirmation."""
    root = _repo_root()
    data_root = root / "data"
    registry = Registry(data_root / "tt.duckdb")
    family = None
    commit = None
    try:
        pending = confirmation.confirmation_pending(registry, family_id)
        if not pending:
            commit, _ = git_state(root)
            family = confirmation.preflight(registry, root, family_id)
    except Exception as error:
        typer.echo(redact_error(str(error)), err=True)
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
        result = confirmation.confirm(
            registry, root, data_root, family_id, typed, now=now, expected_commit=commit
        )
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
        if isinstance(error, confirmation.ConfirmFinalizationError):
            _print_attempts(error.family, error.attempts, [])
        typer.echo(redact_error(str(error)), err=True)
        raise typer.Exit(1) from error

    missing = _print_attempts(result.family, result.attempts, result.verdicts)

    for variant_id in result.not_run:
        typer.echo(f"{variant_id} not run (confirmation was interrupted)")
    incomplete = bool(result.not_run) or any(attempt.status != "ok" for attempt in result.attempts)
    typer.echo(f"Confirmation for {family_id} is final.")
    if incomplete or missing:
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
        typer.echo(redact_error(str(error)), err=True)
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
def update(
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show each step as it happens.")
    ] = False,
) -> None:
    """Fetch configured series and publish a snapshot."""
    repo_root = _repo_root()
    data_root = repo_root / "data"
    config = load_config(repo_root)
    if verbose:
        client_factory = partial(make_client, sleep=_announced_sleep)
        outcomes = fetch_all(repo_root, data_root, config, client_factory, now, typer.echo)
    else:
        outcomes = fetch_all(repo_root, data_root, config, make_client, now)
    for outcome in outcomes:
        if not outcome.ok:
            typer.echo(f"fetch failed: {outcome.series_id}: {outcome.error}")
    if verbose:
        typer.echo("building, checking and publishing the snapshot")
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


@alerts.command("check")
def alerts_check() -> None:
    """Update the forward record and send any due alerts."""
    root = _repo_root()
    data_root = root / "data"
    topic = load_secrets(root).ntfy_topic
    try:
        results = rules.check_alerts(
            Registry(data_root / "tt.duckdb"), root, data_root, load_config(root), now, topic
        )
    except record.DirtyTreeError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None
    except duckdb.Error as error:
        typer.echo(f"Could not check alerts ({type(error).__name__})", err=True)
        raise typer.Exit(1) from None

    if not results:
        typer.echo("No locked families, so nothing to record.")
    for result in results:
        forward = result.forward
        detail = f" ({' '.join(forward.detail.splitlines())})" if forward.detail else ""
        typer.echo(
            f"{forward.family_id}/{forward.variant_id} recorded {forward.n_recorded}, "
            f"{forward.status}{detail}, alert {result.delivery}"
        )
    if any(result.failed for result in results):
        raise typer.Exit(1)


@alerts.command("test")
def alerts_test() -> None:
    """Send one fixed test notification."""
    topic = load_secrets(_repo_root()).ntfy_topic
    if topic is None:
        typer.echo(rules.MISSING_TOPIC, err=True)
        raise typer.Exit(1)
    try:
        ntfy.send(topic, "Trading Tool", "Trading Tool test alert")
    except ntfy.NtfyError as error:
        outcome = "failed" if error.certain else "delivery is unconfirmed"
        typer.echo(f"Test alert {outcome} ({error})", err=True)
        raise typer.Exit(1) from None
    typer.echo("Test alert sent")


@report.callback()
def _reports() -> None:
    """Write market monitoring reports."""


@report.command()
def weekly() -> None:
    """Write a Markdown report for the last complete UTC week."""
    _weekly(_repo_root())


def _weekly(root: Path, week_as_of: datetime | None = None) -> None:
    typer.echo(write_weekly(root, load_config(root), now(), week_as_of=week_as_of))


@scenarios.command()
def resolve() -> None:
    """Resolve open branches using the current live snapshot."""
    run_at = now()
    root = _repo_root()
    data_root = root / "data"
    try:
        access = DataAccess("live", data_root, snapshot.read_current(data_root) or None)
    except FileNotFoundError as error:
        typer.echo("No snapshot. Run tt data update.")
        raise typer.Exit(1) from error

    config = load_config(root)
    store = ScenarioStore(
        data_root / "tt.duckdb", config.settings.holdout_start, config.settings.holdout_end
    )
    try:
        for line in resolve_scenarios(store, access, config, run_at):
            typer.echo(line)
    except duckdb.IOException as error:
        typer.echo(
            "Could not use data/tt.duckdb. Another command may be using it; run this again. "
            f"Results shown above are saved. ({error})"
        )
        raise typer.Exit(1) from error


@app.command()
def daily() -> None:
    """Update data, resolve scenarios, check alerts and rewrite the weekly report."""
    root = _repo_root()
    try:
        code = run_daily(root, now, update, resolve, alerts_check, partial(_weekly, root))
    except OSError as error:
        typer.echo(f"Could not log the daily run ({type(error).__name__}).", err=True)
        raise typer.Exit(1) from None
    raise typer.Exit(code)


@app.command()
def setup() -> None:
    """Check prerequisites and print the Windows Task Scheduler command."""
    raise typer.Exit(run_setup(_repo_root(), now()))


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
