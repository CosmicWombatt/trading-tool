import re
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copytree
from subprocess import run as run_command
from threading import Event

import polars as pl
import pytest
from registry.conftest import NOW
from typer.testing import CliRunner

from tt import cli
from tt.access import DataAccess, HoldoutError, holdout_gaps
from tt.config import Config
from tt.registry import Registry
from tt.registry import confirm as confirmation
from tt.registry.families import Family, Variant
from tt.registry.runs import RUNNERS, Attempt, Runner, RunOutput, config_hash, execute, git_state
from tt.signals import SIGNALS, Signal, SignalSpec
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA

FAMILY_ID = "F0003"
SERIES = "BTC.spot.test"
EXTRA_BAR = "BTC.spot.coinbase"
EXTRA_OBSERVATION = "US.macro.DGS10"
START = datetime(2022, 1, 1, tzinfo=UTC)
STOP = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
MARKER_PRICE = 123456.78
MARKER_VALUE = 98765.4321


def run_confirm():
    return CliRunner().invoke(cli.app, ["confirm", FAMILY_ID], input=f"{FAMILY_ID}\n")


def assert_unused(registry: Registry) -> None:
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM holdout_events").fetchall() == []
        assert conn.execute("SELECT * FROM runs WHERE mode = 'confirm'").fetchall() == []


def with_extra_input(monkeypatch: pytest.MonkeyPatch, series: str) -> None:
    original = SIGNALS["donalt.range_reclaim@1"]

    class AddedInput:
        def __init__(self, signal: Signal) -> None:
            self.spec: SignalSpec = replace(signal.spec, inputs=[*signal.spec.inputs, series])

        def compute(self, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
            pytest.fail("Coverage checks must not compute signals")

    def build(params: Mapping[object, object], outcome: str, timeframe: str) -> Signal:
        signal = original(params, outcome, timeframe)
        # Only the second variant needs the extra input.
        return AddedInput(signal) if params["min_range_weeks"] == 12 else signal

    monkeypatch.setitem(SIGNALS, "donalt.range_reclaim@1", build)


@pytest.mark.parametrize(
    ("case", "problem"),
    [
        ("missing current", "snapshot"),
        ("missing snapshot", "snapshot"),
        ("unreadable bars", "snapshot"),
        ("before holdout", "BTC.spot.test"),
        ("early end", "2025-12-01"),
        ("late start", "2022-02-01"),
        ("daily gap 11", "2023-06-12"),
        ("daily gap 10", None),
        ("weekly gap 11", None),
        ("stale bar input", EXTRA_BAR),
        ("stale observation", EXTRA_OBSERVATION),
        ("one stale field", "US.macro.DGS10 (second)"),
        ("no observation warmup", EXTRA_OBSERVATION),
        ("observation internal gap", None),
    ],
)
def test_confirm_checks_snapshot_coverage(
    run_repo: Path,
    registry: Registry,
    ready: list[Attempt],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    problem: str | None,
) -> None:
    monkeypatch.chdir(run_repo)
    data_root = run_repo / "data"
    access = DataAccess("live", data_root)
    if case == "missing current":
        (data_root / "curated/CURRENT").unlink()
    elif case == "missing snapshot":
        snapshot.publish(data_root, "S-missing")
    else:
        target = data_root / "curated/snapshots/S-candidate"
        target.mkdir()
        (target / "quality.json").write_text("{}")
        bars = access.bars().with_columns(close=pl.lit(MARKER_PRICE))
        daily = pl.col("timeframe") == "1d"
        start = pl.col("bar_start")
        end = pl.col("bar_end")
        if case == "before holdout":
            bars = bars.filter(end <= START)
        elif case == "early end":
            bars = bars.filter(~daily | (end <= datetime(2025, 12, 1, tzinfo=UTC)))
        elif case == "late start":
            bars = bars.filter(~daily | (start >= datetime(2022, 2, 1, tzinfo=UTC)))
        elif case.startswith("daily gap"):
            left = datetime(2023, 6, 1, tzinfo=UTC)
            right = left + int(case.split()[-1]) * DAY
            bars = bars.filter(~(daily & start.is_between(left, right, closed="left")))
        elif case == "weekly gap 11":
            missing = datetime(2023, 6, 5, tzinfo=UTC)
            bars = bars.filter(daily | (start != missing)).with_columns(
                bar_end=pl.when(~daily & (end == missing)).then(end - 4 * DAY).otherwise(end)
            )
        elif case == "stale bar input":
            with_extra_input(monkeypatch, EXTRA_BAR)
            extra = bars.filter((~daily) & (end <= START)).with_columns(series_id=pl.lit(EXTRA_BAR))
            bars = pl.concat([bars, extra])
        if case == "unreadable bars":
            (target / "bars.parquet").write_text(f"invalid parquet {MARKER_PRICE}")
        else:
            bars.write_parquet(target / "bars.parquet")
        observations = access.observations().with_columns(
            series_id=pl.lit(EXTRA_OBSERVATION), value=pl.lit(MARKER_VALUE)
        )
        if case in {
            "stale observation",
            "one stale field",
            "observation internal gap",
            "no observation warmup",
        }:
            with_extra_input(monkeypatch, EXTRA_OBSERVATION)
            if case == "stale observation":
                observations = observations.filter(pl.col("available_at") < STOP - 30 * DAY)
            elif case == "one stale field":
                second = observations.with_columns(field=pl.lit("second"))
                stopped = second.filter(pl.col("available_at") < STOP - 30 * DAY)
                observations = pl.concat([observations, stopped])
            elif case == "no observation warmup":
                observations = observations.filter(pl.col("available_at") >= START)
        observations.write_parquet(target / "observations.parquet")
        snapshot.publish(data_root, "S-candidate")

    if problem is None:
        assert confirmation.preflight(registry, run_repo, FAMILY_ID).id == FAMILY_ID
    else:
        with pytest.raises(confirmation.ConfirmError, match=re.escape(problem)):
            confirmation.preflight(registry, run_repo, FAMILY_ID)
        output = run_confirm()
        assert output.exit_code == 1, output.output
        assert problem in output.output
        assert "holdout was not used" in output.output.lower()
        assert "Type F0003 to confirm" not in output.output
        assert str(MARKER_PRICE) not in output.output and str(MARKER_VALUE) not in output.output
    assert_unused(registry)


def test_confirm_rechecks_the_snapshot_after_the_prompt(
    run_repo: Path,
    registry: Registry,
    ready: list[Attempt],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(run_repo)
    original = cli.typer.prompt

    def change_snapshot(*args, **kwargs):
        snapshot.publish(run_repo / "data", "S1")
        return original(*args, **kwargs)

    monkeypatch.setattr(cli.typer, "prompt", change_snapshot)
    result = run_confirm()
    assert result.exit_code == 1, result.output
    assert "Type F0003 to confirm" in result.output
    assert "holdout was not used" in result.output.lower()
    assert_unused(registry)


def prepare_publication(data_root: Path) -> Callable[[], None]:
    current = snapshot.read_current(data_root)
    assert current is not None
    path = data_root / "curated/snapshots"
    copytree(path / current, path / "S-update")
    return lambda: snapshot.publish(data_root, "S-update")


@pytest.mark.parametrize("mode", ["dev", "confirm"])
def test_publication_waits_through_the_last_variant(
    run_repo: Path,
    registry: Registry,
    ready: list[Attempt],
    count_runner: Runner,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    monkeypatch.chdir(run_repo)
    data_root = run_repo / "data"
    publish = prepare_publication(data_root)
    current = snapshot.read_current(data_root)
    trying, published = Event(), Event()
    used = []

    def update() -> None:
        trying.set()
        publish()
        published.set()

    with ThreadPoolExecutor(max_workers=1) as pool:

        def observed(access, family, variant, *rest) -> RunOutput:
            if variant.id == "v1":
                pool.submit(update)
                assert trying.wait(3)
            assert not published.wait(0.25)
            used.append((variant.id, access.snapshot_id))
            return count_runner(access, family, variant, *rest)

        monkeypatch.setitem(RUNNERS, "event", observed)
        if mode == "confirm":
            result = run_confirm()
        else:
            result = CliRunner().invoke(cli.app, ["dev", "run", FAMILY_ID])
        assert result.exit_code == 0, result.output
        assert published.wait(3)
    assert used == [("v1", current), ("v2", current)]
    assert snapshot.read_current(data_root) == "S-update"


@pytest.mark.parametrize("change", ["untracked file", "settings", "family"])
def test_confirm_keeps_clean_git_and_config_across_variants(
    run_repo: Path,
    registry: Registry,
    ready: list[Attempt],
    count_runner: Runner,
    monkeypatch: pytest.MonkeyPatch,
    family_file: Path,
    change: str,
) -> None:
    monkeypatch.chdir(run_repo)
    original_hash = config_hash(run_repo)
    original_commit, dirty = git_state(run_repo)
    assert not dirty
    used = []

    def edit(
        access: DataAccess,
        family: Family,
        variant: Variant,
        config: Config,
        start: date,
        end: date,
        seed: int,
    ) -> RunOutput:
        used.append((variant.id, config.settings.seed, seed))
        if variant.id == "v1":
            if change == "untracked file":
                (run_repo / "untracked").touch()
            elif change == "settings":
                settings = run_repo / "config/settings.yaml"
                settings.write_text(settings.read_text().replace("seed: 20261209", "seed: 42"))
            else:
                family_file.write_text(family_file.read_text() + "\n# edit while running\n")
        return count_runner(access, family, variant, config, start, end, seed)

    monkeypatch.setitem(RUNNERS, "event", edit)
    result = run_confirm()
    assert result.exit_code == 0, result.output
    assert result.output.count("Verdict: insufficient evidence") == 2
    assert used == [("v1", 20261209, 20261209), ("v2", 20261209, 20261209)]
    with registry._connection() as conn:
        assert (
            conn.execute(
                "SELECT git_commit, git_dirty, config_hash, seed FROM runs "
                "WHERE mode = 'confirm' ORDER BY variant_id"
            ).fetchall()
            == [(original_commit, False, original_hash, 20261209)] * 2
        )


def test_dev_cannot_use_confirm_pinned_state(
    run_repo: Path,
    registry: Registry,
    ready: list[Attempt],
) -> None:
    grant = confirmation._open_holdout(
        registry, run_repo, FAMILY_ID, FAMILY_ID, initiator="owner", now=lambda: NOW
    )
    assert grant._inputs is not None
    (run_repo / "untracked").touch()
    with pytest.raises(ValueError, match="only accepted in confirm mode"):
        execute(
            registry,
            run_repo,
            run_repo / "data",
            FAMILY_ID,
            "v1",
            "dev",
            date(2021, 12, 30),
            date(2021, 12, 31),
            initiator="owner",
            now=lambda: NOW,
            grant=grant,
        )
    with registry._connection() as conn:
        assert conn.execute("SELECT count(*) FROM runs").fetchone() == (2,)


@pytest.mark.parametrize("step", ["update", "commit"])
def test_confirm_finalization_rolls_back_and_recovers(
    run_repo: Path,
    registry: Registry,
    ready: list[Attempt],
    monkeypatch: pytest.MonkeyPatch,
    step: str,
) -> None:
    monkeypatch.chdir(run_repo)
    original = Registry._connection

    @contextmanager
    def with_failure(self: Registry) -> Iterator:
        with original(self) as conn:

            class Interrupted:
                updating = False

                def __getattr__(self, key: str):
                    return getattr(conn, key)

                def execute(self, query: str, *args, **kwargs):
                    if query.startswith("UPDATE families SET confirmed_at"):
                        self.updating = True
                        assert conn.execute(
                            "SELECT count(*) FROM verdicts WHERE stage = 'confirm'"
                        ).fetchone() == (2,)
                        if step == "update":
                            raise RuntimeError("failed to update confirmation")
                    return conn.execute(query, *args, **kwargs)

                def commit(self) -> None:
                    if self.updating and step == "commit":
                        raise RuntimeError("failed to commit confirmation")
                    conn.commit()

            yield Interrupted()

    with monkeypatch.context() as patch:
        patch.setattr(Registry, "_connection", with_failure)
        result = run_confirm()
    assert result.exit_code == 1, result.output
    assert f"failed to {step} confirmation" in result.output
    assert "again to finalise" in result.output
    assert result.output.count("the verdict write failed") == 2
    assert confirmation.confirmation_pending(registry, FAMILY_ID)
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM verdicts WHERE stage = 'confirm'").fetchall() == []
        saved = conn.execute(
            "SELECT * FROM runs WHERE mode = 'confirm' ORDER BY variant_id"
        ).fetchall()
    assert len(saved) == 2

    result = run_confirm()
    assert result.exit_code == 0, result.output
    assert not confirmation.confirmation_pending(registry, FAMILY_ID)
    with registry._connection() as conn:
        assert conn.execute("SELECT count(*) FROM verdicts WHERE stage = 'confirm'").fetchone() == (
            2,
        )
        assert (
            conn.execute("SELECT * FROM runs WHERE mode = 'confirm' ORDER BY variant_id").fetchall()
            == saved
        )


def coverage(
    root: Path,
    bars: list[tuple[str, datetime, datetime]],
    releases: list[datetime],
    timeframe: str,
) -> list[str]:
    path = root / "curated/snapshots/S"
    path.mkdir(parents=True, exist_ok=True)
    (path / "quality.json").write_text("{}")
    bar_rows = [
        {**dict.fromkeys(BARS_SCHEMA.names()), "series_id": "X", "timeframe": name}
        | {"bar_start": first, "bar_end": last, "available_at": last}
        for name, first, last in bars
    ]
    observation_rows = [
        {**dict.fromkeys(OBSERVATIONS_SCHEMA.names()), "series_id": "O", "field": "value"}
        | {"available_at": time}
        for time in releases
    ]
    pl.DataFrame(bar_rows, schema=BARS_SCHEMA).write_parquet(path / "bars.parquet")
    pl.DataFrame(observation_rows, schema=OBSERVATIONS_SCHEMA).write_parquet(
        path / "observations.parquet"
    )
    return holdout_gaps(root, "S", [("X", timeframe)] if bars else [], ["O"] if releases else [])


@pytest.mark.parametrize(("timeframe", "days"), [("1d", 10), ("1w", 14), ("1M", 45)])
def test_bar_coverage_limits(tmp_path: Path, timeframe: str, days: int) -> None:
    limit, late = days * DAY, days * DAY + timedelta(microseconds=1)
    middle = START + 400 * DAY

    def gaps(*spans: tuple[datetime, datetime]) -> int:
        return len(coverage(tmp_path, [(timeframe, *span) for span in spans], [], timeframe))

    assert gaps((START + limit, middle), (middle + limit, STOP - limit)) == 0
    assert gaps((START + late, STOP)) == 1
    assert gaps((START, STOP - late)) == 1
    assert gaps((START, middle), (middle + late, STOP)) == 1
    # A bar that runs past the end of the holdout is not complete within it.
    assert gaps((START, STOP - late), (STOP - late, STOP + DAY)) == 1


@pytest.mark.parametrize(("spacing", "allowed"), [(1, 10), (30, 90)])
def test_observation_age_allows_the_usual_spacing(
    tmp_path: Path, spacing: int, allowed: int
) -> None:
    last = STOP - allowed * DAY
    releases = [last - i * spacing * DAY for i in range(1600 // spacing)][::-1]
    assert coverage(tmp_path, [], releases, "1d") == []
    older = [time - timedelta(seconds=1) for time in releases]
    assert len(coverage(tmp_path, [], older, "1d")) == 1


def test_confirm_checks_the_family_timeframe(
    run_repo: Path, registry: Registry, ready: list[Attempt], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(run_repo)
    checked = []
    original = confirmation.holdout_gaps

    def record(root: Path, snapshot_id: str, bars, observations) -> list[str]:
        checked.extend(bars)
        return original(root, snapshot_id, bars, observations)

    monkeypatch.setattr(confirmation, "holdout_gaps", record)
    # The signal's own inputs must not be what puts the family timeframe on the list.
    monkeypatch.setattr(confirmation, "check_runner", lambda *_: [])
    confirmation.preflight(registry, run_repo, FAMILY_ID)
    assert set(checked) == {(SERIES, "1d"), (SERIES, "1w")}


def test_grant_is_bound_to_everything_it_pins(
    run_repo: Path, registry: Registry, ready: list[Attempt]
) -> None:
    data_root = run_repo / "data"
    grant = confirmation._open_holdout(
        registry, run_repo, FAMILY_ID, FAMILY_ID, initiator="owner", now=lambda: NOW
    )
    pinned = grant._inputs
    assert pinned is not None
    assert DataAccess("confirm", data_root, grant=grant).snapshot_id == pinned.snapshot_id
    free = replace(pinned.config.settings, costs_bps={})
    for changed in (
        replace(pinned, config=replace(pinned.config, settings=free)),
        replace(pinned, family=replace(pinned.family, variants=pinned.family.variants[:1])),
        replace(pinned, family_sha256="0" * 64),
    ):
        with pytest.raises(HoldoutError, match="grant"):
            DataAccess("confirm", data_root, grant=replace(grant, _inputs=changed))
    with pytest.raises(HoldoutError, match="snapshot"):
        DataAccess("confirm", data_root, "S-other", grant=grant)


def test_confirm_refuses_code_committed_while_the_prompt_is_open(
    run_repo: Path,
    registry: Registry,
    ready: list[Attempt],
    dev_attempt: Callable[..., Attempt],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(run_repo)

    def commit_then_answer(*args: object, **kwargs: object) -> str:
        run_command(["git", "commit", "-q", "--allow-empty", "-m", "B"], cwd=run_repo, check=True)
        assert [dev_attempt(variant).status for variant in ("v1", "v2")] == ["ok", "ok"]
        return FAMILY_ID

    monkeypatch.setattr(cli.typer, "prompt", commit_then_answer)
    result = run_confirm()
    assert result.exit_code == 1
    assert "changed while waiting" in result.output
    assert_unused(registry)
