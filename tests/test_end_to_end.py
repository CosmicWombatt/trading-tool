"""Exercise the real validation runners through the registry CLI."""

import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copytree, ignore_patterns
from typing import Literal

import polars as pl
import pytest
import yaml
from typer.testing import CliRunner, Result

from tt import cli
from tt.access import DataAccess
from tt.detect import DETECTORS
from tt.registry import Registry
from tt.registry import confirm as confirmation
from tt.registry.families import Family, Variant
from tt.registry.reads import RegistryReader
from tt.registry.runs import config_hash
from tt.signals import SIGNALS, Signal, SignalSpec
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA

SERIES = "BTC.spot.bitstamp"
FIRST = date(2013, 1, 1)
HOLDOUT = date(2022, 1, 1)
END = date(2026, 1, 1)
DAY = timedelta(days=1)
CLAIMS = ("event", "timing_window", "state_filter", "strategy")
KINDS: dict[str, Literal["event", "window", "state", "score"]] = {
    "event": "event",
    "timing_window": "window",
    "state_filter": "state",
    "strategy": "score",
}


class FixtureSignal:
    def __init__(self, spec: SignalSpec) -> None:
        self.spec = spec

    def compute(self, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        close = pl.col("close")
        step = int(self.spec.params["step"])
        bar = pl.col("label_date").dt.ordinal_day()
        if self.spec.kind == "event":
            return data[SERIES].select("available_at", value=bar % step == 0)
        if self.spec.kind == "window":
            return data[SERIES].select(
                "available_at", value=bar % step == 0, window_from=pl.lit(1), window_to=pl.lit(2)
            )
        if self.spec.kind == "score":
            return data[SERIES].select(
                "available_at", value=((bar // step) % 2 == 0).cast(pl.Float64) * 0.5
            )
        return data[SERIES].select("available_at", value=close > close.rolling_mean(step))


def _detect_turns(bars: pl.DataFrame, direction: str) -> pl.DataFrame:
    assert direction == "low"
    return bars.filter(pl.col("label_date").dt.ordinal_day() % 11 == 0).select(
        "bar_end", pl.col("available_at").alias("confirmed_at")
    )


def make_family(claim: str, family_id: str = "F0001") -> Family:
    kind, options, comparator = {
        "event": ("forward_return", {"direction": "up", "max_bars": 2}, "matched_random_events"),
        "timing_window": (
            "turn_in_window",
            {
                "direction": "low",
                "detector": "test.turns@1",
                "span": {"from_bars": 1, "to_bars": 4},
                "confirm_within_bars": 1,
            },
            "same_window_other_dates",
        ),
        "state_filter": (
            "forward_return",
            {"direction": "higher", "max_bars": 2},
            "complement_state",
        ),
        "strategy": ("drawdown_difference", {}, "buy_and_hold"),
        "scenario_record": ("target_before_invalidation", {}, "matched_random_starts"),
    }[claim]
    comparator_options: dict[object, object] = {"kind": comparator, "draws": 1000}
    if claim in ("event", "scenario_record"):
        comparator_options["match_on"] = ["trend_state", "vol_tercile"]
    return Family(
        family_id,
        f"Test {claim}",
        claim,
        "BTC",
        "1d",
        f"test.{claim}@1",
        (Variant("v1", {"step": 20}), Variant("v2", {"step": 29})),
        {"kind": kind, "series": SERIES, **options},
        comparator_options,
        0.02,
        {"q_value_max": 0.1, "effect_ci_excludes": 0, "min_independent_events": 20},
        date(2026, 1, 1),
    )


def register(monkeypatch: pytest.MonkeyPatch, claim: str) -> None:
    def build(params: Mapping[object, object], series: str, timeframe: str) -> Signal:
        return FixtureSignal(
            SignalSpec(
                f"test.{claim}",
                "1",
                [series],
                timeframe,
                dict(params),
                KINDS[claim],
                source_note="Synthetic fixture",
                price_link="recompute" if claim == "state_filter" else "linked",
            )
        )

    monkeypatch.setitem(SIGNALS, f"test.{claim}@1", build)
    if claim == "timing_window":
        monkeypatch.setitem(DETECTORS, "test.turns@1", _detect_turns)


def publish_bars(
    data_root: Path, snapshot_id: str, first: date, end: date, price_shift: float = 0.0
) -> None:
    target = data_root / "curated/snapshots" / snapshot_id
    target.mkdir(parents=True)
    (target / "quality.json").write_text("{}")
    records = []
    for i in range((end - first).days):
        label = first + i * DAY
        start = datetime.combine(label, datetime.min.time(), tzinfo=UTC)
        bar_end = start + DAY
        close = 100 + i * 0.014 + ((i * 37) % 127) / 7 + ((i * 13) % 37) / 19
        if label >= HOLDOUT:
            close += price_shift * (1 + i % 11)
        records.append(
            {
                "series_id": SERIES,
                "timeframe": "1d",
                "bar_start": start,
                "bar_end": bar_end,
                "label_date": label,
                "available_at": bar_end + timedelta(minutes=5),
                "open": close,
                "high": close + 0.25,
                "low": close - 0.25,
                "close": close,
                "volume": 1.0,
                "quality": "ok",
            }
        )
    pl.DataFrame(records, schema=BARS_SCHEMA).write_parquet(target / "bars.parquet")
    snapshot.publish(data_root, snapshot_id)


def commit(root: Path) -> None:
    for args in (["add", "config"], ["-c", "commit.gpgsign=false", "commit", "-m", "Fixture"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def invoke(*args: str, typed: str | None = None) -> Result:
    return CliRunner().invoke(cli.app, list(args), input=typed)


@pytest.fixture
def evaluation_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Sequence[str]], tuple[Path, Registry]]:
    def prepare(claims: Sequence[str]) -> tuple[Path, Registry]:
        root = tmp_path
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            monkeypatch.delenv(key, raising=False)
        for args in (
            ["init"],
            ["config", "user.name", "Tests"],
            ["config", "user.email", "test@example.invalid"],
        ):
            subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
        (root / ".git/info/exclude").write_text("/data/\n")
        copytree(
            Path(__file__).parents[1] / "config",
            root / "config",
            ignore=ignore_patterns("families"),
        )
        (root / "config/families").mkdir(exist_ok=True)
        for i, claim in enumerate(claims, 1):
            family = make_family(claim, f"F{i:04d}")
            raw = {key: value for key, value in asdict(family).items() if value is not None}
            (root / f"config/families/{family.id}-test.yaml").write_text(yaml.safe_dump(raw))
            if claim != "scenario_record":
                register(monkeypatch, claim)
        if "strategy" in claims:
            settings = root / "config/settings.yaml"
            settings.write_text(settings.read_text().replace(f"{SERIES}: 25", f"{SERIES}: 17"))
        commit(root)
        publish_bars(root / "data", "S1", FIRST, END)
        monkeypatch.chdir(root)
        return root, Registry(root / "data/tt.duckdb")

    return prepare


def test_dev_runs_replay_and_ignore_changed_holdout(evaluation_repo) -> None:
    root, registry = evaluation_repo(CLAIMS)
    reader = RegistryReader(registry, "dev")
    families = [f"F{i:04d}" for i in range(1, 5)]
    # Finish with event claims so their verdicts use all four families' trials.
    for family in [*families[1:], families[0]]:
        result = invoke("dev", "run", family)
        assert result.exit_code == 0, (result.output, result.exception)
        assert "minimum 20" in result.output
        assert "Dropped cases" in result.output
        if family == families[3]:
            assert "Deflated Sharpe" in result.output
    runs = reader.runs().sort("family_id", "variant_id")
    assert runs.height == 8
    assert runs["status"].to_list() == ["ok"] * 8
    assert runs["start"].to_list() == [FIRST] * 8
    assert runs["snapshot_id"].to_list() == ["S1"] * 8
    assert runs["config_hash"].to_list() == [config_hash(root)] * 8
    for attempt in runs.filter(family_id="F0004")["attempt_id"]:
        assert reader.trades(attempt)["cost_bps"].unique().to_list() == [17.0]
    assert reader.trials().height == 8
    assert reader.verdicts().height == 8
    # Per-comparator metric counts including the stored case counts and details.
    metrics = {
        (family, variant): reader.metrics(attempt).drop("attempt_id").sort("metric")
        for family, variant, attempt in runs.select(
            "family_id", "variant_id", "attempt_id"
        ).iter_rows()
    }
    assert {key: frame.height for key, frame in metrics.items()} == {
        (family, variant): count
        for family, count in zip(families, (11, 12, 16, 20), strict=True)
        for variant in ("v1", "v2")
    }
    assert all(
        {"effect", "p_value", "n_independent"} <= set(frame["metric"]) for frame in metrics.values()
    )
    verdicts = reader.verdicts()
    pool = sorted(verdicts["p_value"].to_list())
    event_verdicts = verdicts.filter(family_id="F0001")
    assert event_verdicts["n_tests"].to_list() == [8, 8]
    for p, q in event_verdicts.select("p_value", "q_value").iter_rows():
        expected = min(1.0, *(value * 8 / rank for rank, value in enumerate(pool, 1) if value >= p))
        assert q == pytest.approx(expected)
    for attempt in runs["attempt_id"]:
        replayed = invoke("run", "replay", attempt)
        assert replayed.exit_code == 0, (replayed.output, replayed.exception)
        assert "identical" in replayed.output
    assert reader.runs().height == 16
    assert reader.trials().height == 8
    assert reader.verdicts().height == 8

    publish_bars(root / "data", "S2", FIRST, END, price_shift=13.0)
    for family in families:
        result = invoke("dev", "run", family)
        assert result.exit_code == 0, (result.output, result.exception)
    replaced = reader.runs().filter(snapshot_id="S2")
    assert replaced.height == 8
    for family, variant, attempt in replaced.select(
        "family_id", "variant_id", "attempt_id"
    ).iter_rows():
        assert (
            reader.metrics(attempt)
            .drop("attempt_id")
            .sort("metric")
            .equals(metrics[family, variant])
        )
    assert reader.trials().height == 8
    assert reader.verdicts().height == 16


def ready_to_confirm() -> None:
    for args in (("dev", "run", "F0001"), ("families", "lock", "F0001")):
        result = invoke(*args)
        assert result.exit_code == 0, (result.output, result.exception)


@pytest.mark.parametrize("fail_variant", [False, True])
def test_confirm_final_verdicts(evaluation_repo, monkeypatch, fail_variant: bool) -> None:
    _, registry = evaluation_repo(("timing_window",))
    ready_to_confirm()
    if fail_variant:
        original = FixtureSignal.compute

        def fail_second(self: FixtureSignal, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
            if self.spec.params["step"] == 29:
                raise RuntimeError("variant failed")
            return original(self, data)

        monkeypatch.setattr(FixtureSignal, "compute", fail_second)
    result = invoke("confirm", "F0001", typed="F0001\n")
    assert result.exit_code == int(fail_variant), (result.output, result.exception)
    assert "v1 ok" in result.output and "corrected for 2 tests" in result.output
    if fail_variant:
        assert "v2 error" in result.output and "RuntimeError: variant failed" in result.output
    with registry._connection() as conn:
        assert conn.execute("SELECT confirmed_at FROM families").fetchone()[0] is not None
    dev = RegistryReader(registry, "dev")
    assert set(dev.verdicts()["stage"]) == {"dev"}
    assert set(dev.runs()["mode"]) == {"dev"}
    confirm = RegistryReader(registry, "live").verdicts().filter(stage="confirm")
    assert confirm.height == (1 if fail_variant else 2)
    if fail_variant:
        assert confirm["q_value"][0] == min(1.0, 2 * confirm["p_value"][0])
    result = invoke("confirm", "F0001", typed="F0001\n")
    assert result.exit_code == 1
    assert "already confirmed" in result.output


def test_confirm_recovery_rolls_back_verdicts_and_keeps_runs(evaluation_repo, monkeypatch) -> None:
    _, registry = evaluation_repo(("timing_window",))
    ready_to_confirm()
    writer = confirmation.write_confirm_verdicts

    def crash(*args, **kwargs):
        assert len(writer(*args, **kwargs)) == 2
        raise RuntimeError("interrupted after writing verdicts")

    with monkeypatch.context() as patch:
        patch.setattr(confirmation, "write_confirm_verdicts", crash)
        result = invoke("confirm", "F0001", typed="F0001\n")
    assert result.exit_code == 1
    assert "again to finalise" in result.output
    assert confirmation.confirmation_pending(registry, "F0001")
    with registry._connection() as conn:
        assert conn.execute("SELECT * FROM verdicts WHERE stage = 'confirm'").fetchall() == []
        rows = conn.execute(
            "SELECT * FROM runs WHERE mode = 'confirm' ORDER BY attempt_id"
        ).fetchall()
        metrics = conn.execute("SELECT * FROM metrics ORDER BY ALL").fetchall()
    assert len(rows) == 2

    def must_not_run(*args, **kwargs):
        pytest.fail("Recovery tried to run a variant again")

    monkeypatch.setattr(confirmation, "execute", must_not_run)
    result = invoke("confirm", "F0001", typed="F0001\n")
    assert result.exit_code == 0, (result.output, result.exception)
    assert "final" in result.output
    assert not confirmation.confirmation_pending(registry, "F0001")
    with registry._connection() as conn:
        assert (
            conn.execute("SELECT * FROM runs WHERE mode = 'confirm' ORDER BY attempt_id").fetchall()
            == rows
        )
        assert conn.execute("SELECT * FROM metrics ORDER BY ALL").fetchall() == metrics
        assert conn.execute("SELECT count(*) FROM verdicts WHERE stage = 'confirm'").fetchone() == (
            2,
        )


def test_confirm_recompute_warms_up_without_scoring_dev(evaluation_repo, monkeypatch) -> None:
    root, registry = evaluation_repo(("state_filter",))
    ready_to_confirm()
    dev = DataAccess("dev", root / "data")
    expected_history = dev.outcome_bars(
        SERIES, "1d", datetime(2012, 12, 31, tzinfo=UTC), dev.holdout[0]
    )["close"].to_list()
    first_decision = datetime(2022, 1, 1, 0, 5, tzinfo=UTC)
    calls: dict[int, int] = {20: 0, 29: 0}
    original = FixtureSignal.compute

    def inspect(self: FixtureSignal, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        frame = data[SERIES]
        step = int(self.spec.params["step"])
        assert frame["close"].head(len(expected_history)).to_list() == expected_history
        assert frame["label_date"][0] == FIRST
        result = original(self, data)
        warmup = expected_history[-step:]
        expected = warmup[-1] > sum(warmup) / step
        assert result.filter(available_at=first_decision)["value"].to_list() == [expected]
        calls[step] += 1
        return result

    monkeypatch.setattr(FixtureSignal, "compute", inspect)
    result = invoke("confirm", "F0001", typed="F0001\n")
    assert result.exit_code == 0, (result.output, result.exception)
    assert calls == {20: 1002, 29: 1002}
    reader = RegistryReader(registry, "live")
    for attempt in reader.runs().filter(mode="confirm")["attempt_id"]:
        assert reader.metrics(attempt).filter(metric="cases_used")["value"].to_list() == [1459]
