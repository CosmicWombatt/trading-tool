import random
import subprocess
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from shutil import copyfile
from typing import Literal

import pytest

from tt.access import DataAccess
from tt.config import Config
from tt.registry import Registry
from tt.registry.families import Family, Variant, family_path, load_family, lock_family
from tt.registry.runs import RUNNERS, Attempt, Metric, Runner, RunOutput, execute
from tt.signals import SIGNALS, Signal, SignalSpec

NOW = datetime(2026, 12, 10, tzinfo=UTC)
DEV_START = date(2021, 12, 30)
HOLDOUT_DAILY_BARS = 1461
CONFIRM_VISIBLE_DAILY_BARS = 1462


def commit_config(repo_root: Path) -> None:
    subprocess.run(["git", "add", "config"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "--no-verify", "-m", "Evaluation fixture"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def family_file(tmp_path: Path) -> Path:
    path = tmp_path / "config/families/F0003-donalt-weekly-range-reclaim.yaml"
    path.parent.mkdir(parents=True)
    copyfile(Path(__file__).with_name(path.name), path)
    return path


@pytest.fixture
def run_repo(holdout_data_root: Path, family_file: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = holdout_data_root.parent
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    assert family_file.is_relative_to(root)
    family_file.write_text(
        family_file.read_text().replace("series: BTC.spot.bitstamp", "series: BTC.spot.test")
    )
    instruments = root / "config/instruments.yaml"
    instruments.write_text(
        instruments.read_text().replace(
            "    series:\n",
            "    series:\n"
            "      BTC.spot.test: {type: spot, source: bitstamp, symbol: test, "
            "price: last_trade, ccy: USD, units: BTC}\n",
            1,
        )
    )
    git("init")
    git("config", "user.name", "Registry Tests")
    git("config", "user.email", "registry@example.invalid")
    (root / ".git/info/exclude").write_text("/data/\n", encoding="utf-8")
    commit_config(root)
    return root


@pytest.fixture
def registry(run_repo: Path) -> Registry:
    return Registry(run_repo / "data/tt.duckdb")


@pytest.fixture
def count_runner() -> Runner:
    def count(
        access: DataAccess,
        family: Family,
        variant: Variant,
        config: Config,
        start: date,
        end: date,
        seed: int,
    ) -> RunOutput:
        return RunOutput(
            [
                Metric("BTC.spot.test", "n_bars", float(access.bars("BTC.spot.test", "1d").height)),
                Metric("BTC.spot.test", "draw", random.Random(seed).random()),
            ]
        )

    return count


def register_stub_signal(
    monkeypatch: pytest.MonkeyPatch, key: str, kind: Literal["event", "score"]
) -> None:
    class StubSignal:
        def __init__(self, params: Mapping[object, object], series: str, timeframe: str) -> None:
            name, version = key.split("@")
            self.spec = SignalSpec(name, version, [series], timeframe, dict(params), kind, "Test")

        def compute(self, data: Mapping[str, object]):
            pytest.fail("Only the stub runner should run")

    def build(params: Mapping[object, object], series: str, timeframe: str) -> Signal:
        return StubSignal(params, series, timeframe)

    monkeypatch.setitem(SIGNALS, key, build)


@pytest.fixture
def dev_attempt(
    registry: Registry,
    run_repo: Path,
    count_runner: Runner,
    monkeypatch: pytest.MonkeyPatch,
    covering_snapshot: str,
) -> Callable[..., Attempt]:
    monkeypatch.setitem(RUNNERS, "event", count_runner)
    register_stub_signal(monkeypatch, "donalt.range_reclaim@1", "event")

    def run(variant_id: str, *, family_id: str = "F0003", runner: Runner | None = None) -> Attempt:
        family = load_family(family_path(run_repo, family_id))
        return execute(
            registry,
            run_repo,
            run_repo / "data",
            family_id,
            variant_id,
            "dev",
            family.start or DEV_START,
            date(2021, 12, 31),
            initiator="codex",
            now=lambda: NOW,
            runner=runner,
        )

    return run


@pytest.fixture
def ready_family(
    registry: Registry, run_repo: Path, dev_attempt: Callable[..., Attempt]
) -> Callable[[str], list[Attempt]]:
    def prepare(family_id: str) -> list[Attempt]:
        lock_family(registry, run_repo, family_id, NOW)
        attempts = [dev_attempt(variant_id, family_id=family_id) for variant_id in ("v1", "v2")]
        assert [attempt.status for attempt in attempts] == ["ok", "ok"]
        return attempts

    return prepare


@pytest.fixture
def ready(ready_family: Callable[[str], list[Attempt]]) -> list[Attempt]:
    return ready_family("F0003")
