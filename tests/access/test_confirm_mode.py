import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from select import select

import polars as pl
import pytest
from registry.conftest import CONFIRM_VISIBLE_DAILY_BARS
from registry.conftest import count_runner as count_runner
from registry.conftest import dev_attempt as dev_attempt
from registry.conftest import family_file as family_file
from registry.conftest import ready as ready
from registry.conftest import ready_family as ready_family
from registry.conftest import registry as registry
from registry.conftest import run_repo as run_repo

from tt import registry as registry_module
from tt.access import DataAccess, HoldoutError, access_for
from tt.registry import Registry
from tt.registry.confirm import ConfirmGrant, _open_holdout, confirm
from tt.registry.runs import Attempt

SERIES_ID = "BTC.spot.test"
NOW = datetime(2026, 12, 10, tzinfo=UTC)


def midnight(day: str) -> datetime:
    return datetime.fromisoformat(f"{day}T00:00Z")


@pytest.fixture
def grant(registry: Registry, holdout_data_root: Path, ready: list[Attempt]) -> ConfirmGrant:
    return _open_holdout(
        registry, holdout_data_root.parent, "F0003", "F0003", initiator="owner", now=lambda: NOW
    )


def finish_confirmation(registry: Registry, data_root: Path) -> None:
    result = confirm(registry, data_root.parent, data_root, "F0003", "F0003", now=lambda: NOW)
    assert result.finished_only


def test_confirm_reads_use_availability_cutoff(
    holdout_data_root: Path, grant: ConfirmGrant
) -> None:
    access = DataAccess("confirm", holdout_data_root, grant=grant)
    first, last = midnight("2021-12-30"), midnight("2025-12-30")
    starts = [first + timedelta(days=offset) for offset in range((last - first).days + 1)]
    bars = access.bars(SERIES_ID, "1d")
    assert sorted(bars["bar_start"].to_list()) == starts
    observations = access.observations("US.macro.TEST")
    assert sorted(observations["available_at"].to_list()) == [
        datetime.fromisoformat(stamp)
        for stamp in (
            "2021-12-31T12:00Z",
            "2022-01-01T00:00Z",
            "2022-01-05T00:00Z",
            "2025-12-31T23:59Z",
        )
    ]
    with pytest.raises(HoldoutError):
        access.quality()


def test_confirm_outcomes_include_bars_ending_at_holdout_end(
    holdout_data_root: Path, grant: ConfirmGrant
) -> None:
    access = DataAccess("confirm", holdout_data_root, grant=grant)
    after = midnight("2025-12-30")
    bars = access.outcome_bars(SERIES_ID, "1d", after, midnight("2026-01-01"))
    assert bars["bar_start"].to_list() == [after, midnight("2025-12-31")]
    with pytest.raises(HoldoutError):
        access.outcome_bars(SERIES_ID, "1d", after, midnight("2026-01-02"))


def test_confirm_requires_current_registry_grant(
    holdout_data_root: Path, registry: Registry, grant: ConfirmGrant, tmp_path: Path
) -> None:
    with pytest.raises(HoldoutError):
        DataAccess("confirm", tmp_path / "missing", grant=grant)
    for supplied in (None, replace(grant, grant_id="made-up"), replace(grant, family_sha256="x")):
        with pytest.raises(HoldoutError):
            DataAccess("confirm", holdout_data_root, grant=supplied)

    access = DataAccess("confirm", holdout_data_root, grant=grant)
    finish_confirmation(registry, holdout_data_root)
    with pytest.raises(HoldoutError):
        DataAccess("confirm", holdout_data_root, grant=grant)
    with pytest.raises(HoldoutError):
        access.bars(SERIES_ID, "1d")
    with pytest.raises(HoldoutError):
        access.observations("US.macro.TEST")
    with pytest.raises(HoldoutError):
        access.outcome_bars(SERIES_ID, "1d", midnight("2025-12-30"), midnight("2026-01-01"))


def test_access_rejects_wrong_mode_options(holdout_data_root: Path, grant: ConfirmGrant) -> None:
    for mode in ("dev", "live"):
        with pytest.raises(ValueError):
            DataAccess(mode, holdout_data_root, grant=grant)
    for mode in ("dev", "confirm"):
        with pytest.raises(ValueError):
            DataAccess(mode, holdout_data_root, family_id="F0003")


def test_live_outcomes_require_completed_confirmation(
    holdout_data_root: Path, registry: Registry, grant: ConfirmGrant
) -> None:
    after, until = midnight("2025-12-30"), midnight("2026-01-02")
    live = DataAccess("live", holdout_data_root, family_id=grant.family_id)
    with pytest.raises(HoldoutError):
        live.outcome_bars(SERIES_ID, "1d", after, until)

    finish_confirmation(registry, holdout_data_root)
    starts = live.outcome_bars(SERIES_ID, "1d", after, until)["bar_start"].to_list()
    assert starts == [after, midnight("2025-12-31"), midnight("2026-01-01")]
    weekly = live.outcome_bars(SERIES_ID, "1w", midnight("2026-01-01"), midnight("2026-01-05"))
    assert weekly["bar_start"].to_list() == [midnight("2025-12-29")]
    with pytest.raises(HoldoutError):
        DataAccess("live", holdout_data_root, family_id="F0042").outcome_bars(
            SERIES_ID, "1d", after, until
        )


def test_access_for_limits_confirm_to_owner(holdout_data_root: Path, grant: ConfirmGrant) -> None:
    for initiator in ("ai", "codex"):
        with pytest.raises(PermissionError):
            access_for(initiator, "confirm", holdout_data_root, grant=grant)
    assert access_for("owner", "confirm", holdout_data_root, grant=grant).mode == "confirm"
    assert access_for("ai", "dev", holdout_data_root).mode == "dev"
    assert access_for("ai", "live", holdout_data_root).mode == "live"
    with pytest.raises(ValueError):
        access_for("bob", "dev", holdout_data_root)


@contextmanager
def locked_registry(data_root: Path) -> Iterator[subprocess.Popen[str]]:
    script = """
import sys
import duckdb
with duckdb.connect(sys.argv[1]):
    print('locked', flush=True)
    sys.stdin.read()
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(data_root / "tt.duckdb")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout is not None
            ready, _, _ = select([process.stdout], [], [], 5)
            assert ready and process.stdout.readline().strip() == "locked"
            yield process
        finally:
            if process.poll() is None:
                process.kill()


def test_confirm_read_retries_until_another_process_releases_registry(
    holdout_data_root: Path, grant: ConfirmGrant, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits = []
    access = DataAccess("confirm", holdout_data_root, grant=grant)
    with locked_registry(holdout_data_root) as process:

        def release(delay: float) -> None:
            waits.append(delay)
            process.communicate(timeout=5)
            assert process.returncode == 0

        monkeypatch.setattr(registry_module, "sleep", release)
        assert access.bars(SERIES_ID, "1d").height == CONFIRM_VISIBLE_DAILY_BARS
    assert waits == [0.1]


def test_confirm_read_fails_closed_after_all_registry_retries(
    holdout_data_root: Path, grant: ConfirmGrant, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits = []
    monkeypatch.setattr(registry_module, "sleep", waits.append)
    with locked_registry(holdout_data_root), pytest.raises(HoldoutError):
        DataAccess("confirm", holdout_data_root, grant=grant)
    assert waits == [0.1, 0.2, 0.4, 0.8]


def test_live_confirmed_family_check_retries_registry_lock(
    holdout_data_root: Path,
    registry: Registry,
    grant: ConfirmGrant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finish_confirmation(registry, holdout_data_root)
    live = DataAccess("live", holdout_data_root, family_id=grant.family_id)
    waits = []
    with locked_registry(holdout_data_root) as process:

        def release(delay: float) -> None:
            waits.append(delay)
            process.communicate(timeout=5)
            assert process.returncode == 0

        monkeypatch.setattr(registry_module, "sleep", release)
        bars = live.outcome_bars(SERIES_ID, "1d", midnight("2025-12-30"), midnight("2026-01-01"))
        assert bars.height == 2
    assert waits == [0.1]


def test_confirm_grant_cannot_be_rebuilt_from_registry_rows(
    holdout_data_root: Path, registry: Registry, grant: ConfirmGrant
) -> None:
    with registry._connection() as conn:
        ((family_id, grant_id, digest, secret_hash),) = conn.execute(
            "SELECT family_id, grant_id, sha256, secret_sha256 "
            "FROM holdout_events JOIN families USING (family_id)"
        ).fetchall()
    assert len(bytes.fromhex(grant.secret)) == 32
    inputs = grant._inputs
    assert inputs is not None
    pinned = (
        grant.secret,
        inputs.snapshot_id,
        inputs.git_commit,
        inputs.config_hash,
        "2022-01-01",
        "2025-12-31",
        inputs.family_sha256,
        repr(inputs.family),
        repr(inputs.config),
    )
    assert secret_hash == sha256("\0".join(pinned).encode()).hexdigest()
    assert grant.secret not in repr(grant)
    for guess in ("0" * 64, secret_hash):
        with pytest.raises(HoldoutError):
            DataAccess(
                "confirm", holdout_data_root, grant=ConfirmGrant(family_id, grant_id, digest, guess)
            )


def test_confirm_bars_exclude_a_bar_ending_after_the_holdout(
    holdout_data_root: Path, grant: ConfirmGrant
) -> None:
    bars = DataAccess("live", holdout_data_root).bars(SERIES_ID, "1d")
    early = midnight("2025-12-31")
    holdout_end = midnight("2026-01-01")
    bars = bars.with_columns(
        pl.when(pl.col("bar_end").is_in([holdout_end, midnight("2026-01-02")]))
        .then(pl.lit(early))
        .otherwise(pl.col("available_at"))
        .alias("available_at")
    )
    # The grant only reads the snapshot it was opened on, so change that one in place.
    assert grant._inputs is not None
    path = holdout_data_root / "curated/snapshots" / grant._inputs.snapshot_id
    bars.write_parquet(path / "bars.parquet")

    access = DataAccess("confirm", holdout_data_root, grant=grant)
    assert access.bars(SERIES_ID, "1d").filter(pl.col("available_at") == early)[
        "bar_end"
    ].to_list() == [holdout_end]


def test_confirm_grant_rejects_a_changed_holdout_window(
    holdout_data_root: Path,
    grant: ConfirmGrant,
) -> None:
    inputs = grant._inputs
    assert inputs is not None
    altered = replace(inputs.holdout, holdout_end=inputs.holdout.holdout_end + timedelta(days=1))
    with pytest.raises(HoldoutError):
        DataAccess(
            "confirm",
            holdout_data_root,
            grant=replace(grant, _inputs=replace(inputs, holdout=altered)),
        )
