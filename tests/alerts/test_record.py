import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from random import Random
from shutil import copytree
from threading import Barrier
from typing import Literal

import duckdb
import polars as pl
import pytest

from tt.access import DataAccess
from tt.alerts import record
from tt.calendar import session_bounds
from tt.config import Config, load_config, load_secrets
from tt.registry import Registry
from tt.registry.families import family_path, load_family, lock_family
from tt.signals import SIGNALS, SignalSpec, compute_signal, load_inputs, signal_for
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA
from tt.store.raw import _FETCH_TIME_FORMAT
from tt.store.snapshot import publish


def utc(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp).replace(tzinfo=UTC)


FIRST = utc("2027-01-04 00:05")
SECOND = utc("2027-01-11 00:05")
THIRD = utc("2027-01-18 00:05")
LOCKED = utc("2027-01-07 12:00")
FETCHED = utc("2027-01-18 00:30")
NOW = utc("2027-01-18 00:31")
HOLDOUT_END = utc("2026-01-01 00:00")
BITSTAMP = "BTC.spot.bitstamp"
COINBASE = "BTC.spot.coinbase"
ONCHAIN = "BTC.onchain.coinmetrics"
GLD = "XAU.tradable.GLD"
COMMIT = "0123456789abcdef" * 2 + "01234567"

type Compute = Callable[[Mapping[str, pl.DataFrame]], pl.DataFrame]
type Kind = Literal["state", "event", "window"]


@dataclass
class Stub:
    spec: SignalSpec
    compute: Compute


@dataclass
class Workspace:
    root: Path
    config: Config
    registry: Registry

    @property
    def data(self) -> Path:
        return self.root / "data"

    def rows(self, table: str) -> list[tuple]:
        with self.registry._connection() as conn:
            return conn.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall()

    def check(self, now: datetime = NOW) -> list[record.RuleCheck]:
        return record.check_rules(self.registry, self.root, self.data, self.config, now)

    def lock(self, *families: str, at: datetime = LOCKED) -> None:
        for family_id in families:
            lock_family(self.registry, self.root, family_id, at)


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    copytree(Path(__file__).parents[2] / "config", tmp_path / "config")
    monkeypatch.setattr(record, "git_state", lambda _: (COMMIT, False))
    return Workspace(tmp_path, load_config(tmp_path), Registry(tmp_path / "data/tt.duckdb"))


def register(
    monkeypatch: pytest.MonkeyPatch,
    compute: Compute,
    *,
    kind: Kind = "state",
    inputs: tuple[str, ...] = (BITSTAMP,),
    fail_variant: bool = False,
) -> None:
    key = {
        "state": "check.realised_price_filter@1",
        "event": "donalt.range_reclaim@1",
        "window": "camel.cycle_low_window@1",
    }[kind]

    def factory(params: Mapping[object, object], _: str, timeframe: str) -> Stub:
        name, version = key.split("@")
        if fail_variant and params.get("range_weeks") == 6:
            raise ValueError("variant refused")
        return Stub(
            SignalSpec(name, version, list(inputs), timeframe, dict(params), kind, "Test"), compute
        )

    monkeypatch.setitem(SIGNALS, key, factory)


def bars(
    stamps: list[datetime],
    closes: Sequence[float | None],
    series: str = BITSTAMP,
    timeframe: str = "1w",
) -> pl.DataFrame:
    rows = []
    for stamp, close in zip(stamps, closes, strict=True):
        end = stamp - timedelta(minutes=5)
        start = end - timedelta(days=7 if timeframe == "1w" else 1)
        rows.append(
            (
                series,
                timeframe,
                start,
                end,
                start.date(),
                close,
                close + 1 if close is not None else None,
                close - 1 if close is not None else None,
                close,
                1.0,
                stamp,
                "ok",
            )
        )
    return pl.DataFrame(rows, schema=BARS_SCHEMA, orient="row")


def snapshot(
    work: Workspace,
    name: str,
    frame: pl.DataFrame,
    fetches: list[tuple[str, datetime]],
    observations: pl.DataFrame | None = None,
) -> None:
    path = work.data / "curated/snapshots" / name
    path.mkdir(parents=True)
    frame.write_parquet(path / "bars.parquet")
    if observations is not None:
        observations.write_parquet(path / "observations.parquet")
    raw = []
    for series, fetched_at in fetches:
        source = series.rsplit(".", 1)[1]
        filename = fetched_at.strftime(_FETCH_TIME_FORMAT)
        raw.append(
            {
                "source": source,
                "series_id": series,
                "file": f"raw/{source}/{series}/{filename}.json.gz",
                "sha256": "0" * 64,
            }
        )
    (path / "quality.json").write_text("{}", encoding="utf-8")
    (path / "inputs.json").write_text(
        json.dumps({"snapshot_id": name, "raw": raw}), encoding="utf-8"
    )
    publish(work.data, name)


def weekly(
    work: Workspace,
    name: str = "S1",
    closes: list[float | None] | None = None,
    *,
    fetches: list[tuple[str, datetime]] | None = None,
) -> None:
    weekly_bars = bars([FIRST, SECOND, THIRD], closes or [90.0, 110.0, 90.0])
    other = weekly_bars.with_columns(pl.lit(COINBASE).alias("series_id"))
    snapshot(
        work,
        name,
        pl.concat(
            [
                weekly_bars,
                other,
                bitcoin_daily(FIRST - timedelta(days=6), THIRD),
                bitcoin_daily(FIRST - timedelta(days=6), THIRD, series=COINBASE),
            ]
        ),
        fetches if fetches is not None else [(BITSTAMP, FETCHED)],
    )


def bitcoin_daily(
    first: datetime,
    last: datetime,
    *,
    series: str = BITSTAMP,
    omit: date | None = None,
) -> pl.DataFrame:
    stamps = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    stamps = [stamp for stamp in stamps if (stamp - timedelta(days=1)).date() != omit]
    return bars(stamps, [100.0] * len(stamps), series=series, timeframe="1d")


def onchain_day(
    config: Config,
    day: date,
    released: datetime,
    price: float,
    *,
    missing: str | None = None,
    null: str | None = None,
) -> list[tuple]:
    return [
        (
            ONCHAIN,
            field,
            day,
            day,
            released.date(),
            None if field == null else price,
            released,
            True,
            "ok",
        )
        for field in config.observations[ONCHAIN].fields
        if field != missing
    ]


def state(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    return data[BITSTAMP].select("available_at", value=pl.col("close") > 100)


def event(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    return data[BITSTAMP].select(
        "available_at",
        value=pl.col("close") > 100,
        target=pl.col("close") + 11,
        invalidation=pl.col("close") - 2,
    )


def test_weekly_states_once_and_reopening_preserves_rows(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, state)
    weekly(work)
    work.lock("F0001")
    (check,) = work.check()
    assert check.status == "ok"
    assert check.complete_through == FETCHED
    assert check.n_recorded == 2
    assert check.n_changed == 0
    assert [row.signal_at for row in check.recorded] == [SECOND, THIRD]
    expected = [
        ("F0001", "v1", SECOND, '[{"value":true}]', NOW, "S1", COMMIT),
        ("F0001", "v1", THIRD, '[{"value":false}]', NOW, "S1", COMMIT),
    ]
    assert work.rows("forward_record") == expected

    work.registry = Registry(work.data / "tt.duckdb")
    assert work.rows("forward_record") == expected
    (repeated,) = work.check()
    assert (repeated.status, repeated.n_recorded, repeated.n_changed, repeated.recorded) == (
        "ok",
        0,
        0,
        (),
    )
    assert work.rows("forward_record") == expected
    assert work.rows("forward_checks") == [
        ("F0001", "v1", NOW, "S1", "ok", None, FETCHED, None, None, 0, 0),
        ("F0001", "v1", NOW, "S1", "ok", None, FETCHED, None, None, 2, 0),
    ]


@pytest.mark.parametrize("lag", [utc("2027-01-15"), None], ids=["stale", "missing"])
def test_waits_for_each_inputs_newest_fetch(
    work: Workspace, monkeypatch: pytest.MonkeyPatch, lag: datetime | None
) -> None:
    register(monkeypatch, state, inputs=(BITSTAMP, COINBASE))
    fetches = [(BITSTAMP, FETCHED), (BITSTAMP, FIRST)]
    if lag is not None:
        fetches.append((COINBASE, lag))
    weekly(work, fetches=fetches)
    work.lock("F0001")

    (check,) = work.check()
    assert check.status == "waiting"
    assert check.complete_through == lag
    held = (THIRD if lag else SECOND, THIRD)
    assert (check.held_from, check.held_to) == held
    assert work.rows("forward_checks")[0][7:9] == held
    assert check.detail is not None and COINBASE in check.detail and BITSTAMP not in check.detail
    assert [row.signal_at for row in check.recorded] == ([SECOND] if lag else [])

    arrived = utc("2027-01-18 02:00")
    later = arrived + timedelta(minutes=1)
    weekly(work, "S2", fetches=[(BITSTAMP, FETCHED), (COINBASE, arrived)])
    (check,) = work.check(later)
    assert check.status == "ok"
    assert check.complete_through == FETCHED
    assert (check.held_from, check.held_to) == (None, None)
    assert work.rows("forward_checks")[-1][7:9] == (None, None)
    assert check.n_recorded == (1 if lag else 2)
    assert check.n_changed == 0
    assert [(row[2], row[4], row[5]) for row in work.rows("forward_record")] == [
        (SECOND, NOW if lag else later, "S1" if lag else "S2"),
        (THIRD, later, "S2"),
    ]


def test_changed_state_is_counted_without_overwriting(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, state)
    weekly(work)
    work.lock("F0001")
    work.check()
    original = work.rows("forward_record")

    weekly(work, "S2", [90.0, 80.0, 90.0])
    (check,) = work.check()
    assert (check.status, check.n_recorded, check.n_changed) == ("ok", 0, 1)
    assert work.rows("forward_record") == original
    earlier_at = SECOND - timedelta(microseconds=1)
    weekly(work, "S3", fetches=[(BITSTAMP, earlier_at)])
    (earlier,) = work.check(earlier_at)
    assert (earlier.status, earlier.n_recorded, earlier.n_changed) == ("ok", 0, 0)


def test_stale_snapshot_does_not_make_already_recorded_times_wait(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, state)
    weekly(work)
    work.lock("F0001")
    work.check()
    original = work.rows("forward_record")
    weekly(work, "S2", fetches=[(BITSTAMP, FIRST)])
    (check,) = work.check()
    assert (check.status, check.n_recorded, check.n_changed) == ("ok", 0, 0)
    assert work.rows("forward_record") == original


def test_missing_snapshot_writes_error_checks_for_all_locked_variants(work: Workspace) -> None:
    work.lock("F0003")
    checks = work.check()
    assert [(c.variant_id, c.status, c.snapshot_id) for c in checks] == [
        ("v1", "error", None),
        ("v2", "error", None),
    ]
    assert all(c.detail and "snapshot" in c.detail for c in checks)
    assert len(work.rows("forward_checks")) == 2
    assert work.rows("forward_record") == []


def test_disappeared_event_is_counted_without_overwriting(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def only_events(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return event(data).filter(pl.col("value"))

    register(monkeypatch, only_events, kind="event")
    weekly(work)
    work.lock("F0003")
    assert [check.n_recorded for check in work.check()] == [1, 1]
    original = work.rows("forward_record")
    assert [row[2] for row in original] == [SECOND, SECOND]

    weekly(work, "S2", [90.0, 80.0, 90.0])
    assert [(c.status, c.n_recorded, c.n_changed) for c in work.check()] == [
        ("ok", 0, 1),
        ("ok", 0, 1),
    ]
    assert work.rows("forward_record") == original


@pytest.mark.parametrize("boundary", [LOCKED, HOLDOUT_END], ids=["lock", "holdout"])
def test_time_boundaries(
    work: Workspace, monkeypatch: pytest.MonkeyPatch, boundary: datetime
) -> None:
    register(monkeypatch, state)
    step = timedelta(microseconds=1)
    times = [boundary - step, boundary, boundary + step]
    last_daily = boundary.replace(hour=0, minute=5)
    if last_daily > boundary:
        last_daily -= timedelta(days=1)
    frame = pl.concat(
        [
            bars(times, [90.0, 110.0, 90.0]),
            bitcoin_daily(last_daily - timedelta(days=6), last_daily),
        ]
    )
    snapshot(work, "S1", frame, [(BITSTAMP, boundary + step)])
    work.lock("F0001")
    if boundary == HOLDOUT_END:
        with work.registry._connection() as conn:
            conn.execute("UPDATE families SET locked_at = ?", [utc("2025-06-01")])
    (check,) = work.check(boundary + step)
    assert check.status == "ok"
    expected = times[2:] if boundary == LOCKED else times[1:]
    assert [row.signal_at for row in check.recorded] == expected


def test_input_and_output_after_now_are_excluded(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def compute(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        frame = data[BITSTAMP]
        # Any future input leaks into this earlier state's value if truncation is omitted.
        prior = frame.select("available_at", value=pl.col("close").max() < 125)
        delayed = prior.tail(1).with_columns(pl.lit(THIRD).alias("available_at"))
        return pl.concat([prior, delayed])

    register(monkeypatch, compute)
    fetched = utc("2027-01-15")
    weekly(work, closes=[90.0, 110.0, 200.0], fetches=[(BITSTAMP, fetched)])
    work.lock("F0001")
    (check,) = work.check(fetched)
    assert (check.status, check.n_recorded) == ("ok", 1)
    assert [(row.signal_at, row.state) for row in check.recorded] == [(SECOND, '[{"value":true}]')]


def test_snapshot_fetched_after_check_time_cannot_backdate_evidence(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, state)
    weekly(work)
    work.lock("F0001")
    (check,) = work.check(FETCHED - timedelta(microseconds=1))
    assert check.status == "error" and check.detail and BITSTAMP in check.detail
    assert work.rows("forward_record") == []

    (later,) = work.check()
    assert later.status == "ok"
    assert [row.signal_at for row in later.recorded] == [SECOND, THIRD]


def test_null_events_and_windows_keep_all_columns(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mixed_events(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        output = event(data)
        second = output.filter(pl.col("available_at") == SECOND)
        duplicate = second.with_columns(target=pl.lit(115.0), invalidation=pl.lit(95.0))
        return pl.concat([output, duplicate])

    def windows(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return (
            data[BITSTAMP]
            .filter(pl.col("available_at") == SECOND)
            .select(
                "available_at", value=pl.lit(True), window_from=pl.lit(11), window_to=pl.lit(21)
            )
        )

    register(monkeypatch, state)
    register(monkeypatch, mixed_events, kind="event")
    register(monkeypatch, windows, kind="window")
    weekly_bars = bars([FIRST, SECOND, THIRD], [90.0, 110.0, None])
    daily = bitcoin_daily(SECOND - timedelta(days=6), THIRD)
    snapshot(work, "S1", pl.concat([weekly_bars, daily]), [(BITSTAMP, FETCHED)])
    work.lock("F0003", "F0002", "F0001")
    checks = work.check()
    assert [(c.family_id, c.variant_id, c.status) for c in checks] == [
        ("F0001", "v1", "ok"),
        ("F0002", "v1", "ok"),
        ("F0002", "v2", "ok"),
        ("F0003", "v1", "ok"),
        ("F0003", "v2", "ok"),
    ]
    assert checks[0].recorded[-1].state == '[{"value":null}]'
    for check in checks[1:3]:
        assert [row.state for row in check.recorded] == [
            '[{"value":true,"window_from":11,"window_to":21}]'
        ]
    for check in checks[3:]:
        assert [row.state for row in check.recorded] == [
            '[{"invalidation":108.0,"target":121.0,"value":true},'
            '{"invalidation":95.0,"target":115.0,"value":true}]',
            '[{"invalidation":null,"target":null,"value":null}]',
        ]

    weekly(work, "S2")
    for check in work.check()[3:]:
        assert check.n_changed == 1
    for row in work.rows("forward_record"):
        assert row[5] == "S1"


def test_false_events_and_nonfinite_state(work: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    def has_nan(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return state(data).with_columns(extra=pl.lit(float("nan")))

    register(monkeypatch, has_nan)
    register(monkeypatch, event, kind="event")
    weekly(work)
    work.lock("F0001", "F0003")
    bad, *others = work.check()
    assert bad.status == "error" and bad.detail
    assert bad.n_recorded == 0 and bad.recorded == ()
    for check in others:
        assert check.status == "ok"
        assert check.recorded[-1].state == '[{"invalidation":88.0,"target":101.0,"value":false}]'


@pytest.mark.parametrize("change", ["edited", "missing"])
def test_locked_file_errors_use_locked_variants_and_unlocked_files_are_ignored(
    work: Workspace, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    register(monkeypatch, state)
    weekly(work)
    assert work.check() == []
    assert work.rows("forward_checks") == []

    work.lock("F0001", "F0003")
    path = family_path(work.root, "F0003")
    if change == "missing":
        path.unlink()
    else:
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("id: v1", "id: new_variant"), encoding="utf-8")

    checks = work.check()
    assert [(c.family_id, c.variant_id, c.status, c.n_recorded) for c in checks] == [
        ("F0001", "v1", "ok", 2),
        ("F0003", "v1", "error", 0),
        ("F0003", "v2", "error", 0),
    ]
    assert all(c.detail and "F0003" in c.detail for c in checks[1:])


def test_signal_exception_is_local_to_the_variant(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, event, kind="event", fail_variant=True)
    weekly(work)
    work.lock("F0003")
    bad, good = work.check()
    assert (bad.variant_id, bad.status, bad.n_recorded) == ("v1", "error", 0)
    assert bad.detail and "variant refused" in bad.detail
    assert (good.variant_id, good.status, good.n_recorded) == ("v2", "ok", 2)
    assert [row[1] for row in work.rows("forward_record")] == ["v2", "v2"]


def test_dirty_tree_changes_no_registry_table(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, state)
    weekly(work)
    work.lock("F0001")
    work.check()
    with work.registry._connection() as conn:
        tables = [name for (name,) in conn.execute("SHOW TABLES").fetchall()]
    before = {name: work.rows(name) for name in tables}
    monkeypatch.setattr(record, "git_state", lambda _: (COMMIT, True))
    with pytest.raises(record.DirtyTreeError, match="dirty"):
        work.check()
    assert {name: work.rows(name) for name in tables} == before


@pytest.mark.parametrize("populated", [False, True], ids=["empty", "populated"])
def test_legacy_registry_migration(tmp_path: Path, populated: bool) -> None:
    path = tmp_path / "legacy.duckdb"
    with duckdb.connect(str(path)) as conn:
        conn.execute(
            "CREATE TABLE forward_record (rule VARCHAR NOT NULL, recorded_at TIMESTAMPTZ NOT NULL, "
            "state VARCHAR NOT NULL, snapshot_id VARCHAR NOT NULL)"
        )
        if populated:
            conn.execute("INSERT INTO forward_record VALUES ('F0001/v1', ?, 'true', 'S0')", [NOW])

    if populated:
        with pytest.raises(ValueError, match="legacy forward_record.*contains rows"):
            Registry(path)
        with duckdb.connect(str(path)) as conn:
            assert conn.execute("SHOW TABLES").fetchall() == [("forward_record",)]
            assert conn.execute(
                "SELECT rule, recorded_at, state, snapshot_id FROM forward_record"
            ).fetchall() == [("F0001/v1", NOW, "true", "S0")]
    else:
        with Registry(path)._connection() as conn:
            assert [row[0] for row in conn.execute("DESCRIBE forward_record").fetchall()] == [
                "family_id",
                "variant_id",
                "signal_at",
                "state",
                "recorded_at",
                "snapshot_id",
                "git_commit",
            ]
            assert conn.execute("SELECT * FROM forward_record").fetchall() == []


def test_real_families_match_at_every_recorded_signal_time(work: Workspace) -> None:
    lock_at = utc("2026-12-30")
    weekly_stamps = [FIRST + timedelta(weeks=i) for i in range(-12, 16)]
    weekly_prices = [100.0] * 12 + [95.0, 100.0, 110.0, 95.0] * 4
    daily_start = lock_at - timedelta(days=400)
    random = Random(work.config.settings.seed)
    daily_stamps = [daily_start + timedelta(days=i, minutes=5) for i in range(600)]
    daily_prices = [50.0 + i % 33 + random.random() / 10 for i in range(600)]
    frame = pl.concat(
        [
            bars(weekly_stamps, weekly_prices),
            bars(daily_stamps, daily_prices, timeframe="1d"),
        ]
    )
    obs = []
    for i, stamp in enumerate(weekly_stamps):
        obs.extend(
            onchain_day(
                work.config,
                stamp.date() - timedelta(days=2),
                stamp.replace(hour=0, minute=0),
                102.0 - (i % 3) * 3,
            )
        )
    observations = pl.DataFrame(obs, schema=OBSERVATIONS_SCHEMA, orient="row")
    now = daily_stamps[-1] + timedelta(minutes=30)
    snapshot(work, "Real", frame, [(BITSTAMP, now), (ONCHAIN, now)], observations)
    work.lock("F0001", "F0002", "F0003", at=lock_at)

    checks = work.check(now)
    assert [(c.family_id, c.variant_id) for c in checks] == [
        ("F0001", "v1"),
        ("F0002", "v1"),
        ("F0002", "v2"),
        ("F0003", "v1"),
        ("F0003", "v2"),
    ]
    assert all(c.status == "ok" and c.n_recorded >= 3 for c in checks)
    access = DataAccess("live", work.data, "Real")
    assert access.holdout[1] == HOLDOUT_END
    for check in checks:
        family = load_family(family_path(work.root, check.family_id))
        variant = next(v for v in family.variants if v.id == check.variant_id)
        signal = signal_for(family, variant, work.config)
        inputs = load_inputs(access, work.config, signal.spec)
        whole = compute_signal(signal, inputs)
        eligible = whole.filter(
            (pl.col("available_at") > lock_at) & (pl.col("available_at") <= now)
        )
        assert [row.signal_at for row in check.recorded] == (
            eligible["available_at"].unique(maintain_order=True).to_list()
        )
        for row in check.recorded:
            cutoff = row.signal_at
            prefix = {
                name: df.filter(pl.col("available_at") <= cutoff) for name, df in inputs.items()
            }
            actual = compute_signal(signal_for(family, variant, work.config), prefix)
            expected = actual.filter(pl.col("available_at") == cutoff).drop("available_at")
            assert json.loads(row.state) == expected.to_dicts()


def test_errors_do_not_store_dotenv_values(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "fake-fred-credential-for-alert-record-test"
    topic = "fake-ntfy-topic-for-alert-record-test"
    (work.root / ".env").write_text(
        f"FRED_API_KEY={secret}\nNTFY_TOPIC={topic}\n", encoding="utf-8"
    )

    def fails(_: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        key = load_secrets(work.root).fred_api_key
        assert key is not None
        raise ValueError(f"bad credentials {key.reveal()} and {topic}")

    register(monkeypatch, fails)
    register(monkeypatch, event, kind="event")
    weekly(work)
    work.lock("F0001", "F0003")
    failed, *others = work.check()
    assert failed.status == "error" and failed.detail and "bad credentials" in failed.detail
    assert all(check.status == "ok" for check in others)
    for sensitive in (secret, topic):
        assert sensitive not in repr(failed)
        assert sensitive not in repr(work.rows("forward_checks"))
        assert sensitive not in repr(work.rows("forward_record"))
        assert sensitive.encode() not in (work.data / "tt.duckdb").read_bytes()


def test_current_switch_does_not_change_snapshot_mid_check(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    weekly(work, "S1")
    weekly(work, "S2", [90.0, 90.0, 110.0], fetches=[(BITSTAMP, FIRST)])
    publish(work.data, "S1")

    def switch(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        publish(work.data, "S2")
        return state(data)

    register(monkeypatch, switch)
    register(monkeypatch, event, kind="event")
    work.lock("F0001", "F0003")
    checks = work.check()
    assert [(c.status, c.snapshot_id, c.complete_through) for c in checks] == [
        ("ok", "S1", FETCHED)
    ] * 3
    assert [r.state for r in checks[1].recorded] == [
        '[{"invalidation":108.0,"target":121.0,"value":true}]',
        '[{"invalidation":88.0,"target":101.0,"value":false}]',
    ]
    assert {row[5] for row in work.rows("forward_record")} == {"S1"}


def test_racing_checks_record_each_time_once(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, state)
    weekly(work)
    work.lock("F0001")
    other = Workspace(work.root, work.config, Registry(work.data / "tt.duckdb"))
    barrier = Barrier(2, timeout=10)

    def run(workspace: Workspace) -> record.RuleCheck:
        barrier.wait()
        (check,) = workspace.check()
        return check

    with ThreadPoolExecutor(max_workers=2) as executor:
        checks = list(executor.map(run, (work, other)))
    assert sorted((c.status, c.n_recorded, c.n_changed) for c in checks) == [
        ("ok", 0, 0),
        ("ok", 2, 0),
    ]
    assert len(work.rows("forward_record")) == 2
    assert len(work.rows("forward_checks")) == 2


def test_check_insert_failure_rolls_back_variant_rows(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, event, kind="event")
    weekly(work)
    work.lock("F0003")
    with work.registry._connection() as conn:
        conn.execute("""
            CREATE OR REPLACE TABLE forward_checks (
                family_id VARCHAR, variant_id VARCHAR, checked_at TIMESTAMPTZ, snapshot_id VARCHAR,
                status VARCHAR, detail VARCHAR, complete_through TIMESTAMPTZ,
                held_from TIMESTAMPTZ, held_to TIMESTAMPTZ,
                n_recorded INTEGER CHECK (variant_id <> 'v1' OR n_recorded = 0),
                n_changed INTEGER
            )
        """)
    failed, passed = work.check()
    assert (failed.status, failed.n_recorded, failed.recorded) == ("error", 0, ())
    assert (passed.status, passed.n_recorded) == ("ok", 2)
    assert [row[1] for row in work.rows("forward_record")] == ["v2", "v2"]
    assert [row[4] for row in work.rows("forward_checks")] == ["error", "ok"]
    assert [(item.held_from, item.held_to) for item in (failed, passed)] == [(None, None)] * 2
    assert [row[7:9] for row in work.rows("forward_checks")] == [(None, None)] * 2


@pytest.mark.parametrize("unreadable", [False, True], ids=["old-claim-type", "unreadable"])
def test_invalid_registry_family_does_not_abort_later_families(
    work: Workspace, monkeypatch: pytest.MonkeyPatch, unreadable: bool
) -> None:
    register(monkeypatch, state)
    register(monkeypatch, event, kind="event")
    weekly(work)
    work.lock("F0001", "F0002", "F0003")

    # Simulate a lock written by an older registry or one containing unreadable YAML.
    path = family_path(work.root, "F0002")
    locked = path.read_text(encoding="utf-8").replace(
        "claim_type: timing_window", "claim_type: old"
    )
    if unreadable:
        locked = "variants: ["
    path.write_text(locked, encoding="utf-8")
    with work.registry._connection() as conn:
        conn.execute(
            "UPDATE families SET yaml = ?, sha256 = ? WHERE family_id = 'F0002'",
            [locked, hashlib.sha256(path.read_bytes()).hexdigest()],
        )

    checks = work.check()
    assert [(c.family_id, c.variant_id, c.status, c.n_recorded) for c in checks] == [
        ("F0001", "v1", "ok", 2),
        *[("F0002", variant, "error", 0) for variant in (["?"] if unreadable else ["v1", "v2"])],
        ("F0003", "v1", "ok", 2),
        ("F0003", "v2", "ok", 2),
    ]
    assert [row[4] for row in work.rows("forward_checks")] == [c.status for c in checks]


@pytest.mark.parametrize("gap", ["day", "null-field", "missing-field", "not-due"])
def test_real_onchain_signal_checks_the_newest_due_day(work: Workspace, gap: str) -> None:
    frame = pl.concat([bars([THIRD], [110.0]), bitcoin_daily(THIRD - timedelta(days=6), THIRD)])
    saturday = date(2027, 1, 16)
    saturday_due = utc("2027-01-18")
    field = "active_addresses"  # A configured field outside F0001's calculation.
    friday = onchain_day(work.config, date(2027, 1, 15), utc("2027-01-17"), 140.0)
    saturday_values = onchain_day(
        work.config,
        saturday,
        saturday_due,
        100.0,
        missing=field if gap == "missing-field" else None,
        null=field if gap == "null-field" else None,
    )
    raw = [(BITSTAMP, FETCHED), (ONCHAIN, FETCHED)]
    observations = pl.DataFrame(
        friday + ([] if gap == "day" else saturday_values), schema=OBSERVATIONS_SCHEMA, orient="row"
    )
    snapshot(work, "S1", frame, raw, observations)
    work.lock("F0001")
    (first,) = work.check()
    if gap == "not-due":
        assert first.status == "ok"
        assert [(r.signal_at, r.state) for r in first.recorded] == [(THIRD, '[{"value":true}]')]
        return

    assert first.status == "waiting" and first.detail
    assert ONCHAIN in first.detail and "2027-01-16" in first.detail
    if gap.endswith("field"):
        assert field in first.detail
    assert first.recorded == () and work.rows("forward_record") == []

    arrived = utc("2027-01-18 02:00")
    observations = pl.DataFrame(
        friday + onchain_day(work.config, saturday, saturday_due, 100.0),
        schema=OBSERVATIONS_SCHEMA,
        orient="row",
    )
    snapshot(work, "S2", frame, [(BITSTAMP, FETCHED), (ONCHAIN, arrived)], observations)
    (later,) = work.check(arrived)
    assert (later.status, later.n_changed) == ("ok", 0)
    assert [(r.signal_at, r.state) for r in later.recorded] == [(THIRD, '[{"value":true}]')]


def test_daily_gap_leaves_only_its_own_week_waiting(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, state)
    fourth = THIRD + timedelta(weeks=1)
    missing = date(2027, 1, 13)
    frame = pl.concat(
        [
            bars([SECOND, THIRD, fourth], [110.0, 110.0, 110.0]),
            bitcoin_daily(SECOND - timedelta(days=6), fourth, omit=missing),
        ]
    )
    fetched = fourth + timedelta(minutes=25)
    snapshot(work, "S1", frame, [(BITSTAMP, fetched)])
    work.lock("F0001")

    (check,) = work.check(fetched)
    assert check.status == "waiting" and check.detail
    assert BITSTAMP in check.detail and "2027-01-13" in check.detail
    assert [r.signal_at for r in check.recorded] == [SECOND, fourth]
    assert [row[2] for row in work.rows("forward_record")] == [SECOND, fourth]
    assert (check.held_from, check.held_to) == (THIRD, THIRD)
    assert work.rows("forward_checks")[0][7:9] == (THIRD, THIRD)

    fifth = fourth + timedelta(weeks=1)
    daily = bitcoin_daily(SECOND - timedelta(days=6), fifth, omit=missing).filter(
        ~pl.col("label_date").is_in([date(2027, 1, 6), date(2027, 1, 27)])
    )
    frame = pl.concat([bars([SECOND, THIRD, fourth, fifth], [110.0] * 4), daily])
    fetched = fifth + timedelta(minutes=25)
    snapshot(work, "S2", frame, [(BITSTAMP, fetched)])
    (check,) = work.check(fetched)
    assert check.status == "waiting" and check.detail
    assert "2027-01-06" not in check.detail  # SECOND was already recorded.
    assert "2027-01-13" in check.detail and "2027-01-27" in check.detail
    assert (check.held_from, check.held_to) == (THIRD, fifth)
    assert work.rows("forward_checks")[-1][7:9] == (THIRD, fifth)
    assert [row[2] for row in work.rows("forward_record")] == [SECOND, fourth]


def test_gld_holiday_and_not_due_session_do_not_make_a_gap(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gld_state(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return data[GLD].select("available_at", value=pl.col("close") > 100)

    register(monkeypatch, gld_state, inputs=(GLD,))
    path = family_path(work.root, "F0001")
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("instrument: BTC", "instrument: XAU").replace(BITSTAMP, GLD), encoding="utf-8"
    )
    session = work.config.instruments["XAU"].series[GLD].session
    signal_at = utc("2027-01-22 21:30")  # Friday closes at 21:00, and is not due until 22:00.
    days = [date(2027, 1, day) for day in (15, 19, 20, 21)]
    daily = []
    for day in days:
        start, end = session_bounds(day, session)
        daily.append(
            (
                GLD,
                "1d",
                start,
                end,
                day,
                110.0,
                111.0,
                109.0,
                110.0,
                1.0,
                end + timedelta(hours=1),
                "ok",
            )
        )
    frame = pl.concat(
        [
            bars([signal_at], [110.0], series=GLD),
            pl.DataFrame(daily, schema=BARS_SCHEMA, orient="row"),
        ]
    )
    fetched = utc("2027-01-22 21:40")
    snapshot(work, "S1", frame, [(GLD, fetched)])
    work.lock("F0001")
    (check,) = work.check(fetched)
    assert check.status == "ok"
    assert [(r.signal_at, r.state) for r in check.recorded] == [(signal_at, '[{"value":true}]')]

    signal_due = utc("2027-01-22 22:00")
    next_fetch = signal_due + timedelta(minutes=1)
    now_due = pl.concat(
        [
            bars([signal_due], [110.0], series=GLD),
            pl.DataFrame(daily, schema=BARS_SCHEMA, orient="row"),
        ]
    )
    snapshot(work, "S2", now_due, [(GLD, next_fetch)])
    (waiting,) = work.check(next_fetch)
    assert waiting.status == "waiting" and waiting.detail and "2027-01-22" in waiting.detail
    assert "2027-01-18" not in waiting.detail
    assert waiting.recorded == ()


def test_unsupported_observation_source_is_an_error(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    fred = "US.macro.DGS10"
    register(monkeypatch, state, inputs=(BITSTAMP, fred))
    weekly(work, fetches=[(BITSTAMP, FETCHED), (fred, FETCHED)])
    work.lock("F0001")
    (check,) = work.check()
    assert check.status == "error" and check.detail
    assert fred in check.detail and "no completeness rule" in check.detail
    assert not check.recorded


def test_monthly_signal_needs_35_days_of_daily_bars(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(monkeypatch, state)
    path = family_path(work.root, "F0001")
    path.write_text(
        path.read_text(encoding="utf-8").replace("timeframe: 1w", "timeframe: 1M"), encoding="utf-8"
    )
    signal_at = utc("2027-02-01 00:05")
    first = signal_at - timedelta(days=34)
    missing = date(2026, 12, 28)  # Due on day 35, far outside the last week.
    monthly = bars([signal_at], [110.0], timeframe="1M")
    fetched = signal_at + timedelta(minutes=25)
    snapshot(
        work,
        "S1",
        pl.concat([monthly, bitcoin_daily(first, signal_at, omit=missing)]),
        [(BITSTAMP, fetched)],
    )
    work.lock("F0001")
    (waiting,) = work.check(fetched)
    assert waiting.status == "waiting" and waiting.detail and "2026-12-28" in waiting.detail
    assert waiting.recorded == ()

    snapshot(
        work, "S2", pl.concat([monthly, bitcoin_daily(first, signal_at)]), [(BITSTAMP, fetched)]
    )
    (complete,) = work.check(fetched)
    assert complete.status == "ok"
    assert [r.signal_at for r in complete.recorded] == [signal_at]


@pytest.mark.parametrize("exception", [pl.exceptions.PanicException, KeyboardInterrupt, SystemExit])
def test_only_polars_panic_is_caught_among_base_exceptions(
    work: Workspace, monkeypatch: pytest.MonkeyPatch, exception: type[BaseException]
) -> None:
    def fails(_: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        raise exception("deliberate signal failure")

    register(monkeypatch, fails)
    register(monkeypatch, event, kind="event")
    weekly(work)
    work.lock("F0001", "F0003")
    if exception in (KeyboardInterrupt, SystemExit):
        with pytest.raises(exception, match="deliberate signal failure"):
            work.check()
        assert work.rows("forward_checks") == []
    else:
        failed, *others = work.check()
        assert (
            failed.status == "error"
            and failed.detail
            and "deliberate signal failure" in failed.detail
        )
        assert [(c.status, c.n_recorded) for c in others] == [("ok", 2), ("ok", 2)]


@pytest.mark.parametrize("cutoff", ["lock", "holdout"])
def test_historical_nan_does_not_poison_eligible_rows(
    work: Workspace, monkeypatch: pytest.MonkeyPatch, cutoff: str
) -> None:
    def historical_nan(data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        return state(data).with_columns(
            extra=pl.when(pl.col("available_at") == invalid).then(float("nan")).otherwise(1.0)
        )

    invalid = FIRST if cutoff == "lock" else HOLDOUT_END - timedelta(microseconds=1)
    register(monkeypatch, historical_nan)
    frame = pl.concat(
        [
            bars([invalid, SECOND, THIRD], [90.0, 110.0, 90.0]),
            bitcoin_daily(SECOND - timedelta(days=6), THIRD),
        ]
    )
    snapshot(work, "S1", frame, [(BITSTAMP, FETCHED)])
    work.lock("F0001", at=LOCKED if cutoff == "lock" else utc("2025-06-01"))
    (check,) = work.check()
    assert check.status == "ok"
    assert [r.signal_at for r in check.recorded] == [SECOND, THIRD]


def test_short_dotenv_topic_does_not_match_signal_state(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    (work.root / ".env").write_text("NTFY_TOPIC=true\n", encoding="utf-8")
    register(monkeypatch, state)
    weekly(work)
    work.lock("F0001")
    (check,) = work.check()
    assert check.status == "ok"
    assert check.recorded[0].state == '[{"value":true}]'


def test_detail_redacts_unrecognized_dotenv_keys_and_preserves_short_values(
    work: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    credential = "synthetic-unrecognized-credential"
    (work.root / ".env").write_text(
        f'UNKNOWN_KEY="{credential}"\nNTFY_TOPIC=fail\n', encoding="utf-8"
    )

    def fails(_: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
        raise ValueError(f"signal failed using {credential}")

    register(monkeypatch, fails)
    weekly(work)
    work.lock("F0001")
    (check,) = work.check()
    assert check.status == "error"
    assert check.detail == "ValueError: signal failed using ***"
    assert credential not in repr(work.rows("forward_checks"))
