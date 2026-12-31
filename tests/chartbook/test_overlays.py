from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copytree, ignore_patterns

import polars as pl
import pytest

from tt.access import DataAccess
from tt.chartbook.overlays import (
    CycleLow,
    Overlay,
    OverlayChoice,
    SignalPoint,
    build_overlay,
    overlay_choices,
    overlay_label,
)
from tt.config import Config, load_config
from tt.registry import Registry
from tt.registry.families import Family, family_path, load_family, lock_family, trial_sha256
from tt.registry.reads import RegistryReader
from tt.signals import SignalError
from tt.store import snapshot
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA

SERIES = "BTC.spot.bitstamp"
ONCHAIN = "BTC.onchain.coinmetrics"
RANGE = "donalt.range_reclaim@1"
CYCLE = "camel.cycle_low_window@1"
CHECK = "check.realised_price_filter@1"
DELAY = timedelta(minutes=5)
NOW = datetime(2026, 12, 30, tzinfo=UTC)


def utc(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp).replace(tzinfo=UTC)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    source = Path(__file__).parents[2] / "config"
    copytree(source, tmp_path / "config", ignore=ignore_patterns("families"))
    destination = tmp_path / "config/families"
    destination.mkdir()
    for path in (source / "families").glob("*.yaml"):
        contents = path.read_text(encoding="utf-8")
        contents = (
            contents.replace(
                "range_weeks: 6, reclaim_within_weeks: 8", "range_weeks: 2, reclaim_within_weeks: 2"
            )
            .replace("max_bars: 13", "max_bars: 3")
            .replace("min_past_cycles: 10", "min_past_cycles: 2")
        )
        (destination / path.name).write_text(contents, encoding="utf-8")
    return tmp_path


@pytest.fixture
def config(repo: Path) -> Config:
    return load_config(repo)


def publish(
    repo: Path,
    bars: pl.DataFrame,
    observations: pl.DataFrame | None = None,
    *,
    sid: str = "S1",
) -> DataAccess:
    root = repo / "data"
    path = root / "curated/snapshots" / sid
    path.mkdir(parents=True)
    bars.write_parquet(path / "bars.parquet")
    if observations is not None:
        observations.write_parquet(path / "observations.parquet")
    (path / "quality.json").write_text('{"issues":[],"cross_checks":[]}', encoding="utf-8")
    snapshot.publish(root, sid)
    return DataAccess("live", root)


def bars(start: datetime, timeframe: str, prices: list[tuple[float, float, float]]) -> pl.DataFrame:
    period = timedelta(days=7 if timeframe == "1w" else 1)
    rows = []
    for i, (high, low, close) in enumerate(prices):
        first, last = start + i * period, start + (i + 1) * period
        rows.append(
            {
                "series_id": SERIES,
                "timeframe": timeframe,
                "bar_start": first,
                "bar_end": last,
                "label_date": first.date(),
                "open": close,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1.0,
                "available_at": last + DELAY,
                "quality": "ok",
            }
        )
    return pl.DataFrame(rows, schema=BARS_SCHEMA)


def range_bars(event: str = "2021-09-27") -> pl.DataFrame:
    return bars(
        utc(event) - timedelta(weeks=3),
        "1w",
        [(110, 100, 105), (112, 101, 106), (104, 94, 95), (103, 93, 102)],
    )


def cycle_bars(start: datetime) -> pl.DataFrame:
    lows = [100 + 2 * min(abs(day - index) for index in (20, 50, 90)) for day in range(150)]
    return bars(start, "1d", [(low + 2, low, low + 1) for low in lows])


def check_inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    prices = bars(
        utc("2021-02-22"), "1w", [(close + 1, close - 1, close) for close in (90, 110, 103, 103)]
    )
    rows = []
    for stamp, price in (("2021-03-01 12:00", 100), ("2021-03-16 00:00", 104)):
        release = utc(stamp)
        period = (release - timedelta(days=1)).date()
        rows.append(
            {
                "series_id": ONCHAIN,
                "field": "realised_price_derived",
                "period_date": period,
                "period_end": period,
                "vintage": release.date(),
                "value": price,
                "available_at": release,
                "estimated": False,
                "quality": "ok",
            }
        )
    return prices, pl.DataFrame(rows, schema=OBSERVATIONS_SCHEMA)


def choice(repo: Path, signal: str) -> OverlayChoice:
    timeframe = "1d" if signal == CYCLE else "1w"
    return next(item for item in overlay_choices(repo, SERIES, timeframe) if item.signal == signal)


def test_choices_match_series_timeframe_and_overlay(repo: Path) -> None:
    path = family_path(repo, "F0003")
    contents = path.read_text(encoding="utf-8")
    (path.parent / "F0004-other-series.yaml").write_text(
        contents.replace("F0003", "F0004").replace(SERIES, "BTC.spot.coinbase"),
        encoding="utf-8",
    )
    (path.parent / "F0005-no-overlay.yaml").write_text(
        contents.replace("F0003", "F0005").replace(RANGE, "test.no_overlay@1"),
        encoding="utf-8",
    )
    assert overlay_choices(repo, SERIES, "1w") == [
        OverlayChoice("F0001", "v1", CHECK, {}, SERIES, "1w", 4, None),
        OverlayChoice(
            "F0003",
            "v1",
            RANGE,
            {"range_weeks": 2, "reclaim_within_weeks": 2},
            SERIES,
            "1w",
            3,
            None,
        ),
        OverlayChoice(
            "F0003",
            "v2",
            RANGE,
            {"range_weeks": 8, "reclaim_within_weeks": 8},
            SERIES,
            "1w",
            3,
            None,
        ),
    ]
    assert [(item.family_id, item.variant_id) for item in overlay_choices(repo, SERIES, "1d")] == [
        ("F0002", "v1"),
        ("F0002", "v2"),
    ]
    assert overlay_choices(repo, SERIES, "1M") == []


def test_range_reclaim_at_cutoff(repo: Path, config: Config) -> None:
    access = publish(repo, range_bars())
    selected = choice(repo, RANGE)
    assert build_overlay(access, config, selected, utc("2021-10-04 00:04")) == Overlay(
        selected,
        (),
        (),
    )
    assert build_overlay(access, config, selected, utc("2021-10-04 00:05")) == Overlay(
        selected,
        (
            SignalPoint(
                utc("2021-10-04 00:05"),
                utc("2021-09-27"),
                utc("2021-10-04"),
                True,
                (("range_high", 112), ("reclaim_bar_low", 93)),
                None,
                utc("2021-10-25"),
            ),
        ),
        (),
    )


def test_range_reclaim_keeps_the_event_bar_at_tied_releases(repo: Path, config: Config) -> None:
    released = utc("2021-10-04 00:05")
    tied = range_bars().with_columns(
        pl.when(pl.col("bar_start") >= utc("2021-09-20"))
        .then(pl.lit(released))
        .otherwise(pl.col("available_at"))
        .alias("available_at")
    )
    access = publish(repo, tied.reverse())
    (point,) = build_overlay(access, config, choice(repo, RANGE), released).signals
    assert point.bar_start == utc("2021-09-27")
    assert point.signal_at == released


@pytest.mark.parametrize(
    ("event", "expiry"),
    [
        ("2021-12-20", "2022-01-17"),
        ("2021-12-27", None),
        ("2022-06-06", None),
        ("2025-12-22", None),
        ("2025-12-29", None),
        ("2026-01-05", "2026-02-02"),
    ],
)
def test_range_reclaim_holdout_boundaries(
    repo: Path,
    config: Config,
    event: str,
    expiry: str | None,
) -> None:
    result = build_overlay(publish(repo, range_bars(event)), config, choice(repo, RANGE), NOW)
    assert [point.expiry for point in result.signals] == ([] if expiry is None else [utc(expiry)])


def test_holdout_overlay_requires_completed_confirmation(repo: Path, config: Config) -> None:
    access = publish(repo, range_bars("2022-06-06"))
    # Publish a different current snapshot to ensure the overlay preserves the caller's pin.
    publish(repo, range_bars(), sid="S2")
    selected = choice(repo, RANGE)
    registry = Registry(repo / "data/tt.duckdb")

    assert not build_overlay(access, config, selected, NOW).signals
    lock_family(registry, repo, "F0003", NOW)
    assert not build_overlay(access, config, selected, NOW).signals
    with registry._connection() as conn:
        conn.execute("INSERT INTO holdout_events VALUES ('F0003', 'grant', ?, [], 'hash')", [NOW])
    assert not build_overlay(access, config, selected, NOW).signals
    mark_confirmed(registry)
    assert len(build_overlay(access, config, selected, NOW).signals) == 1
    for other in (
        replace(selected, params={"range_weeks": 1, "reclaim_within_weeks": 2}),
        replace(selected, family_id="F0004"),
    ):
        assert not build_overlay(access, config, other, NOW).signals
    dev = DataAccess("dev", repo / "data", access.snapshot_id)
    assert not build_overlay(dev, config, selected, NOW).signals

    path = repo / "data/tt.duckdb"
    path.unlink()
    assert not build_overlay(access, config, selected, NOW).signals
    path.write_bytes(b"not a database")
    assert not build_overlay(access, config, selected, NOW).signals


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (RANGE, "donalt.range_reclaim@2"),
        ("timeframe: 1w", "timeframe: 1d"),
        (SERIES, "BTC.spot.coinbase"),
    ],
)
def test_overlay_checks_locked_definition(repo: Path, config: Config, old: str, new: str) -> None:
    selected = choice(repo, RANGE)
    path = family_path(repo, selected.family_id)
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    access = publish(repo, range_bars("2022-06-06"))
    registry = Registry(repo / "data/tt.duckdb")
    lock_family(registry, repo, selected.family_id, NOW)
    mark_confirmed(registry)
    assert not build_overlay(access, config, selected, NOW).signals


def test_unknown_version_raises(repo: Path, config: Config) -> None:
    access = publish(repo, range_bars())
    selected = replace(choice(repo, RANGE), signal="donalt.range_reclaim@99")
    with pytest.raises(SignalError, match="unknown signal"):
        build_overlay(access, config, selected, NOW)


def test_cycle_lows_and_window(repo: Path, config: Config) -> None:
    access = publish(repo, cycle_bars(utc("2021-01-01")))
    selected = choice(repo, CYCLE)
    lows = tuple(
        CycleLow(
            start,
            start + timedelta(days=1),
            100,
            start + timedelta(days=16) + DELAY,
            start + timedelta(days=15),
        )
        for start in map(utc, ("2021-01-21", "2021-02-20", "2021-04-01"))
    )
    assert build_overlay(access, config, selected, NOW) == Overlay(
        selected,
        (
            SignalPoint(
                utc("2021-04-17 00:05"),
                utc("2021-04-16"),
                utc("2021-04-17"),
                True,
                (("cycle_low", 100),),
                (utc("2021-05-03"), utc("2021-05-10")),
                utc("2021-05-25"),
            ),
        ),
        lows,
    )
    assert lows[0].confirmed_at == utc("2021-02-06 00:05")
    assert build_overlay(access, config, selected, utc("2021-04-17 00:04")) == Overlay(
        selected,
        (),
        lows[:2],
    )


def test_cycle_window_keeps_the_confirming_bar_at_tied_releases(repo: Path, config: Config) -> None:
    released = utc("2021-04-18 00:05")
    prices = cycle_bars(utc("2021-01-01")).with_columns(
        pl.when(pl.col("bar_start") == utc("2021-04-16"))
        .then(pl.lit(released))
        .otherwise(pl.col("available_at"))
        .alias("available_at")
    )
    (point,) = build_overlay(publish(repo, prices), config, choice(repo, CYCLE), released).signals
    assert point.bar_start == utc("2021-04-16")
    assert point.signal_at == released
    assert point.levels == (("cycle_low", 100),)


@pytest.mark.parametrize("low", ["2021-12-20", "2025-12-20"])
def test_cycle_low_and_issuing_bar_are_filtered_separately(
    repo: Path,
    config: Config,
    low: str,
) -> None:
    access = publish(repo, cycle_bars(utc(low) - timedelta(days=90)))
    result = build_overlay(access, config, choice(repo, CYCLE), NOW)
    if low == "2021-12-20":
        assert [item.bar_start for item in result.lows] == [utc("2021-10-11"), utc("2021-11-10")]
        assert not result.signals
    else:
        assert not result.lows
        assert len(result.signals) == 1
        (window,) = result.signals
        assert window.bar_start == utc("2026-01-04")
        assert window.signal_at == utc("2026-01-05 00:05")
        assert window.levels == ()


def test_realised_price_states(repo: Path, config: Config) -> None:
    access = publish(repo, *check_inputs())
    result = build_overlay(access, config, choice(repo, CHECK), NOW)
    assert not result.lows
    assert result.signals == tuple(
        SignalPoint(
            start + timedelta(weeks=1) + DELAY,
            start,
            start + timedelta(weeks=1),
            state,
            (("realised_price", price),),
            None,
            start + timedelta(weeks=5),
        )
        for start, state, price in (
            (utc("2021-03-01"), True, 100),
            (utc("2021-03-08"), True, 100),
            (utc("2021-03-15"), False, 104),
        )
    )
    assert result.signals[0].expiry == utc("2021-04-05")


def test_hidden_state_rows_cannot_affect_visible_points_or_errors(
    repo: Path, config: Config
) -> None:
    prices, observations = check_inputs()
    selected = choice(repo, CHECK)
    visible = build_overlay(publish(repo, prices, observations), config, selected, NOW)
    hidden = range_bars("2022-06-06").with_columns(
        available_at=pl.lit(utc("2022-06-13 00:05")),
    )
    access = publish(repo, pl.concat([prices, hidden]), observations, sid="S2")
    assert build_overlay(access, config, selected, NOW) == visible


@pytest.mark.parametrize("signal", [RANGE, CYCLE, CHECK])
def test_overlay_lookahead(repo: Path, config: Config, signal: str) -> None:
    if signal == CHECK:
        prices, observations = check_inputs()
    else:
        prices = range_bars() if signal == RANGE else cycle_bars(utc("2021-01-01"))
        observations = None
    access = publish(repo, prices, observations)
    selected = choice(repo, signal)
    full = build_overlay(access, config, selected, NOW)
    releases: set[datetime] = set(prices["available_at"])
    if observations is not None:
        releases.update(observations["available_at"])
    for release in sorted(releases):
        for cutoff in (release - timedelta(microseconds=1), release):
            assert build_overlay(access, config, selected, cutoff) == Overlay(
                selected,
                tuple(point for point in full.signals if point.signal_at <= cutoff),
                tuple(low for low in full.lows if low.confirmed_at <= cutoff),
            )


def mark_confirmed(registry: Registry) -> None:
    with registry._connection() as conn:
        conn.execute("UPDATE families SET confirmed_at = ? WHERE family_id = 'F0003'", [NOW])


def record_verdict(
    registry: Registry,
    family: Family,
    attempt: str,
    stage: str,
    verdict: str,
    *,
    trial: str | None = None,
    decided_at: datetime = NOW,
) -> None:
    variant = family.variants[0]
    trial = trial if trial is not None else trial_sha256(family, variant)
    mode = {"dev": "dev", "confirm": "confirm", "forward": "live"}[stage]
    with registry._connection() as conn:
        conn.execute(
            """
            INSERT INTO runs (
                attempt_id, run_key, family_id, family_sha256, variant_id, trial_sha256, mode,
                start, "end", git_commit, git_dirty, snapshot_id, config_hash, seed, initiator,
                status, started_at, finished_at
            ) VALUES (?, ?, ?, 'family-hash', ?, ?, ?, '2021-01-01', '2021-12-31',
                'revision', FALSE, 'S1', 'config-hash', 1, 'owner', 'ok', ?, ?)
            """,
            [attempt, attempt, family.id, variant.id, trial, mode, decided_at, decided_at],
        )
        conn.execute(
            """
            INSERT INTO verdicts (family_id, variant_id, stage, verdict, attempt_id, decided_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [family.id, variant.id, stage, verdict, attempt, decided_at],
        )


def test_overlay_label_uses_current_trial_and_visible_advanced_stage(repo: Path) -> None:
    registry = Registry(repo / "data/tt.duckdb")
    reader = RegistryReader(registry, "live")
    family = load_family(family_path(repo, "F0003"))
    variant = family.variants[0]
    lock_family(registry, repo, family.id, NOW)
    assert overlay_label(reader, family, variant) == "unvalidated"
    record_verdict(registry, family, "old-trial", "dev", "supported", trial="old")
    assert overlay_label(reader, family, variant) == "unvalidated"
    record_verdict(registry, family, "first", "dev", "not_supported")
    assert overlay_label(reader, family, variant) == "unvalidated (dev: not supported)"
    record_verdict(
        registry,
        family,
        "second",
        "dev",
        "supported",
        decided_at=NOW + timedelta(days=1),
    )
    assert overlay_label(reader, family, variant) == "supported (dev)"
    record_verdict(registry, family, "confirm", "confirm", "not_supported")
    assert overlay_label(reader, family, variant) == "supported (dev)"
    mark_confirmed(registry)
    assert overlay_label(reader, family, variant) == "unvalidated (confirm: not supported)"
    assert overlay_label(RegistryReader(registry, "dev"), family, variant) == "supported (dev)"
    record_verdict(registry, family, "forward", "forward", "supported")
    assert overlay_label(reader, family, variant) == "supported (forward)"
