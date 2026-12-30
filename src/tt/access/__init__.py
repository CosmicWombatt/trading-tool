"""Mode-checked access to a pinned curated snapshot."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, time, timedelta
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

import duckdb
import polars as pl

from tt.config import Settings, load_settings
from tt.paths import find_repo_root
from tt.registry import _connect
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA
from tt.store.snapshot import read_current

if TYPE_CHECKING:
    from tt.registry.confirm import ConfirmGrant

# The holdout dates always come from this repository's config, never from a caller's data root.
_REPO_ROOT = find_repo_root(Path(__file__).parent)


def load_holdout_settings() -> Settings:
    """Load the repository settings that define the shared holdout boundaries."""
    return load_settings(_REPO_ROOT)


class HoldoutError(PermissionError):
    """The requested read would exceed the mode's holdout boundary."""


def _registry_has(db_path: Path, query: str, params: list[str]) -> bool:
    try:
        with _connect(db_path, read_only=True) as connection:
            return connection.execute(query, params).fetchone() is not None
    except duckdb.Error:
        # An unavailable registry cannot authorize holdout access.
        return False


def _grant_secret_hash(grant: ConfirmGrant) -> str:
    """Bind the secret to the checked run metadata and holdout window."""
    inputs = grant._inputs
    parts = [grant.secret]
    if inputs is not None:
        parts.extend(
            (
                inputs.snapshot_id,
                inputs.git_commit,
                inputs.config_hash,
                inputs.holdout.holdout_start.isoformat(),
                inputs.holdout.holdout_end.isoformat(),
                inputs.family_sha256,
                repr(inputs.family),
                repr(inputs.config),
            )
        )
    return sha256("\0".join(parts).encode()).hexdigest()


class DataAccess:
    def __init__(
        self,
        mode: str,
        data_root: Path,
        snapshot_id: str | None = None,
        *,
        grant: ConfirmGrant | None = None,
        family_id: str | None = None,
    ) -> None:
        if mode not in ("dev", "confirm", "live"):
            raise ValueError(f"Unknown data access mode: {mode!r}")
        if grant is not None and mode != "confirm":
            raise ValueError("A grant is only accepted in confirm mode")
        if family_id is not None and mode != "live":
            raise ValueError("A family id is only accepted in live mode")

        self._mode = mode
        self._db_path = data_root / "tt.duckdb"
        self._grant = grant
        self._family_id = family_id
        if mode == "confirm":
            from tt.registry.confirm import ConfirmGrant

            if not isinstance(grant, ConfirmGrant):
                raise HoldoutError("Confirm mode requires a registry-recorded ConfirmGrant")
            self._require_active_grant()

        if (
            snapshot_id is not None
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", snapshot_id) is None
        ):
            raise ValueError(f"Invalid snapshot id: {snapshot_id!r}")

        if grant is not None and grant._inputs is not None:
            if snapshot_id is None:
                snapshot_id = grant._inputs.snapshot_id
            elif snapshot_id != grant._inputs.snapshot_id:
                raise HoldoutError("Confirm mode must read the snapshot the grant was opened on")
            self._settings = grant._inputs.holdout
        else:
            self._settings = load_holdout_settings() if mode != "live" else None

        pinned_id = snapshot_id
        if pinned_id is None:
            pinned_id = read_current(data_root)
            if not pinned_id:
                raise FileNotFoundError(f"No live snapshot at {data_root / 'curated/CURRENT'}")

        path = data_root / "curated/snapshots" / pinned_id
        if snapshot_id is not None and (path.is_symlink() or not (path / "quality.json").is_file()):
            raise FileNotFoundError(f"No curated snapshot with id {pinned_id!r}")
        self._snapshot_id = pinned_id
        self._path = path

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def snapshot_id(self) -> str:
        return self._snapshot_id

    @property
    def data_root(self) -> Path:
        return self._db_path.parent

    @property
    def holdout(self) -> tuple[datetime, datetime]:
        """Return the holdout's inclusive start and exclusive end in UTC."""
        settings = self._settings or load_holdout_settings()
        return (
            datetime.combine(settings.holdout_start, time.min, tzinfo=UTC),
            datetime.combine(settings.holdout_end + timedelta(days=1), time.min, tzinfo=UTC),
        )

    def bars(self, series_id: str | None = None, timeframe: str | None = None) -> pl.DataFrame:
        self._require_active_grant()
        bars = self._scan_bars(series_id, timeframe)
        if self._mode != "live":
            # bar_end is a backstop in case a bar's available_at was set too early.
            start, end = self.holdout
            cutoff = start if self._mode == "dev" else end
            bars = bars.filter((pl.col("available_at") < cutoff) & (pl.col("bar_end") <= cutoff))
        return bars.collect()

    def hide_holdout(
        self,
        items: pl.DataFrame,
        *,
        signal: str,
        params: Mapping[object, object],
        series_id: str,
        timeframe: str,
    ) -> pl.DataFrame:
        """Keep overlay items visible to this mode and locked family variant."""
        start, end = self.holdout
        overlaps = (pl.col("bar_start") < end) & (pl.col("bar_end") > start)
        released_in_holdout = pl.col("available_at").is_between(start, end, closed="left")
        visible = items.filter(~(overlaps | released_in_holdout))
        if visible.height != items.height and self._overlay_is_confirmed(
            signal, params, series_id, timeframe
        ):
            return items
        return visible

    def _overlay_is_confirmed(
        self, signal: str, params: Mapping[object, object], series_id: str, timeframe: str
    ) -> bool:
        family_id = self._family_id
        if self._mode != "live" or family_id is None:
            return False

        from tt.registry.families import FamilyError, _parse_locked_family

        try:
            if not self._db_path.is_file():
                return False
            with _connect(self._db_path, read_only=True) as connection:
                row = connection.execute(
                    "SELECT yaml, sha256 FROM families "
                    "WHERE family_id = ? AND confirmed_at IS NOT NULL",
                    [family_id],
                ).fetchone()
            if row is None:
                return False
            contents, locked_hash = row
            if sha256(contents.encode("utf-8")).hexdigest() != locked_hash:
                return False
            family = _parse_locked_family(family_id, contents)
        except (duckdb.Error, OSError, FamilyError, RecursionError):
            return False

        return (
            family.signal == signal
            and family.timeframe == timeframe
            and family.outcome["series"] == series_id
            and any(variant.params == params for variant in family.variants)
        )

    def outcome_bars(
        self, series_id: str, timeframe: str, after: datetime, until: datetime
    ) -> pl.DataFrame:
        """Return bars ending within the requested window, subject to holdout rules."""
        if after.utcoffset() is None or until.utcoffset() is None:
            raise ValueError("after and until must be timezone-aware")
        after, until = after.astimezone(UTC), until.astimezone(UTC)
        if after >= until:
            raise ValueError("after must be earlier than until")

        self._require_active_grant()
        holdout_start, holdout_end = self.holdout
        if self._mode == "dev" and until > holdout_start:
            raise HoldoutError("Outcome window extends past the dev cutoff")
        if self._mode == "confirm" and until > holdout_end:
            raise HoldoutError("Outcome window extends past the confirm cutoff")
        guard_live = self._mode == "live" and not self._family_is_confirmed()
        if guard_live and until > holdout_start and after < holdout_end:
            raise HoldoutError("Outcome window overlaps the holdout")

        bars = (
            self._scan_bars(series_id, timeframe)
            .filter((pl.col("bar_end") > after) & (pl.col("bar_end") <= until))
            .select(BARS_SCHEMA.names())
            .sort("bar_start")
            .collect()
        )
        if guard_live:
            overlaps = (pl.col("bar_start") < holdout_end) & (pl.col("bar_end") > holdout_start)
            if not bars.filter(overlaps).is_empty():
                raise HoldoutError("An outcome bar overlaps the holdout")
        return bars

    def _scan_bars(self, series_id: str | None, timeframe: str | None) -> pl.LazyFrame:
        bars = pl.scan_parquet(self._path / "bars.parquet")
        if series_id is not None:
            bars = bars.filter(pl.col("series_id") == series_id)
        if timeframe is not None:
            bars = bars.filter(pl.col("timeframe") == timeframe)
        return bars

    def observations(self, series_id: str | None = None, field: str | None = None) -> pl.DataFrame:
        self._require_active_grant()
        path = self._path / "observations.parquet"
        if not path.exists() and "observations" not in self._read_quality():
            return pl.DataFrame(schema=OBSERVATIONS_SCHEMA)
        observations = pl.scan_parquet(path)
        if series_id is not None:
            observations = observations.filter(pl.col("series_id") == series_id)
        if field is not None:
            observations = observations.filter(pl.col("field") == field)
        if self._mode == "dev":
            observations = observations.filter(pl.col("available_at") < self.holdout[0])
        elif self._mode == "confirm":
            observations = observations.filter(pl.col("available_at") < self.holdout[1])
        return observations.collect()

    def quality(self) -> dict:
        if self._mode != "live":
            raise HoldoutError("Quality reports are available only in live mode")
        return self._read_quality()

    def _read_quality(self) -> dict:
        return json.loads((self._path / "quality.json").read_bytes())

    def _require_active_grant(self) -> None:
        grant = self._grant
        if grant is not None and not _registry_has(
            self._db_path,
            """
            SELECT 1 FROM holdout_events JOIN families USING (family_id)
            WHERE family_id = ? AND grant_id = ? AND sha256 = ? AND confirmed_at IS NULL
                AND secret_sha256 = ?
            """,
            [
                grant.family_id,
                grant.grant_id,
                grant.family_sha256,
                _grant_secret_hash(grant),
            ],
        ):
            raise HoldoutError("The confirm grant does not match an open holdout event")

    def _family_is_confirmed(self) -> bool:
        return self._family_id is not None and _registry_has(
            self._db_path,
            "SELECT 1 FROM families WHERE family_id = ? AND confirmed_at IS NOT NULL",
            [self._family_id],
        )


def holdout_gaps(
    data_root: Path,
    snapshot_id: str,
    bar_inputs: Iterable[tuple[str, str]],
    observation_inputs: Iterable[str],
) -> list[str]:
    """Report holdout coverage from identifier and timestamp columns only."""
    access = DataAccess("dev", data_root, snapshot_id)
    start, end = access.holdout
    limits = {"1d": timedelta(days=10), "1w": timedelta(days=14), "1M": timedelta(days=45)}
    problems = []
    metadata = pl.scan_parquet(access._path / "bars.parquet", glob=False).select(
        "series_id", "timeframe", "bar_start", "bar_end"
    )
    for series, timeframe in sorted(set(bar_inputs)):
        spans = (
            metadata.filter(
                (pl.col("series_id") == series)
                & (pl.col("timeframe") == timeframe)
                & (pl.col("bar_start") < end)
                & (pl.col("bar_end") > start)
                & (pl.col("bar_end") <= end)
                & (pl.col("bar_start") < pl.col("bar_end"))
            )
            .select("bar_start", "bar_end")
            .sort("bar_start")
            .collect()
        )
        label = f"{series} ({timeframe})"
        if spans.is_empty():
            problems.append(f"{label} has no complete bars from {start.date()} to {end.date()}")
            continue
        covered_until = start
        for first, last in spans.iter_rows():
            if first - covered_until > limits[timeframe]:
                problems.append(f"{label} has a gap from {covered_until.date()} to {first.date()}")
            covered_until = max(covered_until, last)
        if end - covered_until > limits[timeframe]:
            problems.append(f"{label} ends on {covered_until.date()}, before {end.date()}")

    release_series = sorted(set(observation_inputs))
    if release_series:
        # A series can go on publishing after one of its fields has stopped.
        releases = (
            pl.scan_parquet(access._path / "observations.parquet", glob=False)
            .select("series_id", "field", "available_at")
            .filter(pl.col("series_id").is_in(release_series) & (pl.col("available_at") < end))
            .unique()
            .sort("available_at")
            .collect()
        )
        for series in release_series:
            fields = releases.filter(pl.col("series_id") == series)
            if fields.is_empty():
                problems.append(f"{series} has no observation available before {start.date()}")
            for (field,), rows in sorted(fields.partition_by("field", as_dict=True).items()):
                label = f"{series} ({field})"
                times: list[datetime] = rows["available_at"].to_list()
                if times[0] >= start:
                    problems.append(f"{label} has no observation available before {start.date()}")
                spacing = (
                    median((right - left).total_seconds() for left, right in pairwise(times))
                    if len(times) > 1
                    else 0.0
                )
                max_age = max(timedelta(days=10).total_seconds(), 3 * spacing)
                if times[-1] < start or (end - times[-1]).total_seconds() > max_age:
                    problems.append(
                        f"{label} was last available on {times[-1].date()}, before {end.date()}"
                    )
    return problems


def access_for(
    initiator: str,
    mode: str,
    data_root: Path,
    snapshot_id: str | None = None,
    *,
    grant: ConfirmGrant | None = None,
    family_id: str | None = None,
) -> DataAccess:
    if initiator not in ("owner", "codex", "ai"):
        raise ValueError(f"Unknown access initiator: {initiator!r}")
    if mode == "confirm" and initiator != "owner":
        raise PermissionError("Confirm mode is only available to the owner")
    return DataAccess(mode, data_root, snapshot_id, grant=grant, family_id=family_id)
