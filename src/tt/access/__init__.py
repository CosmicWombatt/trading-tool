"""Mode-checked access to a pinned curated snapshot."""

import json
import re
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import polars as pl

from tt.config import load_settings
from tt.paths import find_repo_root
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA
from tt.store.snapshot import read_current

# The holdout dates always come from this repository's config, never from a caller's data root.
_REPO_ROOT = find_repo_root(Path(__file__).parent)


class HoldoutError(PermissionError):
    """The requested read would exceed the mode's holdout boundary."""


class DataAccess:
    def __init__(self, mode: str, data_root: Path, snapshot_id: str | None = None) -> None:
        if mode == "confirm":
            raise NotImplementedError("confirm mode arrives in Phase 2.1 task 4")
        if mode not in ("dev", "live"):
            raise ValueError(f"Unknown data access mode: {mode!r}")
        if (
            snapshot_id is not None
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", snapshot_id) is None
        ):
            raise ValueError(f"Invalid snapshot id: {snapshot_id!r}")

        self._mode = mode
        self._settings = load_settings(_REPO_ROOT) if mode == "dev" else None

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
    def holdout(self) -> tuple[datetime, datetime]:
        """Return the holdout's inclusive start and exclusive end in UTC."""
        settings = self._settings or load_settings(_REPO_ROOT)
        return (
            datetime.combine(settings.holdout_start, time.min, tzinfo=UTC),
            datetime.combine(settings.holdout_end + timedelta(days=1), time.min, tzinfo=UTC),
        )

    def bars(self, series_id: str | None = None, timeframe: str | None = None) -> pl.DataFrame:
        bars = self._scan_bars(series_id, timeframe)
        if self._mode == "dev":
            # bar_end is a backstop in case a bar's available_at was set too early.
            holdout_start = self.holdout[0]
            bars = bars.filter(
                (pl.col("available_at") < holdout_start) & (pl.col("bar_end") <= holdout_start)
            )
        return bars.collect()

    def outcome_bars(
        self, series_id: str, timeframe: str, after: datetime, until: datetime
    ) -> pl.DataFrame:
        """Return bars ending within the requested window, subject to holdout rules."""
        if after.utcoffset() is None or until.utcoffset() is None:
            raise ValueError("after and until must be timezone-aware")
        after, until = after.astimezone(UTC), until.astimezone(UTC)
        if after >= until:
            raise ValueError("after must be earlier than until")

        holdout_start, holdout_end = self.holdout
        if self._mode == "dev" and until > holdout_start:
            raise HoldoutError("Outcome window extends past the dev cutoff")
        if self._mode == "live" and until > holdout_start and after < holdout_end:
            raise HoldoutError("Outcome window overlaps the holdout")

        bars = (
            self._scan_bars(series_id, timeframe)
            .filter((pl.col("bar_end") > after) & (pl.col("bar_end") <= until))
            .select(BARS_SCHEMA.names())
            .sort("bar_start")
            .collect()
        )
        if self._mode == "live":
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
        return observations.collect()

    def quality(self) -> dict:
        if self._mode == "dev":
            raise HoldoutError("Quality reports are available only in live mode")
        return self._read_quality()

    def _read_quality(self) -> dict:
        return json.loads((self._path / "quality.json").read_bytes())
