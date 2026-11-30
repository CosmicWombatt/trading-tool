"""Mode-checked access to a pinned curated snapshot."""

import json
from pathlib import Path

import polars as pl

from tt.store.curate import OBSERVATIONS_SCHEMA
from tt.store.snapshot import read_current


class DataAccess:
    def __init__(self, mode: str, data_root: Path) -> None:
        if mode in ("dev", "confirm"):
            raise NotImplementedError("dev and confirm modes arrive in Phase 2")
        if mode != "live":
            raise ValueError(f"Unknown data access mode: {mode!r}")

        snapshot_id = read_current(data_root)
        if not snapshot_id:
            raise FileNotFoundError(f"No live snapshot at {data_root / 'curated/CURRENT'}")
        self._snapshot_id = snapshot_id
        self._path = data_root / "curated/snapshots" / snapshot_id

    @property
    def snapshot_id(self) -> str:
        return self._snapshot_id

    def bars(self, series_id: str | None = None, timeframe: str | None = None) -> pl.DataFrame:
        bars = pl.scan_parquet(self._path / "bars.parquet")
        if series_id is not None:
            bars = bars.filter(pl.col("series_id") == series_id)
        if timeframe is not None:
            bars = bars.filter(pl.col("timeframe") == timeframe)
        return bars.collect()

    def observations(self, series_id: str | None = None, field: str | None = None) -> pl.DataFrame:
        path = self._path / "observations.parquet"
        if not path.exists() and "observations" not in self.quality():
            return pl.DataFrame(schema=OBSERVATIONS_SCHEMA)
        observations = pl.scan_parquet(path)
        if series_id is not None:
            observations = observations.filter(pl.col("series_id") == series_id)
        if field is not None:
            observations = observations.filter(pl.col("field") == field)
        return observations.collect()

    def quality(self) -> dict:
        return json.loads((self._path / "quality.json").read_bytes())
