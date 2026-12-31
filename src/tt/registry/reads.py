"""Read evaluation records through the registry's mode rules."""

import polars as pl

from tt.registry import Registry
from tt.registry.families import Family, Variant, trial_sha256
from tt.registry.runs import Verdict

# Use the database's column types even when a result is empty or a column is all NULL.
_COLUMN_TYPES: dict[str, pl.DataType | type[pl.DataType]] = {
    "VARCHAR": pl.String,
    "BIGINT": pl.Int64,
    "INTEGER": pl.Int32,
    "DOUBLE": pl.Float64,
    "BOOLEAN": pl.Boolean,
    "DATE": pl.Date,
    "TIMESTAMP WITH TIME ZONE": pl.Datetime("us", "UTC"),
}

_VISIBLE_RUN = """
    r.mode = 'dev' OR (? AND (r.mode = 'live'
        OR (r.mode = 'confirm' AND f.confirmed_at IS NOT NULL)))
"""


class RegistryReader:
    def __init__(self, registry: Registry, mode: str) -> None:
        if mode not in ("dev", "live"):
            raise ValueError(f"Unknown registry read mode: {mode!r}")
        self._registry = registry
        self._live = mode == "live"

    def _read(self, query: str, *parameters: str | None) -> pl.DataFrame:
        with self._registry._connection() as conn:
            result = conn.execute(query, [self._live, *parameters])
            schema = [(column[0], _COLUMN_TYPES[str(column[1])]) for column in result.description]
            return pl.DataFrame(result.fetchall(), schema=schema, orient="row")

    def runs(self, family_id: str | None = None) -> pl.DataFrame:
        return self._read(
            f"""
            SELECT r.* FROM runs r LEFT JOIN families f USING (family_id)
            WHERE ({_VISIBLE_RUN})
                AND (? IS NULL OR r.family_id = ?)
            ORDER BY r.started_at, r.attempt_id
            """,
            family_id,
            family_id,
        )

    def metrics(self, attempt_id: str) -> pl.DataFrame:
        return self._read(
            f"""
            SELECT m.* FROM metrics m JOIN runs r USING (attempt_id)
            LEFT JOIN families f USING (family_id)
            WHERE ({_VISIBLE_RUN})
                AND m.attempt_id = ?
            ORDER BY m.series, m.metric
            """,
            attempt_id,
        )

    def trades(self, attempt_id: str) -> pl.DataFrame:
        return self._read(
            f"""
            SELECT t.* FROM trades t JOIN runs r USING (attempt_id)
            LEFT JOIN families f USING (family_id)
            WHERE ({_VISIBLE_RUN})
                AND t.attempt_id = ?
            ORDER BY t.fill_bar_end, t.fill_series
            """,
            attempt_id,
        )

    def verdicts(self, family_id: str | None = None) -> pl.DataFrame:
        return self._read(
            """
            SELECT v.* FROM verdicts v LEFT JOIN families f USING (family_id)
            WHERE (v.stage = 'dev' OR (? AND (v.stage = 'forward'
                OR (v.stage = 'confirm' AND f.confirmed_at IS NOT NULL))))
                AND (? IS NULL OR v.family_id = ?)
            ORDER BY v.family_id, v.variant_id, v.stage, v.attempt_id
            """,
            family_id,
            family_id,
        )

    def trials(self, family_id: str | None = None) -> pl.DataFrame:
        return self._read(
            f"""
            SELECT t.* FROM trials t JOIN runs r ON t.first_attempt_id = r.attempt_id
            LEFT JOIN families f ON r.family_id = f.family_id
            WHERE ({_VISIBLE_RUN})
                AND (? IS NULL OR t.family_id = ?)
            ORDER BY t.family_id, t.variant_id, t.trial_sha256
            """,
            family_id,
            family_id,
        )


def current_verdict(reader: RegistryReader, family: Family, variant: Variant) -> Verdict | None:
    """Return the latest verdict at the highest visible stage for the current trial."""
    attempts = reader.runs(family.id).filter(
        (pl.col("variant_id") == variant.id)
        & (pl.col("trial_sha256") == trial_sha256(family, variant))
    )
    verdicts = (
        reader.verdicts(family.id)
        .filter(pl.col("variant_id") == variant.id)
        .join(attempts.select("attempt_id"), on="attempt_id", how="semi")
        .with_columns(
            priority=pl.col("stage").replace_strict({"dev": 0, "confirm": 1, "forward": 2})
        )
        .sort("priority", "decided_at", "attempt_id")
    )
    if verdicts.is_empty():
        return None
    return Verdict(**verdicts.drop("priority").row(-1, named=True))
