"""Record raw fetch outcomes in DuckDB."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from tt.sources.http import redact_error, redact_url
from tt.store.raw import RawFile


@dataclass(frozen=True)
class ManifestRow:
    source: str
    series_id: str
    fetched_at: datetime
    sha256: str | None
    bytes: int | None
    request_url_redacted: str
    status: str
    error: str | None
    path: Path | None


class Manifest:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(db_path)) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS raw_manifest (
                    source VARCHAR NOT NULL,
                    series_id VARCHAR NOT NULL,
                    fetched_at TIMESTAMPTZ NOT NULL,
                    sha256 VARCHAR,
                    bytes BIGINT,
                    request_url_redacted VARCHAR NOT NULL,
                    status VARCHAR NOT NULL,
                    error VARCHAR,
                    path VARCHAR
                )
            """)

    def _record(self, row: ManifestRow) -> None:
        with duckdb.connect(str(self._db_path)) as connection:
            connection.execute(
                """
                INSERT INTO raw_manifest
                    (source, series_id, fetched_at, sha256, bytes, request_url_redacted,
                     status, error, path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    row.source,
                    row.series_id,
                    row.fetched_at,
                    row.sha256,
                    row.bytes,
                    row.request_url_redacted,
                    row.status,
                    row.error,
                    str(row.path) if row.path is not None else None,
                ],
            )

    def record_ok(self, raw_file: RawFile, source: str, series_id: str, request_url: str) -> None:
        self._record(
            ManifestRow(
                source,
                series_id,
                raw_file.fetched_at,
                raw_file.sha256,
                raw_file.bytes,
                redact_url(request_url),
                "ok",
                None,
                raw_file.path,
            )
        )

    def record_error(
        self, source: str, series_id: str, fetched_at: datetime, request_url: str, error: str
    ) -> None:
        if fetched_at.utcoffset() is None:
            raise ValueError("fetched_at must be timezone-aware")
        url_redacted = redact_url(request_url)
        self._record(
            ManifestRow(
                source,
                series_id,
                fetched_at,
                None,
                None,
                url_redacted,
                "error",
                redact_error(error.replace(request_url, url_redacted)),
                None,
            )
        )

    def rows(self, source: str | None = None, series_id: str | None = None) -> list[ManifestRow]:
        with duckdb.connect(str(self._db_path)) as connection:
            records = connection.execute(
                """
                SELECT source, series_id, fetched_at, sha256, bytes, request_url_redacted,
                       status, error, path
                FROM raw_manifest
                WHERE source = coalesce(?, source) AND series_id = coalesce(?, series_id)
                ORDER BY fetched_at, source, series_id, status, path, sha256, bytes,
                         request_url_redacted, error
                """,
                [source, series_id],
            ).fetchall()

        return [
            ManifestRow(
                source,
                series_id,
                fetched_at.astimezone(UTC),
                sha256,
                size,
                url,
                status,
                error,
                Path(path) if path is not None else None,
            )
            for source, series_id, fetched_at, sha256, size, url, status, error, path in records
        ]
