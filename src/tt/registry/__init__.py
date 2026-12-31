"""DuckDB storage for hypothesis families and evaluation records."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from time import sleep

import duckdb

_CONNECTION_LOCK = Lock()

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS families (
        family_id VARCHAR PRIMARY KEY,
        yaml VARCHAR NOT NULL,
        sha256 VARCHAR NOT NULL,
        locked_at TIMESTAMPTZ NOT NULL,
        confirmed_at TIMESTAMPTZ,
        supersedes VARCHAR
    );
    CREATE TABLE IF NOT EXISTS runs (
        attempt_id VARCHAR PRIMARY KEY,
        run_key VARCHAR NOT NULL,
        family_id VARCHAR NOT NULL,
        family_sha256 VARCHAR NOT NULL,
        variant_id VARCHAR NOT NULL,
        trial_sha256 VARCHAR NOT NULL,
        mode VARCHAR NOT NULL CHECK (mode IN ('dev', 'confirm', 'live')),
        start DATE NOT NULL,
        "end" DATE NOT NULL,
        git_commit VARCHAR NOT NULL,
        git_dirty BOOLEAN NOT NULL,
        snapshot_id VARCHAR NOT NULL,
        config_hash VARCHAR NOT NULL,
        seed BIGINT NOT NULL,
        initiator VARCHAR NOT NULL CHECK (initiator IN ('owner', 'codex', 'ai')),
        status VARCHAR NOT NULL CHECK (status IN ('running', 'ok', 'error')),
        error VARCHAR,
        replay_of VARCHAR,
        started_at TIMESTAMPTZ NOT NULL,
        finished_at TIMESTAMPTZ
    );
    CREATE TABLE IF NOT EXISTS trials (
        family_id VARCHAR,
        variant_id VARCHAR,
        trial_sha256 VARCHAR,
        first_attempt_id VARCHAR NOT NULL,
        PRIMARY KEY (family_id, variant_id, trial_sha256)
    );
    CREATE TABLE IF NOT EXISTS metrics (
        attempt_id VARCHAR,
        series VARCHAR,
        metric VARCHAR,
        value DOUBLE,
        ci_low DOUBLE,
        ci_high DOUBLE,
        PRIMARY KEY (attempt_id, series, metric)
    );
    CREATE TABLE IF NOT EXISTS trades (
        attempt_id VARCHAR NOT NULL,
        decision_at TIMESTAMPTZ NOT NULL,
        fill_series VARCHAR NOT NULL,
        fill_bar_end TIMESTAMPTZ NOT NULL,
        fill_price DOUBLE NOT NULL,
        price_type VARCHAR NOT NULL,
        weight_before DOUBLE NOT NULL,
        weight_after DOUBLE NOT NULL,
        traded DOUBLE NOT NULL,
        cost_bps DOUBLE NOT NULL,
        synthetic_fill BOOLEAN NOT NULL,
        first_return DOUBLE,
        PRIMARY KEY (attempt_id, fill_series, fill_bar_end)
    );
    CREATE TABLE IF NOT EXISTS verdicts (
        family_id VARCHAR NOT NULL,
        variant_id VARCHAR NOT NULL,
        stage VARCHAR NOT NULL CHECK (stage IN ('dev', 'confirm', 'forward')),
        verdict VARCHAR NOT NULL CHECK (verdict IN (
            'supported', 'not_supported', 'insufficient_evidence'
        )),
        p_value DOUBLE,
        q_value DOUBLE,
        n_tests INTEGER,
        effect DOUBLE,
        ci_low DOUBLE,
        ci_high DOUBLE,
        n_independent INTEGER,
        deflated_sharpe DOUBLE,
        attempt_id VARCHAR NOT NULL,
        decided_at TIMESTAMPTZ NOT NULL
    );
    DROP TABLE IF EXISTS confirm_verdict_batches;
    CREATE TABLE IF NOT EXISTS forward_record (
        family_id VARCHAR NOT NULL,
        variant_id VARCHAR NOT NULL,
        signal_at TIMESTAMPTZ NOT NULL,
        state JSON NOT NULL,
        recorded_at TIMESTAMPTZ NOT NULL,
        snapshot_id VARCHAR NOT NULL,
        git_commit VARCHAR NOT NULL,
        PRIMARY KEY (family_id, variant_id, signal_at)
    );
    CREATE TABLE IF NOT EXISTS forward_checks (
        family_id VARCHAR NOT NULL,
        variant_id VARCHAR NOT NULL,
        checked_at TIMESTAMPTZ NOT NULL,
        snapshot_id VARCHAR,
        status VARCHAR NOT NULL CHECK (status IN ('ok', 'waiting', 'error')),
        detail VARCHAR,
        complete_through TIMESTAMPTZ,
        held_from TIMESTAMPTZ,
        held_to TIMESTAMPTZ,
        n_recorded INTEGER NOT NULL,
        n_changed INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS alerts (
        family_id VARCHAR NOT NULL,
        variant_id VARCHAR NOT NULL,
        day DATE NOT NULL,
        signal_at TIMESTAMPTZ NOT NULL,
        state JSON NOT NULL,
        status VARCHAR NOT NULL CHECK (status IN ('sending', 'sent', 'failed')),
        created_at TIMESTAMPTZ NOT NULL,
        sent_at TIMESTAMPTZ,
        PRIMARY KEY (family_id, variant_id, day)
    );
    CREATE TABLE IF NOT EXISTS holdout_events (
        family_id VARCHAR PRIMARY KEY,
        grant_id VARCHAR NOT NULL UNIQUE,
        opened_at TIMESTAMPTZ NOT NULL,
        attempt_ids VARCHAR[] NOT NULL,
        secret_sha256 VARCHAR NOT NULL
    );
"""


def _connect(db_path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    for delay in (0.1, 0.2, 0.4, 0.8):
        try:
            return duckdb.connect(str(db_path), read_only=read_only)
        except (duckdb.IOException, duckdb.ConnectionException):
            sleep(delay)
    return duckdb.connect(str(db_path), read_only=read_only)


def _migrate_forward_record(connection: duckdb.DuckDBPyConnection) -> None:
    columns = connection.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_catalog = current_database() AND table_schema = current_schema() "
        "AND table_name = 'forward_record'"
    ).fetchall()
    if {name for (name,) in columns} == {"rule", "recorded_at", "state", "snapshot_id"}:
        if connection.execute("SELECT 1 FROM forward_record LIMIT 1").fetchone() is not None:
            raise ValueError("The legacy forward_record table contains rows and cannot be replaced")
        connection.execute("DROP TABLE forward_record")


class Registry:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.begin()
            _migrate_forward_record(connection)
            connection.execute(_SCHEMA)
            connection.commit()

    @contextmanager
    def _connection(self) -> Iterator[duckdb.DuckDBPyConnection]:
        with _CONNECTION_LOCK, _connect(self._db_path) as connection:
            connection.execute("SET TimeZone = 'UTC'")
            yield connection
