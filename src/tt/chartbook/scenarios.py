"""Validate and persist chartbook scenarios and their drawings."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from math import isfinite
from pathlib import Path
from threading import Lock
from time import sleep
from typing import Literal

import duckdb

from tt.chartbook.overlays import OverlayChoice
from tt.chartbook.replay import check_as_of


@dataclass(frozen=True)
class Anchor:
    anchor_id: str
    type: Literal["zone", "level", "trendline", "point", "window"]
    label: str
    time_1: datetime | None
    price_1: float | None
    time_2: datetime | None = None
    price_2: float | None = None


@dataclass(frozen=True)
class Target:
    price: float | None = None
    anchor_id: str | None = None


@dataclass(frozen=True)
class Invalidation:
    field: Literal["close", "high", "low"]
    op: Literal["below", "above"]
    timeframe: str
    price: float | None = None
    anchor_id: str | None = None


type Outcome = Literal["invalidated", "target_hit", "expired"]


@dataclass(frozen=True)
class Branch:
    label: str
    is_primary: bool
    invalidation: Invalidation
    targets: tuple[Target, ...]
    expiry: datetime
    status: Literal["open"] | Outcome = "open"


@dataclass(frozen=True)
class Resolution:
    outcome: Outcome
    timeframe: str
    bar_start: datetime
    bar_end: datetime
    price: float
    snapshot_id: str
    resolved_at: datetime


@dataclass(frozen=True)
class ScenarioSignal:
    choice: OverlayChoice
    signal_at: datetime


@dataclass(frozen=True)
class Scenario:
    created_at: datetime
    author: Literal["owner", "ai"]
    instrument: str
    series_id: str
    timeframe: str
    snapshot_id: str
    as_of: datetime
    method: str
    thesis: str
    anchors: tuple[Anchor, ...]
    branches: tuple[Branch, ...]
    status: str = "open"
    promoted_family: str | None = None
    scenario_id: str | None = None
    signal: ScenarioSignal | None = None


_SCHEMA = """
    CREATE TABLE IF NOT EXISTS scenarios (
        scenario_id VARCHAR PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL,
        author VARCHAR NOT NULL,
        instrument VARCHAR NOT NULL,
        series_id VARCHAR NOT NULL,
        timeframe VARCHAR NOT NULL,
        snapshot_id VARCHAR NOT NULL,
        as_of TIMESTAMPTZ NOT NULL,
        method VARCHAR NOT NULL,
        thesis VARCHAR NOT NULL,
        status VARCHAR NOT NULL,
        promoted_family VARCHAR
    );
    CREATE TABLE IF NOT EXISTS anchors (
        scenario_id VARCHAR NOT NULL REFERENCES scenarios (scenario_id),
        anchor_position INTEGER NOT NULL,
        anchor_id VARCHAR NOT NULL,
        type VARCHAR NOT NULL,
        label VARCHAR NOT NULL,
        time_1 TIMESTAMPTZ,
        price_1 DOUBLE,
        time_2 TIMESTAMPTZ,
        price_2 DOUBLE,
        PRIMARY KEY (scenario_id, anchor_position),
        UNIQUE (scenario_id, anchor_id)
    );
    CREATE TABLE IF NOT EXISTS scenario_branches (
        scenario_id VARCHAR NOT NULL REFERENCES scenarios (scenario_id),
        branch_position INTEGER NOT NULL,
        label VARCHAR NOT NULL,
        is_primary BOOLEAN NOT NULL,
        invalidation_field VARCHAR NOT NULL,
        invalidation_op VARCHAR NOT NULL,
        invalidation_timeframe VARCHAR NOT NULL,
        invalidation_price DOUBLE,
        invalidation_anchor_id VARCHAR,
        targets STRUCT(price DOUBLE, anchor_id VARCHAR)[] NOT NULL,
        expiry TIMESTAMPTZ NOT NULL,
        status VARCHAR NOT NULL,
        PRIMARY KEY (scenario_id, branch_position)
    );
    CREATE TABLE IF NOT EXISTS scenario_signals (
        scenario_id VARCHAR PRIMARY KEY REFERENCES scenarios (scenario_id),
        family_id VARCHAR NOT NULL,
        variant_id VARCHAR NOT NULL,
        signal VARCHAR NOT NULL,
        params JSON NOT NULL,
        signal_at TIMESTAMPTZ NOT NULL,
        horizon_bars INTEGER,
        confirm_bars INTEGER
    );
    CREATE TABLE IF NOT EXISTS scenario_resolutions (
        scenario_id VARCHAR NOT NULL REFERENCES scenarios (scenario_id),
        branch_position INTEGER NOT NULL,
        outcome VARCHAR NOT NULL,
        timeframe VARCHAR NOT NULL,
        bar_start TIMESTAMPTZ NOT NULL,
        bar_end TIMESTAMPTZ NOT NULL,
        price DOUBLE NOT NULL,
        snapshot_id VARCHAR NOT NULL,
        resolved_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (scenario_id, branch_position)
    );
"""

_SELECT_SCENARIOS = """
    SELECT scenario_id, created_at, author, instrument, series_id, timeframe,
           snapshot_id, as_of, method, thesis, status, promoted_family,
           family_id, variant_id, signal, params, signal_at, horizon_bars, confirm_bars
    FROM scenarios LEFT JOIN scenario_signals USING (scenario_id)
"""
_ID_NUMBER = "CAST(substr(scenario_id, 2) AS BIGINT)"

# DuckDB handles the file lock across processes. Serialize ID allocation across local callers.
_CONNECTION_LOCK = Lock()


def _require_aware(value: datetime, field: str) -> None:
    if value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")


def _validate_anchor(anchor: Anchor) -> None:
    label = f"{anchor.type} anchor {anchor.anchor_id}"
    time_1, time_2 = anchor.time_1, anchor.time_2
    price_1, price_2 = anchor.price_1, anchor.price_2
    if time_1 is not None:
        _require_aware(time_1, f"{label} time_1")
    if time_2 is not None:
        _require_aware(time_2, f"{label} time_2")

    if anchor.type in ("zone", "trendline", "window"):
        if time_1 is None or time_2 is None or time_1.astimezone(UTC) >= time_2.astimezone(UTC):
            raise ValueError(f"{label} requires time_1 before time_2")
        if anchor.type == "window":
            if price_1 is not None or price_2 is not None:
                raise ValueError(f"{label} cannot have prices")
        elif price_1 is None or price_2 is None:
            raise ValueError(f"{label} requires both prices")
        elif anchor.type == "zone" and not price_1 < price_2:
            raise ValueError(f"{label} requires price_1 below price_2")
    elif anchor.type in ("level", "point"):
        if price_1 is None or time_2 is not None or price_2 is not None:
            raise ValueError(f"{label} requires price_1 and cannot have a second point")
        if anchor.type == "point" and time_1 is None:
            raise ValueError(f"{label} requires time_1")
    else:
        raise ValueError(f"Unknown anchor type: {anchor.type}")


def _validate_reference(
    reference: Invalidation | Target, label: str, anchors: dict[str, Anchor]
) -> None:
    if (reference.price is None) == (reference.anchor_id is None):
        raise ValueError(f"{label} requires exactly one of price or anchor_id")
    if reference.anchor_id is not None:
        anchor = anchors.get(reference.anchor_id)
        if anchor is None:
            raise ValueError(f"{label} references unknown anchor {reference.anchor_id}")
        if anchor.type in ("window", "trendline"):
            raise ValueError(f"{label} cannot reference a {anchor.type} drawing")


def anchor_price(
    reference: Target | Invalidation, anchors: dict[str, Anchor], lower_edge: bool
) -> float:
    """Resolve a level, using the near target and far invalidation edges for a zone."""
    if reference.anchor_id is None:
        price = reference.price
    else:
        anchor = anchors[reference.anchor_id]
        price = anchor.price_2 if anchor.type == "zone" and not lower_edge else anchor.price_1
    if price is None or not isfinite(price) or price <= 0:
        raise ValueError("scenario levels must be finite and above 0")
    return price


def _validate(
    scenario: Scenario, holdout_start: date, holdout_end: date, last_close: float | None
) -> None:
    if scenario.scenario_id is not None:
        raise ValueError("A new scenario cannot already have a scenario_id")
    check_as_of(scenario.as_of, holdout_start, holdout_end)
    as_of = scenario.as_of.astimezone(UTC)
    _require_aware(scenario.created_at, "created_at")
    if scenario.created_at.astimezone(UTC) < as_of:
        raise ValueError("created_at must be at or after as_of")
    if scenario.signal is not None:
        signal = scenario.signal
        _require_aware(signal.signal_at, "signal_at")
        if signal.signal_at > as_of:
            raise ValueError("signal_at must be at or before as_of")
        if (signal.choice.series_id, signal.choice.timeframe) != (
            scenario.series_id,
            scenario.timeframe,
        ):
            raise ValueError("The signal series and timeframe must match the scenario")

    if sum(branch.is_primary for branch in scenario.branches) != 1:
        raise ValueError("A scenario requires exactly one primary branch")

    anchors: dict[str, Anchor] = {}
    for anchor in scenario.anchors:
        if anchor.anchor_id in anchors:
            raise ValueError(f"Scenario has duplicate anchor id {anchor.anchor_id}")
        _validate_anchor(anchor)
        anchors[anchor.anchor_id] = anchor

    for branch in scenario.branches:
        label = f"Branch {branch.label!r}"
        _require_aware(branch.expiry, f"{label} expiry")
        if branch.expiry.astimezone(UTC) <= as_of:
            raise ValueError(f"{label} expiry must be after as_of")
        if not branch.targets:
            raise ValueError(f"{label} requires at least one target")
        _validate_reference(branch.invalidation, f"{label} invalidation", anchors)
        up = branch.invalidation.op == "below"
        stop = anchor_price(branch.invalidation, anchors, up)
        for target in branch.targets:
            _validate_reference(target, f"{label} target", anchors)
            price = anchor_price(target, anchors, up)
            if not (stop < price if up else price < stop):
                raise ValueError(
                    f"{label} targets must be on the opposite side of the invalidation"
                )
            if last_close is not None and not (
                stop < last_close < price if up else price < last_close < stop
            ):
                raise ValueError(
                    f"{label} targets and invalidation must be on opposite sides "
                    "of the last visible close"
                )


def _write_branches(
    connection: duckdb.DuckDBPyConnection, scenario_id: str, branches: tuple[Branch, ...]
) -> None:
    connection.executemany(
        "INSERT INTO scenario_branches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                scenario_id,
                position,
                branch.label,
                branch.is_primary,
                branch.invalidation.field,
                branch.invalidation.op,
                branch.invalidation.timeframe,
                branch.invalidation.price,
                branch.invalidation.anchor_id,
                [
                    {"price": target.price, "anchor_id": target.anchor_id}
                    for target in branch.targets
                ],
                branch.expiry,
                branch.status,
            )
            for position, branch in enumerate(branches)
        ],
    )


def _read_scenario(connection: duckdb.DuckDBPyConnection, row: tuple) -> Scenario:
    (
        scenario_id,
        created_at,
        author,
        instrument,
        series_id,
        timeframe,
        snapshot_id,
        as_of,
        method,
        thesis,
        status,
        promoted_family,
        family_id,
        variant_id,
        signal,
        params,
        signal_at,
        horizon,
        confirmation,
    ) = row
    anchors = tuple(
        Anchor(
            anchor_id,
            anchor_type,
            label,
            time_1.astimezone(UTC) if time_1 is not None else None,
            price_1,
            time_2.astimezone(UTC) if time_2 is not None else None,
            price_2,
        )
        for anchor_id, anchor_type, label, time_1, price_1, time_2, price_2 in connection.execute(
            """
            SELECT anchor_id, type, label, time_1, price_1, time_2, price_2
            FROM anchors WHERE scenario_id = ? ORDER BY anchor_position
            """,
            [scenario_id],
        ).fetchall()
    )
    branches = tuple(
        Branch(
            label,
            is_primary,
            Invalidation(field, op, branch_timeframe, price, anchor_id),
            tuple(Target(**target) for target in targets),
            expiry.astimezone(UTC),
            branch_status,
        )
        for (
            label,
            is_primary,
            field,
            op,
            branch_timeframe,
            price,
            anchor_id,
            targets,
            expiry,
            branch_status,
        ) in connection.execute(
            """
            SELECT label, is_primary, invalidation_field, invalidation_op, invalidation_timeframe,
                   invalidation_price, invalidation_anchor_id, targets, expiry, status
            FROM scenario_branches WHERE scenario_id = ? ORDER BY branch_position
            """,
            [scenario_id],
        ).fetchall()
    )
    saved_signal = None
    if signal is not None:
        saved_signal = ScenarioSignal(
            OverlayChoice(
                family_id,
                variant_id,
                signal,
                json.loads(params),
                series_id,
                timeframe,
                horizon,
                confirmation,
            ),
            signal_at.astimezone(UTC),
        )
    return Scenario(
        created_at=created_at.astimezone(UTC),
        author=author,
        instrument=instrument,
        series_id=series_id,
        timeframe=timeframe,
        snapshot_id=snapshot_id,
        as_of=as_of.astimezone(UTC),
        method=method,
        thesis=thesis,
        anchors=anchors,
        branches=branches,
        status=status,
        promoted_family=promoted_family,
        scenario_id=scenario_id,
        signal=saved_signal,
    )


class ScenarioStore:
    def __init__(self, db_path: Path, holdout_start: date, holdout_end: date) -> None:
        self._db_path = db_path
        self._holdout_start = holdout_start
        self._holdout_end = holdout_end

    @contextmanager
    def _connection(self) -> Iterator[duckdb.DuckDBPyConnection]:
        with _CONNECTION_LOCK:
            for attempt in range(5):
                try:
                    connection = duckdb.connect(str(self._db_path))
                except duckdb.IOException:
                    if attempt == 4:
                        raise
                    sleep(0.1 * 2**attempt)
                else:
                    with connection:
                        connection.execute("SET TimeZone = 'UTC'")
                        yield connection
                    return

    def save(self, scenario: Scenario, *, last_close: float | None = None) -> str:
        _validate(scenario, self._holdout_start, self._holdout_end, last_close)
        signal = scenario.signal
        method = signal.choice.signal if signal is not None else scenario.method
        with self._connection() as connection:
            connection.begin()
            connection.execute(_SCHEMA)
            (next_number,) = connection.execute(
                f"SELECT coalesce(max({_ID_NUMBER}), 0) + 1 FROM scenarios"
            ).fetchall()[0]
            scenario_id = f"S{next_number:04d}"
            connection.execute(
                "INSERT INTO scenarios VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    scenario_id,
                    scenario.created_at,
                    scenario.author,
                    scenario.instrument,
                    scenario.series_id,
                    scenario.timeframe,
                    scenario.snapshot_id,
                    scenario.as_of,
                    method,
                    scenario.thesis,
                    scenario.status,
                    scenario.promoted_family,
                ],
            )
            if scenario.anchors:
                connection.executemany(
                    "INSERT INTO anchors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            scenario_id,
                            position,
                            anchor.anchor_id,
                            anchor.type,
                            anchor.label,
                            anchor.time_1,
                            anchor.price_1,
                            anchor.time_2,
                            anchor.price_2,
                        )
                        for position, anchor in enumerate(scenario.anchors)
                    ],
                )
            if signal is not None:
                choice = signal.choice
                params = json.dumps(
                    choice.params, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
                connection.execute(
                    "INSERT INTO scenario_signals VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        scenario_id,
                        choice.family_id,
                        choice.variant_id,
                        choice.signal,
                        params,
                        signal.signal_at,
                        choice.horizon_bars,
                        choice.confirm_bars,
                    ],
                )
            _write_branches(connection, scenario_id, scenario.branches)
            connection.commit()
        return scenario_id

    def get(self, scenario_id: str) -> Scenario:
        with self._connection() as connection:
            connection.execute(_SCHEMA)
            row = connection.execute(
                _SELECT_SCENARIOS + " WHERE scenario_id = ?", [scenario_id]
            ).fetchone()
            if row is None:
                raise KeyError(scenario_id)
            return _read_scenario(connection, row)

    def record_resolution(
        self, scenario_id: str, branch_position: int, resolution: Resolution
    ) -> bool:
        """Record evidence and status atomically if this branch is still open."""
        with self._connection() as connection:
            connection.begin()
            connection.execute(_SCHEMA)
            updated = connection.execute(
                """
                UPDATE scenario_branches SET status = ?
                WHERE scenario_id = ? AND branch_position = ? AND status = 'open'
                RETURNING branch_position
                """,
                [resolution.outcome, scenario_id, branch_position],
            ).fetchone()
            if updated is None:
                connection.rollback()
                return False
            connection.execute(
                "INSERT INTO scenario_resolutions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    scenario_id,
                    branch_position,
                    resolution.outcome,
                    resolution.timeframe,
                    resolution.bar_start,
                    resolution.bar_end,
                    resolution.price,
                    resolution.snapshot_id,
                    resolution.resolved_at,
                ],
            )
            connection.execute(
                """
                UPDATE scenarios SET status = 'resolved' WHERE scenario_id = ?
                AND NOT EXISTS (
                    SELECT 1 FROM scenario_branches WHERE scenario_id = ? AND status = 'open'
                )
                """,
                [scenario_id, scenario_id],
            )
            connection.commit()
            return True

    def list(self) -> list[Scenario]:
        with self._connection() as connection:
            connection.execute(_SCHEMA)
            rows = connection.execute(_SELECT_SCENARIOS + f" ORDER BY {_ID_NUMBER}").fetchall()
            return [_read_scenario(connection, row) for row in rows]

    def resolutions(self) -> dict[tuple[str, int], Resolution]:
        """Return recorded branch results, including the defining bar in UTC."""
        with self._connection() as connection:
            connection.execute(_SCHEMA)
            rows = connection.execute(
                """
                SELECT scenario_id, branch_position, outcome, timeframe,
                       bar_start, bar_end, price, snapshot_id, resolved_at
                FROM scenario_resolutions ORDER BY scenario_id, branch_position
                """
            ).fetchall()
        return {
            (scenario_id, position): Resolution(
                outcome,
                timeframe,
                start.astimezone(UTC),
                end.astimezone(UTC),
                price,
                snapshot_id,
                resolved_at.astimezone(UTC),
            )
            for (
                scenario_id,
                position,
                outcome,
                timeframe,
                start,
                end,
                price,
                snapshot_id,
                resolved_at,
            ) in rows
        }
