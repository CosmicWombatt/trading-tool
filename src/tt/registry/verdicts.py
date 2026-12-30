"""Build separate correction pools and record verdicts from eligible attempts."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime
from math import isfinite
from pathlib import Path
from statistics import variance

from duckdb import DuckDBPyConnection

from tt.registry import Registry
from tt.registry.families import Family, _check_family, _parse_locked_family, trial_sha256
from tt.registry.runs import Metric, Verdict, VerdictError, _stored_metrics, write_verdict
from tt.validate.deflated import deflated_sharpe, expected_max_sharpe
from tt.validate.verdicts import judge, q_values

type TrialKey = tuple[str, str, str]
type VariantKey = tuple[str, str]


def _dev_attempts(conn: DuckDBPyConnection) -> dict[TrialKey, str | None]:
    rows = conn.execute(
        """
        SELECT family_id, variant_id, trial_sha256,
            first(r.attempt_id ORDER BY r.started_at DESC, r.attempt_id DESC) FILTER (
                WHERE r.status = 'ok' AND NOT r.git_dirty AND r.replay_of IS NULL
            )
        FROM trials t JOIN runs r USING (family_id, variant_id, trial_sha256)
        WHERE r.mode = 'dev'
        GROUP BY family_id, variant_id, trial_sha256
        ORDER BY family_id, variant_id, trial_sha256
        """
    ).fetchall()
    return {
        (family_id, variant_id, digest): attempt_id
        for family_id, variant_id, digest, attempt_id in rows
    }


def _confirm_attempts(
    conn: DuckDBPyConnection,
) -> tuple[dict[str, Family], dict[VariantKey, str | None]]:
    families = {
        family_id: _parse_locked_family(family_id, text)
        for family_id, text in conn.execute(
            "SELECT f.family_id, f.yaml FROM families f JOIN holdout_events h USING (family_id) "
            "ORDER BY f.family_id"
        ).fetchall()
    }
    attempts: dict[VariantKey, str | None] = {
        (family.id, variant.id): None for family in families.values() for variant in family.variants
    }
    rows = conn.execute(
        """
        SELECT r.family_id, r.variant_id, r.attempt_id
        FROM runs r JOIN holdout_events h USING (family_id) JOIN families f USING (family_id)
        WHERE r.mode = 'confirm' AND r.status = 'ok' AND NOT r.git_dirty
            AND r.replay_of IS NULL AND r.family_sha256 = f.sha256
        """
    ).fetchall()
    # Recovery also uses runs committed just before an interruption in logging the event's IDs.
    for family_id, variant_id, attempt_id in rows:
        key = family_id, variant_id
        if key in attempts:
            if attempts[key] is not None:
                raise VerdictError(
                    f"Multiple eligible confirm attempts for {family_id}/{variant_id}"
                )
            attempts[key] = attempt_id
    return families, attempts


def _p_values[K](conn: DuckDBPyConnection, attempts: dict[K, str | None]) -> dict[K, float]:
    ids = [attempt_id for attempt_id in attempts.values() if attempt_id is not None]
    values: dict[str | None, float] = {}
    for attempt_id, p_value in conn.execute(
        "SELECT attempt_id, value FROM metrics "
        "WHERE metric = 'p_value' AND attempt_id IN (SELECT unnest(?))",
        [ids],
    ).fetchall():
        if attempt_id in values:
            raise VerdictError(f"Attempt {attempt_id} has multiple p_value metrics")
        values[attempt_id] = 1.0 if p_value is None else p_value
    return {key: values.get(attempt_id, 1.0) for key, attempt_id in attempts.items()}


def dev_pool(conn: DuckDBPyConnection) -> dict[TrialKey, float]:
    """Return one p-value per dev trial, keyed by family, variant and trial hash."""
    return _p_values(conn, _dev_attempts(conn))


def confirm_pool(conn: DuckDBPyConnection) -> dict[VariantKey, float]:
    """Return one p-value per opened holdout variant, keyed by family and variant."""
    _, attempts = _confirm_attempts(conn)
    return _p_values(conn, attempts)


def _strategy_deflated_sharpes(
    conn: DuckDBPyConnection, attempts: list[str | None]
) -> dict[str, float | None]:
    metrics: dict[str, dict[str, float]] = defaultdict(dict)
    for attempt_id, name, value in conn.execute(
        """
        SELECT attempt_id, metric, min(value) FROM metrics
        WHERE metric IN ('sharpe_daily', 'return_days', 'return_skewness', 'return_kurtosis')
            AND attempt_id IN (SELECT unnest(?))
        GROUP BY attempt_id, metric HAVING count(*) = 1
        """,
        [[attempt_id for attempt_id in attempts if attempt_id is not None]],
    ).fetchall():
        if value is not None and isfinite(value):
            metrics[attempt_id][name] = value

    sharpes = [values["sharpe_daily"] for values in metrics.values() if "sharpe_daily" in values]
    trials = len(attempts)
    if trials > 1 and len(sharpes) < 2:
        return {}
    try:
        spread = variance(sharpes) if trials > 1 else 0.0
    except OverflowError:
        # This figure is only reported, so it must never stop a verdict.
        return {}
    benchmark = expected_max_sharpe(spread, trials)
    return {
        attempt_id: deflated_sharpe(
            values["sharpe_daily"],
            benchmark,
            values["return_days"],
            values["return_skewness"],
            values["return_kurtosis"],
        )
        for attempt_id, values in metrics.items()
        if len(values) == 4
    }


def _write_family_verdicts(
    conn: DuckDBPyConnection,
    family: Family,
    stage: str,
    selected: dict[str, tuple[str, float, float]],
    family_attempts: list[str | None],
    n_tests: int,
    now: Callable[[], datetime],
) -> list[Verdict]:
    if not selected:
        return []
    deflated = (
        _strategy_deflated_sharpes(conn, family_attempts) if family.claim_type == "strategy" else {}
    )
    decided_at = now()
    rows = []
    for variant in family.variants:
        if variant.id not in selected:
            continue
        attempt_id, p_value, q_value = selected[variant.id]
        primary: dict[str, Metric] = {}
        for metric in _stored_metrics(conn, attempt_id):
            if metric.metric in ("effect", "n_independent"):
                if metric.metric in primary:
                    raise VerdictError(f"Attempt {attempt_id} has multiple {metric.metric} metrics")
                primary[metric.metric] = metric
        estimate = primary.get("effect")
        count = primary.get("n_independent")
        effect, low, high = (
            (estimate.value, estimate.ci_low, estimate.ci_high) if estimate else (None, None, None)
        )
        n_independent = 0
        if count is not None:
            if count.value < 0 or not float(count.value).is_integer():
                raise VerdictError(f"Attempt {attempt_id} has an invalid n_independent metric")
            n_independent = int(count.value)
        verdict = judge(
            effect=effect,
            ci_low=low,
            ci_high=high,
            n_independent=n_independent,
            q_value=q_value,
            minimum_worthwhile_effect=family.minimum_worthwhile_effect,
            q_value_max=family.evidence_required["q_value_max"],
            effect_ci_excludes=family.evidence_required["effect_ci_excludes"],
            min_independent_events=int(family.evidence_required["min_independent_events"]),
        )
        rows.append(
            write_verdict(
                conn,
                family_id=family.id,
                variant_id=variant.id,
                stage=stage,
                verdict=verdict,
                p_value=p_value,
                q_value=q_value,
                n_tests=n_tests,
                effect=effect,
                ci_low=low,
                ci_high=high,
                n_independent=n_independent,
                deflated_sharpe=deflated.get(attempt_id),
                attempt_id=attempt_id,
                decided_at=decided_at,
            )
        )
    return rows


def write_dev_verdicts(
    registry: Registry,
    repo_root: Path,
    family_id: str,
    attempt_ids: Iterable[str],
    now: Callable[[], datetime],
) -> list[Verdict]:
    """Append verdicts for the requested current, eligible dev attempts."""
    ids = list(dict.fromkeys(attempt_ids))
    with registry._connection() as conn:
        conn.begin()
        family, family_hash, _ = _check_family(conn, repo_root, family_id)
        latest = _dev_attempts(conn)
        pool = _p_values(conn, latest)
        adjusted = dict(zip(pool, q_values(list(pool.values())), strict=True))
        requested = {
            row[0]: row[1:]
            for row in conn.execute(
                """
                SELECT attempt_id, family_id, variant_id, trial_sha256, family_sha256,
                    status = 'ok' AND NOT git_dirty AND replay_of IS NULL
                FROM runs WHERE mode = 'dev' AND attempt_id IN (SELECT unnest(?))
                """,
                [ids],
            ).fetchall()
        }
        current = {variant.id: trial_sha256(family, variant) for variant in family.variants}
        selected = {}
        for attempt_id in ids:
            attempt = requested.get(attempt_id)
            if attempt is None:
                raise VerdictError(f"Unknown dev attempt {attempt_id}")
            owner, variant_id, digest, run_hash, eligible = attempt
            if owner != family_id:
                raise VerdictError(
                    f"Attempt {attempt_id} belongs to family {owner}, expected {family_id}"
                )
            if not eligible:
                continue
            if run_hash != family_hash or current.get(variant_id) != digest:
                raise VerdictError(
                    f"Attempt {attempt_id} does not match the current family file for {family_id}"
                )
            key = family_id, variant_id, digest
            if latest.get(key) != attempt_id:
                raise VerdictError(
                    f"Attempt {attempt_id} is not the latest eligible run for "
                    f"{family_id}/{variant_id}"
                )
            selected[variant_id] = attempt_id, pool[key], adjusted[key]
        family_attempts = [attempt_id for key, attempt_id in latest.items() if key[0] == family_id]
        rows = _write_family_verdicts(
            conn, family, "dev", selected, family_attempts, len(pool), now
        )
        conn.commit()
    return rows


def write_confirm_verdicts(
    conn: DuckDBPyConnection, family_id: str, now: Callable[[], datetime]
) -> list[Verdict]:
    """Freeze one family's confirm verdicts within the caller's transaction."""
    if conn.execute(
        """
        SELECT 1 FROM confirm_verdict_batches WHERE family_id = ?
        UNION ALL SELECT 1 FROM verdicts WHERE family_id = ? AND stage = 'confirm'
        LIMIT 1
        """,
        [family_id, family_id],
    ).fetchone():
        raise VerdictError(f"Confirm verdicts for {family_id} were already written")
    families, attempts = _confirm_attempts(conn)
    family = families.get(family_id)
    if family is None:
        raise VerdictError(f"Family {family_id} needs a locked YAML and a holdout event")

    pool = _p_values(conn, attempts)
    adjusted = dict(zip(pool, q_values(list(pool.values())), strict=True))
    selected = {
        key[1]: (attempt_id, pool[key], adjusted[key])
        for key, attempt_id in attempts.items()
        if key[0] == family_id and attempt_id is not None
    }
    family_attempts = [attempt_id for key, attempt_id in attempts.items() if key[0] == family_id]
    rows = _write_family_verdicts(
        conn, family, "confirm", selected, family_attempts, len(pool), now
    )
    # Freeze even when every variant failed or was interrupted before it could run.
    conn.execute("INSERT INTO confirm_verdict_batches VALUES (?)", [family_id])
    return rows
