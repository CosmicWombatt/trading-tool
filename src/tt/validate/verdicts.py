"""Multiple-testing correction and evidence rules for comparison results."""

from collections.abc import Sequence
from math import isfinite

from scipy.stats import false_discovery_control


def q_values(p_values: Sequence[float]) -> list[float]:
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("Each p-value must be finite and in [0, 1]")
    if len(p_values) == 0:
        return []
    return false_discovery_control(p_values, method="bh").tolist()


def judge(
    *,
    effect: float | None,
    ci_low: float | None,
    ci_high: float | None,
    n_independent: int,
    q_value: float,
    minimum_worthwhile_effect: float,
    q_value_max: float,
    effect_ci_excludes: float,
    min_independent_events: int,
) -> str:
    for name, value in (
        ("effect", effect),
        ("ci_low", ci_low),
        ("ci_high", ci_high),
        ("q_value", q_value),
        ("minimum_worthwhile_effect", minimum_worthwhile_effect),
        ("q_value_max", q_value_max),
        ("effect_ci_excludes", effect_ci_excludes),
        ("min_independent_events", min_independent_events),
    ):
        if value is not None and not isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not 0 <= q_value <= 1:
        raise ValueError("q_value must be in [0, 1]")
    if ci_low is not None and ci_high is not None and ci_low > ci_high:
        raise ValueError("The lower confidence interval bound must be at most the upper bound")
    if n_independent < min_independent_events or effect is None:
        return "insufficient_evidence"
    if ci_low is None and ci_high is None:
        return "insufficient_evidence"
    if ci_low is None or ci_high is None:
        raise ValueError("A confidence interval must have both bounds")
    if (
        q_value <= q_value_max
        and ci_low > effect_ci_excludes
        and effect >= minimum_worthwhile_effect
    ):
        return "supported"
    if all(ci_low <= bound <= ci_high for bound in (effect_ci_excludes, minimum_worthwhile_effect)):
        return "insufficient_evidence"
    return "not_supported"
