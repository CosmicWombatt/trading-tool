from dataclasses import replace

import pytest

from tt.registry.runs import Metric
from tt.validate.result import Comparison, no_cases

SERIES = "BTC.spot.test"


def test_comparison_metrics() -> None:
    comparison = Comparison(
        effect=0.15,
        ci_low=0.05,
        ci_high=0.25,
        p_value=0.03,
        n_independent=4,
        counts=dict(used=4, unfinished=1, overlapping=2, not_enterable=3, no_match=0),
        details={"baseline": 0.2, "observed": 0.35},
    )
    assert comparison.metrics(SERIES) == [
        Metric(SERIES, "effect", 0.15, 0.05, 0.25),
        Metric(SERIES, "p_value", 0.03),
        Metric(SERIES, "n_independent", 4),
        Metric(SERIES, "cases_used", 4),
        Metric(SERIES, "cases_unfinished", 1),
        Metric(SERIES, "cases_overlapping", 2),
        Metric(SERIES, "cases_not_enterable", 3),
        Metric(SERIES, "cases_no_match", 0),
        Metric(SERIES, "baseline", 0.2),
        Metric(SERIES, "observed", 0.35),
    ]


def test_no_cases_metrics() -> None:
    counts = dict(used=0, unfinished=1, overlapping=0, not_enterable=0, no_match=2)
    comparison = no_cases(counts)
    assert comparison == Comparison(None, None, None, 1.0, 0, counts, {})
    assert comparison.metrics(SERIES) == [
        Metric(SERIES, "p_value", 1.0),
        Metric(SERIES, "n_independent", 0),
        Metric(SERIES, "cases_used", 0),
        Metric(SERIES, "cases_unfinished", 1),
        Metric(SERIES, "cases_overlapping", 0),
        Metric(SERIES, "cases_not_enterable", 0),
        Metric(SERIES, "cases_no_match", 2),
    ]


@pytest.mark.parametrize("name", ["effect", "p_value", "n_independent", "cases_used"])
def test_comparison_rejects_metric_name_clashes(name: str) -> None:
    comparison = Comparison(0.1, None, None, 0.5, 1, {"used": 1}, {name: 0.1})
    with pytest.raises(ValueError):
        comparison.metrics(SERIES)


@pytest.mark.parametrize(
    "comparison",
    [
        replace(no_cases({}), p_value=float("nan")),
        replace(no_cases({}), effect=float("nan")),
        replace(no_cases({}), effect=0.1, ci_low=float("nan")),
        replace(no_cases({}), effect=0.1, ci_high=float("inf")),
        replace(no_cases({}), details={"baseline": float("nan")}),
    ],
)
def test_comparison_rejects_non_finite_values(comparison: Comparison) -> None:
    with pytest.raises(ValueError):
        comparison.metrics(SERIES)
