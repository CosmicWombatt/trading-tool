from contextlib import nullcontext

import pytest

from tt.validate.verdicts import judge, q_values


@pytest.mark.parametrize(
    ("p", "q"),
    [
        ([0.01, 0.02, 0.03, 0.20, 1.0], [0.05, 0.05, 0.05, 0.25, 1.0]),
        ([0.20, 0.03, 1.0, 0.01, 0.02], [0.25, 0.05, 1.0, 0.05, 0.05]),
        ([0.04], [0.04]),
        ([], []),
    ],
)
def test_q_values(p: list[float], q: list[float]) -> None:
    assert q_values(p) == pytest.approx(q)


@pytest.mark.parametrize("p", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_q_values_reject_invalid_p(p: float) -> None:
    with pytest.raises(ValueError, match="p-value"):
        q_values([0.1, p])


@pytest.mark.parametrize(
    ("effect", "low", "high", "n", "q", "verdict"),
    [
        (0.15, 0.02, 0.28, 20, 0.10, "supported"),
        (0.15, 0.02, 0.28, 20, 0.1001, "not_supported"),
        (0.15, 0.02, 0.28, 19, 0.01, "insufficient_evidence"),
        (0.10, 0.02, 0.18, 30, 0.01, "supported"),
        (0.09, 0.02, 0.16, 30, 0.01, "not_supported"),
        (0.15, 0.0, 0.30, 30, 0.01, "insufficient_evidence"),
        (0.15, -0.01, 0.30, 30, 0.01, "insufficient_evidence"),
        (0.02, -0.03, 0.07, 30, 0.40, "not_supported"),
        (0.05, -0.02, 0.10, 30, 0.40, "insufficient_evidence"),
        (-0.20, -0.30, -0.10, 30, 1.0, "not_supported"),
        (None, None, None, 0, 1.0, "insufficient_evidence"),
        (0.15, None, None, 30, 1.0, "insufficient_evidence"),
        (0.15, None, 0.30, 30, 1.0, None),
        (0.15, 0.02, None, 30, 1.0, None),
    ],
)
def test_judge(
    effect: float | None,
    low: float | None,
    high: float | None,
    n: int,
    q: float,
    verdict: str | None,
) -> None:
    with pytest.raises(ValueError, match="interval") if verdict is None else nullcontext():
        assert (
            judge(
                effect=effect,
                ci_low=low,
                ci_high=high,
                n_independent=n,
                q_value=q,
                minimum_worthwhile_effect=0.10,
                q_value_max=0.10,
                effect_ci_excludes=0,
                min_independent_events=20,
            )
            == verdict
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"effect": float("nan")},
        {"ci_low": float("-inf")},
        {"ci_high": float("inf")},
        {"q_value": float("nan")},
        {"q_value": -0.01},
        {"q_value": 1.01},
        {"minimum_worthwhile_effect": float("nan")},
        {"q_value_max": float("inf")},
        {"effect_ci_excludes": float("-inf")},
        {"min_independent_events": float("nan")},
        {"ci_low": 0.30, "ci_high": 0.20},
        {"n_independent": 0, "q_value": float("inf")},
    ],
)
def test_judge_rejects_invalid_numbers(overrides: dict) -> None:
    arguments: dict = dict(
        effect=0.15,
        ci_low=0.02,
        ci_high=0.28,
        n_independent=20,
        q_value=0.10,
        minimum_worthwhile_effect=0.10,
        q_value_max=0.10,
        effect_ci_excludes=0,
        min_independent_events=20,
    )
    with pytest.raises(ValueError):
        judge(**(arguments | overrides))
