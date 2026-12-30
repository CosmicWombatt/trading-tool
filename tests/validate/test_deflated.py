from math import sqrt

import pytest

from tt.validate.deflated import deflated_sharpe, expected_max_sharpe


@pytest.mark.parametrize(("trials", "expected"), [(100, 0.9004), (46, 0.9505)])
def test_paper_example(trials: int, expected: float) -> None:
    sharpe = 2.5 / sqrt(250)
    benchmark = expected_max_sharpe(0.5 / 250, trials)
    if trials == 100:
        assert round(benchmark, 4) == 0.1132
    probability = deflated_sharpe(sharpe, benchmark, 1250, -3, 10)
    assert probability is not None
    assert round(probability, 4) == expected


def test_one_trial_has_zero_benchmark() -> None:
    assert expected_max_sharpe(0.5 / 250, 1) == 0


@pytest.mark.parametrize(
    "inputs",
    [
        (0.2, 0.1, 1, 0, 3),
        (float("nan"), 0.1, 20, 0, 3),
        (0.2, float("inf"), 20, 0, 3),
        (0.2, 0.1, float("inf"), 0, 3),
        (0.2, 0.1, 20, float("inf"), 3),
        (0.2, 0.1, 20, 0, float("nan")),
        (1, 0.1, 20, 1, 1),
        (1, 0.1, 20, 2, 1),
    ],
)
def test_undefined_deflated_sharpe(inputs: tuple[float, float, float, float, float]) -> None:
    assert deflated_sharpe(*inputs) is None
