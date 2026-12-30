import numpy as np
import pytest
from arch.bootstrap import optimal_block_length
from hypothesis import given
from hypothesis import strategies as st
from numpy.random import Generator
from numpy.typing import NDArray
from scipy.stats import binom, norm

from tt.validate.stats import (
    Estimate,
    StatsError,
    block_length,
    draw_p_value,
    mean_interval,
    newey_west_difference,
    poisson_binomial_tail,
    stationary_bootstrap,
)


def _mean(values: NDArray[np.float64]) -> float:
    return float(values.mean())


def _ar1(rng: Generator, size: int, coefficient: float) -> NDArray[np.float64]:
    values = rng.normal(size=size)
    for index in range(1, size):
        values[index] += coefficient * values[index - 1]
    return values


def test_draw_p_value_counts_ties_and_undefined_draws() -> None:
    assert draw_p_value(3, [1, 2, 3, 4]) == 0.6
    assert draw_p_value(3, [1, 2, 3, 4], undefined=1) == 4 / 6
    assert draw_p_value(0.3, [0.1 + 0.2, 0.0]) == 2 / 3
    assert draw_p_value(0.1 + 0.2, [0.3, 0.0]) == 2 / 3
    assert draw_p_value(-1e6, [-1e6 - 0.5e-6, -1e6 - 2e-6]) == 2 / 3


def test_draw_p_value_does_not_round_the_tolerance_outward() -> None:
    observed = 0.1
    tolerance = 1e-12
    just_outside = observed - tolerance
    just_inside = np.nextafter(just_outside, observed)
    assert observed - just_inside <= tolerance < observed - just_outside
    assert draw_p_value(observed, [just_outside, just_inside]) == 2 / 3


@pytest.mark.parametrize(
    ("probabilities", "hits", "expected"),
    [
        ([0.25, 0.25, 0.25], 2, 0.15625),
        ([0.5, 0.25], 1, 0.625),
        ([0.5, 0.25], 2, 0.125),
        ([0.5, 0.25], 0, 1.0),
        ([0.0, 0.5], 2, 0.0),
        ([1.0, 1.0], 2, 1.0),
    ],
)
def test_poisson_binomial_hand_checked(
    probabilities: list[float], hits: int, expected: float
) -> None:
    assert poisson_binomial_tail(probabilities, hits) == expected


def test_poisson_binomial_preserves_small_tails() -> None:
    assert poisson_binomial_tail([2**-30, 2**-30], 2) == 2**-60


@given(
    n=st.integers(min_value=1, max_value=40),
    p=st.floats(min_value=0, max_value=1),
    data=st.data(),
)
def test_poisson_binomial_matches_binomial_for_equal_probabilities(
    n: int, p: float, data: st.DataObject
) -> None:
    hits = data.draw(st.integers(min_value=0, max_value=n))
    assert poisson_binomial_tail(np.full(n, p), hits) == pytest.approx(
        binom.sf(hits - 1, n, p), rel=1e-10, abs=1e-15
    )


@pytest.mark.parametrize(
    ("lags", "variance", "expected_se"), [(0, 25 / 18, 1.1785113), (1, 37 / 36, 1.0137938)]
)
def test_newey_west_hand_checked(lags: int, variance: float, expected_se: float) -> None:
    # The on and off means are 4 and 0, with residuals [0, 2, -2, 1, -1].
    effect, se, p_value = newey_west_difference([1, 1, 1, 0, 0], [4, 6, 2, 1, -1], lags)
    assert effect == pytest.approx(4.0)
    assert se == pytest.approx(expected_se, abs=1e-7)
    assert se**2 == pytest.approx(variance)
    assert p_value == pytest.approx(norm.sf(4 / se))


def test_mean_interval_for_constant_values() -> None:
    assert mean_interval(np.full(400, 0.1), 99, np.random.default_rng(10)) == (0.1, 0.1)


def test_mean_interval_width_for_independent_normals() -> None:
    rng = np.random.default_rng(11)
    values = rng.normal(size=400)
    low, high = mean_interval(values, 2999, rng)
    expected_width = 2 * 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    assert low < values.mean() < high
    assert high - low == pytest.approx(expected_width, rel=0.10)


def test_block_length_uses_minimum_then_caps_with_floor_of_one() -> None:
    assert block_length(np.ones(100), minimum=5) == 5
    assert block_length(np.arange(100, dtype=float), minimum=50) == 20
    assert block_length([1, 2, 3], minimum=5) == 1


def test_block_length_is_larger_for_autocorrelated_values() -> None:
    rng = np.random.default_rng(12)
    values = _ar1(rng, 1000, 0.95)
    assert block_length(values, minimum=1) > block_length(rng.permutation(values), minimum=1)


def test_block_length_uses_the_stationary_estimate() -> None:
    values = _ar1(np.random.default_rng(28), 1000, 0.8)
    expected = optimal_block_length(values)["stationary"].iloc[0]
    assert 1 < expected < 200
    assert block_length(values, minimum=1) == expected


def test_stationary_bootstrap_honours_fractional_blocks() -> None:
    size, breaks, rows = 1000, 0, 0

    def count_breaks(positions: NDArray[np.float64]) -> float:
        nonlocal breaks, rows
        breaks += int(np.count_nonzero(positions[1:] != (positions[:-1] + 1) % size))
        rows += size
        return 0.0

    stationary_bootstrap(
        [np.arange(size, dtype=float)], count_breaks, 100, 2.5, np.random.default_rng(29)
    )
    assert rows / breaks == pytest.approx(2.5, rel=0.05)


def test_stationary_bootstrap_centres_on_the_observed_effect() -> None:
    # Centred on the effect of 1 the draws are [1, 1, 1, -1]: three reach it.
    effects = iter([1.0, 2.0, 2.0, 2.0, 0.0])
    result = stationary_bootstrap(
        [[1.0, 2.0]], lambda _: next(effects), 4, 1, np.random.default_rng(30)
    )
    assert result.p_value == 4 / 5


def test_stationary_bootstrap_constant_mean() -> None:
    draws = 199
    result = stationary_bootstrap([np.full(100, 2.0)], _mean, draws, 5, np.random.default_rng(13))
    assert result == Estimate(2.0, 2.0, 2.0, 1 / (1 + draws))


def test_stationary_bootstrap_zero_mean() -> None:
    values = np.tile([-1.0, 1.0], 100)
    result = stationary_bootstrap([values], _mean, 999, 1, np.random.default_rng(14))
    assert result.effect == 0.0
    assert 0.4 <= result.p_value <= 0.6


def test_stationary_bootstrap_keeps_columns_paired() -> None:
    a = np.random.default_rng(15).normal(size=100)
    b = a - 1

    def paired_difference(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        np.testing.assert_array_equal(b, a - 1)
        return _mean(a - b)

    result = stationary_bootstrap([a, b], paired_difference, 199, 5, np.random.default_rng(16))
    assert result.effect == pytest.approx(1.0)
    assert (result.ci_low, result.ci_high) == pytest.approx((1.0, 1.0))


@pytest.mark.parametrize("undefined", [1, 2, 3, 40])
def test_stationary_bootstrap_undefined_draws_and_five_percent_boundary(undefined: int) -> None:
    draws = 40
    # Of the defined draws, two centred effects reach the observed effect of 1.
    defined = [3.0, 2.0, 1.0] + [0.0] * draws
    effects = iter([1.0, *([np.nan] * undefined), *defined[: draws - undefined]])
    result = stationary_bootstrap(
        [[1.0, 2.0, 3.0]], lambda _: next(effects), draws, 1, np.random.default_rng(17)
    )
    assert result.effect == 1.0
    if undefined > 2:
        assert (result.ci_low, result.ci_high) == (None, None)
        assert result.p_value == 1.0
    else:
        assert (result.ci_low, result.ci_high) == pytest.approx(
            np.percentile(defined[: draws - undefined], [2.5, 97.5])
        )
        assert result.p_value == (1 + undefined + 2) / (1 + draws)


def test_stationary_bootstrap_interval_widens_with_longer_blocks() -> None:
    values = _ar1(np.random.default_rng(18), 1000, 0.8)
    iid = stationary_bootstrap([values], _mean, 999, 1, np.random.default_rng(19))
    dependent = stationary_bootstrap([values], _mean, 999, 30, np.random.default_rng(19))
    assert iid.ci_low is not None and iid.ci_high is not None
    assert dependent.ci_low is not None and dependent.ci_high is not None
    assert dependent.ci_high - dependent.ci_low >= 1.5 * (iid.ci_high - iid.ci_low)


def test_stationary_bootstrap_null_calibration() -> None:
    rng = np.random.default_rng(20)
    samples = rng.normal(size=(200, 200))
    p_values = [stationary_bootstrap([values], _mean, 199, 5, rng).p_value for values in samples]
    rejection_share = np.mean(np.array(p_values) <= 0.10)
    assert 0.05 <= rejection_share <= 0.16


def test_bootstraps_are_seeded_and_only_use_the_supplied_generators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = np.arange(20, dtype=float)
    generators = [np.random.default_rng(21) for _ in range(4)]
    global_before = np.random.get_state(legacy=True)

    def unexpected_generator() -> Generator:
        pytest.fail("the bootstrap created a generator")

    monkeypatch.setattr(np.random, "default_rng", unexpected_generator)
    assert mean_interval(values, 99, generators[0]) == mean_interval(values, 99, generators[1])
    assert stationary_bootstrap([values], _mean, 99, 2.5, generators[2]) == stationary_bootstrap(
        [values], _mean, 99, 2.5, generators[3]
    )
    global_after = np.random.get_state(legacy=True)
    np.testing.assert_array_equal(global_after[1], global_before[1])
    assert global_after[0] == global_before[0]
    assert global_after[2:] == global_before[2:]


@pytest.mark.parametrize("values", [[], [np.nan], [np.inf], [-np.inf], [[1.0, 2.0]]])
def test_statistics_reject_empty_nonfinite_or_nonvector_inputs(values: list[float]) -> None:
    rng = np.random.default_rng(22)
    with pytest.raises(StatsError):
        draw_p_value(1.0, values)
    with pytest.raises(StatsError):
        mean_interval(values, 1, rng)
    with pytest.raises(StatsError):
        poisson_binomial_tail(values, 0)
    with pytest.raises(StatsError):
        block_length(values, 1)
    with pytest.raises(StatsError):
        stationary_bootstrap([values], _mean, 1, 1, rng)
    with pytest.raises(StatsError):
        newey_west_difference(values, [1.0], 0)
    with pytest.raises(StatsError):
        newey_west_difference([True], values, 0)


@pytest.mark.parametrize("observed", [np.nan, np.inf, -np.inf])
def test_draw_p_value_rejects_nonfinite_observed(observed: float) -> None:
    with pytest.raises(StatsError):
        draw_p_value(observed, [1.0])


def test_draw_p_value_rejects_negative_undefined_count() -> None:
    with pytest.raises(StatsError):
        draw_p_value(1.0, [1.0], undefined=-1)


@pytest.mark.parametrize("draws", [0, -1, 1.5, np.nan])
def test_bootstraps_reject_invalid_draw_counts(draws: int) -> None:
    rng = np.random.default_rng(23)
    with pytest.raises(StatsError):
        mean_interval([1.0], draws, rng)
    with pytest.raises(StatsError):
        stationary_bootstrap([[1.0]], _mean, draws, 1, rng)


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_poisson_binomial_rejects_probabilities_out_of_range(probability: float) -> None:
    with pytest.raises(StatsError):
        poisson_binomial_tail([0.5, probability], 0)


@pytest.mark.parametrize("hits", [-1, 3, 0.5])
def test_poisson_binomial_rejects_invalid_hits(hits: int) -> None:
    with pytest.raises(StatsError):
        poisson_binomial_tail([0.5, 0.25], hits)


@pytest.mark.parametrize("minimum", [np.nan, np.inf, -np.inf])
def test_block_length_rejects_nonfinite_minimum(minimum: float) -> None:
    with pytest.raises(StatsError):
        block_length([1.0], minimum)


@pytest.mark.parametrize("block", [0, 0.5, -1, np.nan, np.inf])
def test_stationary_bootstrap_rejects_invalid_block(block: float) -> None:
    with pytest.raises(StatsError):
        stationary_bootstrap([[1.0]], _mean, 1, block, np.random.default_rng(24))


@pytest.mark.parametrize("columns", [[], [[1.0, 2.0], [1.0]]])
def test_stationary_bootstrap_rejects_missing_or_misaligned_columns(
    columns: list[list[float]],
) -> None:
    with pytest.raises(StatsError):
        stationary_bootstrap(columns, _mean, 1, 1, np.random.default_rng(25))


@pytest.mark.parametrize("effect", [np.nan, np.inf, -np.inf])
def test_stationary_bootstrap_rejects_nonfinite_original_effect(effect: float) -> None:
    with pytest.raises(StatsError):
        stationary_bootstrap([[1.0]], lambda _: effect, 1, 1, np.random.default_rng(26))


@pytest.mark.parametrize("effects", [[], [1.0]])
def test_stationary_bootstrap_propagates_statistic_errors(effects: list[float]) -> None:
    iterator = iter(effects)

    def statistic(_: NDArray[np.float64]) -> float:
        return next(iterator)

    with pytest.raises(StopIteration):
        stationary_bootstrap([[1.0]], statistic, 1, 1, np.random.default_rng(27))


@pytest.mark.parametrize(
    ("state", "outcomes", "lags"),
    [
        ([True, False], [1.0], 0),
        ([True, True], [1.0, 2.0], 0),
        ([False, False], [1.0, 2.0], 0),
        ([0, 2, 0], [1.0, 2.0, 3.0], 0),
        ([True, False, True], [1.0, 2.0, 3.0], -1),
        ([True, False, True], [1.0, 2.0, 3.0], 3),
        ([True, False, True], [1.0, 2.0, 3.0], 0.5),
        ([True, False, True, False], [3.0, 2.0, 3.0, 2.0], 0),
        ([1, 1, 1, 0, 0, 0], [0.1 + 0.2, 0.3, 0.3, 0.1, 0.1, 0.1], 1),
    ],
)
def test_newey_west_rejects_invalid_inputs(
    state: list[float], outcomes: list[float], lags: int
) -> None:
    with pytest.raises(StatsError):
        newey_west_difference(state, outcomes, lags)


def test_stationary_bootstrap_can_centre_on_the_resampled_mean() -> None:
    effects = [1.0, 2.0, 2.0, 2.0, 0.0]
    observed = iter(effects)
    resampled = iter(effects)
    original = stationary_bootstrap(
        [[1.0, 2.0]], lambda _: next(observed), 4, 1, np.random.default_rng(31)
    )
    centred = stationary_bootstrap(
        [[1.0, 2.0]],
        lambda _: next(resampled),
        4,
        1,
        np.random.default_rng(31),
        centre_on_resampled_mean=True,
    )
    assert centred == Estimate(original.effect, original.ci_low, original.ci_high, 1 / 5)
    assert original.p_value == 4 / 5
