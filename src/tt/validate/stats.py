"""Statistical estimates and tests shared by the claim-type comparators."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite, nextafter
from operator import index

import numpy as np
from arch.bootstrap import StationaryBootstrap, optimal_block_length
from numpy.random import Generator
from numpy.typing import NDArray
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS

type _Vector = Sequence[float] | NDArray[np.floating | np.integer | np.bool_]
type _FloatVector = NDArray[np.float64]


class StatsError(ValueError):
    """Invalid data or settings for a statistical estimate or test."""


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a two-sided interval and a one-sided p-value."""

    effect: float
    ci_low: float | None
    ci_high: float | None
    p_value: float


def _finite_vector(values: _Vector, name: str) -> _FloatVector:
    try:
        data = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StatsError(f"{name} must be a non-empty, finite 1-D array") from exc
    if data.ndim != 1 or not data.size or not np.all(np.isfinite(data)):
        raise StatsError(f"{name} must be a non-empty, finite 1-D array")
    return data


def _integer(value: int, name: str) -> int:
    try:
        return index(value)
    except TypeError as exc:
        raise StatsError(f"{name} must be an integer") from exc


def _draw_count(draws: int, rng: Generator) -> int:
    draws = _integer(draws, "draws")
    if draws < 1:
        raise StatsError("draws must be at least 1")
    if not isinstance(rng, Generator):
        raise StatsError("rng must be a numpy.random.Generator")
    return draws


def _percentile_interval(values: _Vector) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def draw_p_value(observed: float, drawn: _Vector, undefined: int = 0) -> float:
    """Return the upper-tail draw p-value, counting ties and undefined draws as extreme."""
    data = _finite_vector(drawn, "drawn")
    observed = float(observed)
    if not isfinite(observed):
        raise StatsError("observed must be finite")
    undefined = _integer(undefined, "undefined")
    if undefined < 0:
        raise StatsError("undefined must be non-negative")

    tolerance = 1e-12 * max(1.0, abs(observed))
    cutoff = observed - tolerance
    # Exclude the rounded cutoff itself if it fell outside the tolerance.
    if observed - cutoff > tolerance:
        cutoff = nextafter(cutoff, observed)
    extreme = int(np.count_nonzero(data >= cutoff))
    return (1 + undefined + extreme) / (1 + len(data) + undefined)


def mean_interval(values: _Vector, draws: int, rng: Generator) -> tuple[float, float]:
    """Return an ordinary bootstrap 95% percentile interval for the mean."""
    data = _finite_vector(values, "values")
    draws = _draw_count(draws, rng)
    if np.all(data == data[0]):
        return float(data[0]), float(data[0])

    means = np.empty(draws)
    for draw in range(draws):
        means[draw] = rng.choice(data, size=len(data), replace=True).mean()
    return _percentile_interval(means)


def poisson_binomial_tail(probabilities: _Vector, hits: int) -> float:
    """Return the probability of at least hits successes in independent trials."""
    chances = _finite_vector(probabilities, "probabilities")
    if np.any((chances < 0) | (chances > 1)):
        raise StatsError("probabilities must be between 0 and 1")
    hits = _integer(hits, "hits")
    if not 0 <= hits <= len(chances):
        raise StatsError("hits must be between 0 and the number of trials")
    if hits == 0:
        return 1.0

    # Track masses below hits and accumulate the tail directly to preserve small probabilities.
    mass = np.zeros(hits)
    mass[0] = 1.0
    tail = 0.0
    for probability in chances:
        tail += mass[-1] * probability
        mass[1:] = (1 - probability) * mass[1:] + probability * mass[:-1]
        mass[0] *= 1 - probability
    return float(np.clip(tail, 0.0, 1.0))


def block_length(values: _Vector, minimum: float) -> float:
    """Choose a stationary block length, capped at a fifth of the sample with a floor of one."""
    data = _finite_vector(values, "values")
    if not isfinite(minimum):
        raise StatsError("minimum must be finite")

    chosen = minimum
    # arch requires at least 11 rows and the estimator is undefined for constant data.
    if len(data) >= 11 and np.any(data != data[0]):
        automatic = float(optimal_block_length(data)["stationary"].iloc[0])
        if isfinite(automatic):
            chosen = max(minimum, automatic)
    return max(1.0, min(float(chosen), len(data) / 5))


def stationary_bootstrap(
    columns: Sequence[_Vector],
    statistic: Callable[..., float],
    draws: int,
    block: float,
    rng: Generator,
    *,
    centre_on_resampled_mean: bool = False,
) -> Estimate:
    """Estimate a statistic with paired stationary resamples and a centred null distribution."""
    data = tuple(_finite_vector(column, "column") for column in columns)
    if not data or any(len(column) != len(data[0]) for column in data):
        raise StatsError("columns must contain at least one column and have equal lengths")
    draws = _draw_count(draws, rng)
    if not isfinite(block) or block < 1:
        raise StatsError("block must be finite and at least 1")

    effect = float(statistic(*data))
    if not isfinite(effect):
        raise StatsError("statistic must be finite on the original data")

    # arch accepts fractional stationary lengths, though its signature annotates int.
    bootstrap = StationaryBootstrap(block, *data, seed=rng)  # pyright: ignore[reportArgumentType]
    resampled = []
    undefined = 0
    for sample, _ in bootstrap.bootstrap(draws):
        value = float(statistic(*sample))
        if isfinite(value):
            resampled.append(value)
        else:
            undefined += 1

    if 20 * undefined > draws:
        return Estimate(effect, None, None, 1.0)

    low, high = _percentile_interval(resampled)
    samples = np.asarray(resampled)
    centre = samples.mean() if centre_on_resampled_mean else effect
    p_value = draw_p_value(effect, samples - centre, undefined)
    return Estimate(effect, low, high, p_value)


def newey_west_difference(
    state: _Vector, outcomes: _Vector, lags: int
) -> tuple[float, float, float]:
    """Return the on-minus-off mean, its HAC standard error and its upper-tail p-value."""
    indicator = _finite_vector(state, "state")
    values = _finite_vector(outcomes, "outcomes")
    if len(indicator) != len(values):
        raise StatsError("state and outcomes must have equal lengths")
    lags = _integer(lags, "lags")
    if not 0 <= lags < len(values):
        raise StatsError("lags must be non-negative and smaller than the sample")
    if np.any((indicator != 0) & (indicator != 1)):
        raise StatsError("state must be boolean")

    mask = indicator == 1
    if mask.all() or not mask.any():
        raise StatsError("both states must be present")

    design = np.column_stack((np.ones(len(values)), indicator))
    result = OLS(values, design).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": lags, "kernel": "bartlett", "use_correction": False},
    )
    effect = float(result.params[1])
    se = float(result.bse[1])
    # A perfect fit leaves tiny non-zero residuals due to roundoff.
    if not isfinite(se) or se <= 1e-12 * float(np.abs(values).max()):
        raise StatsError("standard error must be finite and positive")
    return effect, se, float(norm.sf(effect / se))
