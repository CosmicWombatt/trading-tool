"""Deflated Sharpe using daily, non-annualised inputs."""

from math import e, isfinite, sqrt

from numpy import euler_gamma
from scipy.stats import norm


def expected_max_sharpe(variance: float, trials: int) -> float:
    """Estimate the largest daily Sharpe expected by chance across the trials."""
    if trials == 1:
        return 0.0
    # The inverse survival function gives ppf(1 - p) without rounding away p.
    return sqrt(variance) * (
        (1 - euler_gamma) * float(norm.isf(1 / trials))
        + euler_gamma * float(norm.isf(1 / (trials * e)))
    )


def deflated_sharpe(
    sharpe: float, benchmark: float, days: float, skewness: float, kurtosis: float
) -> float | None:
    """Return the probability of beating the daily benchmark, or None if undefined."""
    if not all(map(isfinite, (sharpe, benchmark, days, skewness, kurtosis))) or days < 2:
        return None
    variance_term = 1 - skewness * sharpe + (kurtosis - 1) / 4 * sharpe * sharpe
    if not isfinite(variance_term) or variance_term <= 0:
        return None
    return float(norm.cdf((sharpe - benchmark) * sqrt(days - 1) / sqrt(variance_term)))
