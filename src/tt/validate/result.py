"""Comparison results and their registry metrics."""

from dataclasses import dataclass
from math import isfinite

from tt.engine.simulator import Trade


@dataclass(frozen=True)
class Metric:
    series: str
    metric: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None


@dataclass(frozen=True)
class RunOutput:
    metrics: list[Metric]
    trades: tuple[Trade, ...] = ()


@dataclass(frozen=True)
class Comparison:
    """The estimate, evidence and case counts for one comparison."""

    effect: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float
    n_independent: int
    counts: dict[str, int]
    details: dict[str, float]

    def metrics(self, series: str) -> list[Metric]:
        """Return the ordered registry metrics for this comparison."""
        metrics = []
        if self.effect is not None:
            metrics.append(Metric(series, "effect", self.effect, self.ci_low, self.ci_high))
        metrics.append(Metric(series, "p_value", self.p_value))
        metrics.append(Metric(series, "n_independent", self.n_independent))
        metrics.extend(
            Metric(series, f"cases_{reason}", count) for reason, count in self.counts.items()
        )
        metrics.extend(Metric(series, name, value) for name, value in self.details.items())

        names: set[str] = set()
        for metric in metrics:
            if metric.metric in names:
                raise ValueError(f"duplicate metric name: {metric.metric!r}")
            if any(
                value is not None and not isfinite(value)
                for value in (metric.value, metric.ci_low, metric.ci_high)
            ):
                raise ValueError(f"metric {metric.metric!r} must be finite")
            names.add(metric.metric)
        return metrics


def no_cases(counts: dict[str, int]) -> Comparison:
    """Return a comparison with no usable cases and the recorded counts."""
    return Comparison(None, None, None, 1.0, 0, counts, {})
