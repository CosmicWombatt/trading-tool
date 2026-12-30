"""Run and summarise a fixed set of comparator experiments."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from itertools import groupby
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tt.registry.families import Family
    from tt.validate.result import Comparison

FIXED_SEED = 20261230
SEED = int(os.environ.get("SYNTHETIC_SEED", FIXED_SEED))


@dataclass(frozen=True)
class Case:
    index: int
    name: str
    family: Family
    planted: bool = False


type Compare = Callable[[Case, int], Comparison]
type Prepare = Callable[[Path, int], Compare]
type RunSuite = Callable[[Sequence[Case], Prepare], None]


@dataclass(frozen=True)
class Score:
    p: float
    supported: bool
    effect: float | None
    n_independent: int


def limit_worker_threads() -> None:
    # The pool invokes this before it unpickles the first simulation.
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ):
        os.environ[variable] = "1"


def allow_few_draws() -> None:
    """Lift only the 1,000-draw floor for real families; a p-value is valid at any count."""
    for name in ("event", "scenario", "state", "strategy", "timing"):
        module = import_module(f"tt.validate.{name}")
        module.__dict__["draw_count"] = lambda family: family.comparator["draws"]


def simulate(
    prepare: Prepare, cases: Sequence[Case], root: Path, simulation: int
) -> list[Score | str]:
    from numpy.random import SeedSequence

    from tt.validate.verdicts import judge

    allow_few_draws()
    results: list[Score | str] = []
    with TemporaryDirectory(dir=root) as scratch:
        compare = prepare(Path(scratch), simulation)
        for case in cases:
            try:
                seed = int(
                    SeedSequence([SEED, case.index, simulation]).generate_state(1, dtype="uint64")[
                        0
                    ]
                )
                comparison = compare(case, seed)
                verdict = judge(
                    effect=comparison.effect,
                    ci_low=comparison.ci_low,
                    ci_high=comparison.ci_high,
                    n_independent=comparison.n_independent,
                    q_value=comparison.p_value,
                    minimum_worthwhile_effect=case.family.minimum_worthwhile_effect,
                    q_value_max=float(case.family.evidence_required["q_value_max"]),
                    effect_ci_excludes=float(case.family.evidence_required["effect_ci_excludes"]),
                    min_independent_events=int(
                        case.family.evidence_required["min_independent_events"]
                    ),
                )
                results.append(
                    Score(
                        comparison.p_value,
                        verdict == "supported",
                        comparison.effect,
                        comparison.n_independent,
                    )
                )
            except Exception as error:
                results.append(f"{type(error).__name__}: {error}")
    return results


@dataclass(frozen=True)
class Rate:
    case: Case
    attempts: int
    scored: int
    p05: float | None
    p10: float | None
    supported: float | None
    mean_effect: float | None
    median_independent: float | None
    errors: dict[str, list[int]]

    @classmethod
    def from_results(cls, case: Case, results: Sequence[Score | str]) -> Rate:
        scores = []
        errors: dict[str, list[int]] = defaultdict(list)
        for index, result in enumerate(results):
            if isinstance(result, Score):
                scores.append(result)
            else:
                errors[result].append(index)
        effects = [score.effect for score in scores if score.effect is not None]
        return cls(
            case,
            len(results),
            len(scores),
            mean(score.p <= 0.05 for score in scores) if scores else None,
            mean(score.p <= 0.10 for score in scores) if scores else None,
            mean(score.supported for score in scores) if scores else None,
            mean(effects) if effects else None,
            median(score.n_independent for score in scores) if scores else None,
            dict(errors),
        )

    def failure(self) -> str | None:
        if self.errors:
            return f"{sum(map(len, self.errors.values()))} simulation(s) raised"
        assert self.p05 is not None
        if self.case.planted and self.p05 < 0.50:
            return f"{self.p05:.1%} below 50%"
        if not self.case.planted and self.p05 > 0.07:
            return f"{self.p05:.1%} above 7%"
        return None

    def cells(self) -> tuple[str, ...]:
        def number(value: float | None, spec: str) -> str:
            return "—" if value is None else format(value, spec)

        return (
            self.case.family.claim_type,
            self.case.name,
            "planted" if self.case.planted else "null",
            f"{self.scored}/{self.attempts}",
            number(self.p05, ".1%"),
            number(self.p10, ".1%"),
            number(self.supported, ".1%"),
            number(self.mean_effect, ".5f"),
            number(self.median_independent, "g"),
            self.failure() or "pass",
        )

    def error_lines(self) -> list[str]:
        lines = []
        for message, indices in self.errors.items():
            ranges = []
            for _, group in groupby(enumerate(indices), key=lambda pair: pair[1] - pair[0]):
                consecutive = [index for _, index in group]
                lo, hi = consecutive[0], consecutive[-1]
                ranges.append(str(lo) if lo == hi else f"{lo}..{hi}")
            simulations = ", ".join(ranges)
            lines.append(
                f"{self.case.name} seed [{SEED}, {self.case.index}, i], i={simulations}: {message}"
            )
        return lines
