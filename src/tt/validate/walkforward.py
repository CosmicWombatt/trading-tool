"""Chronological splits with outcome purging and an embargo before each test block."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import chain, pairwise


@dataclass(frozen=True)
class Split:
    train: tuple[int, ...]
    test: tuple[int, ...]
    test_start: datetime
    test_end: datetime


def _require_utc(times: Iterable[datetime]) -> None:
    if any(time.utcoffset() != timedelta() for time in times):
        raise ValueError("All timestamps must be UTC-aware")


def walk_forward_splits(
    decided_at: Sequence[datetime],
    outcome_end: Sequence[datetime],
    start: datetime,
    until: datetime,
    embargo: timedelta,
    blocks: int = 5,
) -> list[Split]:
    """Split the second half into test blocks, retaining original case indices."""
    _require_utc(chain((start, until), decided_at, outcome_end))
    start, until = start.astimezone(UTC), until.astimezone(UTC)
    if start >= until or blocks < 1 or embargo < timedelta():
        raise ValueError("Require start < until, positive blocks and a non-negative embargo")
    if len(decided_at) != len(outcome_end):
        raise ValueError("Every decision must have an outcome end")
    if any(first > second for first, second in pairwise(decided_at)):
        raise ValueError("Decisions must be sorted in ascending order")
    if decided_at and decided_at[0] < start:
        raise ValueError("A case was decided before the window starts")
    cases = tuple(zip(decided_at, outcome_end, strict=True))
    if any(end < decision for decision, end in cases):
        raise ValueError("An outcome cannot end before its decision")

    midpoint = start + (until - start) / 2
    span = until - midpoint
    boundaries = [midpoint + span * i / blocks for i in range(blocks)] + [until]
    splits = []
    for block, (a, b) in enumerate(pairwise(boundaries), start=1):
        cutoff = a - embargo
        train = tuple(
            i for i, (decision, end) in enumerate(cases) if end <= cutoff and decision < a
        )
        test = tuple(
            i
            for i, (decision, end) in enumerate(cases)
            if a <= decision and (decision < b or block == blocks) and end <= until
        )
        splits.append(Split(train, test, a, b))
    return splits


def holdout_training_cases(
    outcome_end: Sequence[datetime], holdout_start: datetime, embargo: timedelta
) -> tuple[int, ...]:
    """Return indices of outcomes known by the cutoff for fitting before holdout."""
    _require_utc(chain((holdout_start,), outcome_end))
    if embargo < timedelta():
        raise ValueError("Embargo must be non-negative")
    cutoff = holdout_start.astimezone(UTC) - embargo
    return tuple(i for i, end in enumerate(outcome_end) if end <= cutoff)
