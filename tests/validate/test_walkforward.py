from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tt.validate.walkforward import Split, holdout_training_cases, walk_forward_splits

START = datetime(2020, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


def test_daily_splits_and_holdout_training() -> None:
    decisions = [START + i * DAY for i in range(100)]
    ends = [decision + 5 * DAY for decision in decisions]
    until = START + 100 * DAY
    splits = walk_forward_splits(decisions, ends, START, until, 5 * DAY)
    assert [split.test_start for split in splits] == [START + i * DAY for i in range(50, 100, 10)]
    assert [split.test_end for split in splits] == [START + i * DAY for i in range(60, 101, 10)]
    assert [split.train for split in splits] == [tuple(range(i)) for i in (41, 51, 61, 71, 81)]
    assert [split.test for split in splits] == [
        tuple(range(50, 60)),
        tuple(range(60, 70)),
        tuple(range(70, 80)),
        tuple(range(80, 90)),
        tuple(range(90, 96)),
    ]
    assert holdout_training_cases(ends, until, 5 * DAY) == tuple(range(91))


def test_empty_blocks_and_shared_boundaries() -> None:
    decisions = [START + i * DAY for i in (49, 50, 60, 60, 100)]
    splits = walk_forward_splits(decisions, decisions, START, START + 100 * DAY, timedelta())
    assert [split.test for split in splits] == [(1,), (2, 3), (), (), (4,)]
    assert [split.train for split in splits] == [(0,), (0, 1), (0, 1, 2, 3)] + [(0, 1, 2, 3)] * 2


@given(
    st.lists(st.tuples(st.integers(0, 105), st.integers(0, 60)), max_size=100),
    st.integers(0, 20),
    st.integers(1, 10),
)
def test_purge_and_embargo_properties(
    cases: list[tuple[int, int]], embargo_days: int, blocks: int
) -> None:
    cases.sort()
    decisions = [START + day * DAY for day, _ in cases]
    ends = [START + (day + horizon) * DAY for day, horizon in cases]
    until = START + 100 * DAY
    embargo = embargo_days * DAY
    splits = walk_forward_splits(decisions, ends, START, until, embargo, blocks=blocks)

    assert len(splits) == blocks
    test_indices = [i for split in splits for i in split.test]
    assert test_indices == sorted(set(test_indices))
    assert test_indices == [
        i
        for i, (decision, end) in enumerate(zip(decisions, ends, strict=True))
        if decision >= START + 50 * DAY and end <= until
    ]
    for block, split in enumerate(splits):
        assert all(decisions[i] < split.test_start for i in split.train)
        assert all(ends[i] + embargo <= split.test_start for i in split.train)
        cutoff = split.test_start - embargo
        changed = [
            max(decision, cutoff + DAY) if end > cutoff else end
            for decision, end in zip(decisions, ends, strict=True)
        ]
        altered = walk_forward_splits(decisions, changed, START, until, embargo, blocks=blocks)
        assert altered[block].train == split.train


def test_purging_prevents_memorising_unfinished_noise_outcomes() -> None:
    # The two rows for each feature share a single future noise outcome. That
    # outcome is still unknown when the block starts, despite the earlier row.
    decisions = [START + (day + offset) * DAY for day in range(50, 100, 10) for offset in (-1, 0)]
    ends = [START + (day + 1) * DAY for day in range(50, 100, 10) for _ in range(2)]
    groups = [i // 2 for i in range(len(decisions))]
    noise = np.random.default_rng(42).choice([-1, 1], size=(1000, 5))
    splits = walk_forward_splits(decisions, ends, START, START + 100 * DAY, DAY)

    def accuracy(folds: Iterable[Split]) -> float:
        correct = []
        for split in folds:
            memorised = {groups[i]: noise[:, groups[i]] for i in split.train}
            correct.extend(memorised.get(groups[i], 1) == noise[:, groups[i]] for i in split.test)
        return float(np.mean(correct))

    unpurged = [
        replace(
            split, train=tuple(i for i, time in enumerate(decisions) if time < split.test_start)
        )
        for split in splits
    ]
    assert abs(accuracy(splits) - 0.5) < 0.025
    assert accuracy(unpurged) > 0.75


@pytest.mark.parametrize(
    ("decisions", "message"),
    [
        ([START - DAY, START + DAY], "before the window"),
        ([START + 2 * DAY, START + DAY], "sorted"),
        ([START.replace(tzinfo=None), START + DAY], "UTC"),
        ([START.astimezone(timezone(timedelta(hours=10))), START + DAY], "UTC"),
    ],
)
def test_unusable_cases_are_refused(decisions: list[datetime], message: str) -> None:
    ends = [START + 3 * DAY] * 2
    with pytest.raises(ValueError, match=message):
        walk_forward_splits(decisions, ends, START, START + 10 * DAY, DAY)
