"""Shared causal-prefix checks for signals and detectors."""

from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from random import Random
from typing import cast

import polars as pl
from polars.testing import assert_frame_equal


def _known_by(frame: pl.DataFrame, column: str, cutoff: datetime) -> pl.Expr:
    limit = pl.lit(cutoff)
    dtype = frame.schema[column]
    if isinstance(dtype, pl.Datetime) and dtype.time_unit == "ns":
        # A comparison to a Python datetime would otherwise round the column to microseconds.
        limit = limit.cast(dtype)
    return pl.col(column) <= limit


def assert_no_lookahead(
    compute: Callable[[dict[str, pl.DataFrame]], pl.DataFrame],
    data: Mapping[str, pl.DataFrame],
    times: Iterable[datetime],
    known_at: str,
) -> None:
    """Compare exact output prefixes using independent frames in input row order."""
    full = compute({name: frame.clone() for name, frame in data.items()}).clone()
    assert known_at in full.columns, f"output is missing {known_at}"
    assert not full[known_at].null_count(), f"output has null {known_at}"
    for cutoff in times:
        visible = {
            name: frame.filter(_known_by(frame, "available_at", cutoff))
            for name, frame in data.items()
        }
        actual = compute(visible)
        assert known_at in actual.columns, f"output at {cutoff} is missing {known_at}"
        assert not actual[known_at].null_count(), f"output at {cutoff} has null {known_at}"
        assert actual.filter(~_known_by(actual, known_at, cutoff)).is_empty(), (
            f"output has {known_at} after {cutoff}"
        )
        expected = full.filter(_known_by(full, known_at, cutoff))
        try:
            assert_frame_equal(actual, expected, check_exact=True)
        except AssertionError as error:
            raise AssertionError(
                f"output at {cutoff} differs from the full-history prefix: {error}"
            ) from error


def example_times(data: Mapping[str, pl.DataFrame], seed: int) -> list[datetime]:
    """Bracket every input publication, because rare events leak only at a few moments."""
    assert data and all(not frame.is_empty() for frame in data.values()), (
        "look-ahead examples need non-empty input frames"
    )
    available = [frame["available_at"] for frame in data.values()]
    start = min(cast(datetime, stamps.min()) for stamps in available)
    end = max(cast(datetime, stamps.max()) for stamps in available)
    step = timedelta(microseconds=1)
    rng = Random(seed)
    times = [start + rng.randint(0, (end - start) // step) * step for _ in range(25)]

    times.append(start - step)
    for frame in data.values():
        for stamp in frame["available_at"].unique().to_list():
            times.extend((stamp - step, stamp))
    return sorted(set(times))


def assert_informative(output: pl.DataFrame, kind: str) -> None:
    """Refuse an example too short or quiet to exercise its signal or detector."""
    if kind == "turn":
        enough = output.height >= 3
    elif kind in ("event", "window"):
        enough = output["value"].to_list().count(True) >= 3
    else:
        enough = output["value"].drop_nulls().n_unique() >= 2
    assert enough, f"example gives too little {kind} output to test"
