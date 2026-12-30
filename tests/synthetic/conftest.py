"""Opt-in experiments, sharing one spawn pool and a failure-safe terminal summary."""

import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pytest
from _pytest.terminal import TerminalReporter

from .suite import FIXED_SEED, SEED, Case, Prepare, Rate, RunSuite, limit_worker_threads, simulate

REPORT = pytest.StashKey[list[tuple[str, float, list[Rate]]]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--synthetic-simulations",
        type=int,
        choices=(100, 1000),
        default=1000,
        help="Use 100 for the synthetic suite smoke pass (default: 1,000).",
    )


@pytest.fixture(scope="session")
def synthetic_suite(
    pytestconfig: pytest.Config, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[RunSuite]:
    count = pytestconfig.getoption("--synthetic-simulations")
    assert isinstance(count, int)
    workers = max(1, min(12, (os.cpu_count() or 1) - 4))
    reports = pytestconfig.stash[REPORT] = []
    with (
        TemporaryDirectory(dir=tmp_path_factory.getbasetemp(), prefix="synthetic-") as scratch,
        ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"), initializer=limit_worker_threads
        ) as pool,
    ):

        def run(cases: Sequence[Case], prepare: Prepare) -> None:
            started = perf_counter()
            runs = list(
                pool.map(
                    partial(simulate, prepare, cases, Path(scratch)), range(count), chunksize=4
                )
            )
            rates = [
                Rate.from_results(case, results)
                for case, results in zip(cases, zip(*runs, strict=True), strict=True)
            ]
            reports.append(
                (
                    f"{prepare.__module__.rsplit('.', 1)[-1]}.py",
                    perf_counter() - started,
                    rates,
                )
            )
            failures = [
                f"{rate.case.name}: {failure}"
                for rate in rates
                if (failure := rate.failure()) is not None
            ]
            if failures:
                pytest.fail("\n".join(failures), pytrace=False)

        yield run


@pytest.fixture
def causal_market(tmp_path: Path):
    from .market import garch, market_snapshot

    with TemporaryDirectory(dir=tmp_path) as scratch:
        yield market_snapshot(Path(scratch), "causal", garch(0, 0, 420), 0, 0, "1w")


def pytest_terminal_summary(terminalreporter: TerminalReporter, config: pytest.Config) -> None:
    reports = config.stash.get(REPORT, [])
    if not reports:
        return
    terminalreporter.section("Simulated-market rates")
    note = "" if SEED == FIXED_SEED else f" (not the fixed seed {FIXED_SEED}: for information only)"
    terminalreporter.write_line(f"Seed {SEED}{note}")
    heading = (
        "Claim type",
        "Case",
        "Null or planted",
        "Scored/attempted",
        "p <= 0.05",
        "p <= 0.10",
        "Supported",
        "Mean effect",
        "Median n_independent",
        "Result",
    )
    rows = [heading, *[rate.cells() for _, _, rates in reports for rate in rates]]
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for i, row in enumerate(rows):
        terminalreporter.write_line(
            " | ".join(f"{value:<{width}}" for value, width in zip(row, widths, strict=True))
        )
        if i == 0:
            terminalreporter.write_line("-+-".join("-" * width for width in widths))
    for filename, seconds, rates in reports:
        terminalreporter.write_line(f"{filename}  {seconds:.1f}s")
        for rate in rates:
            for line in rate.error_lines():
                terminalreporter.write_line(line)
