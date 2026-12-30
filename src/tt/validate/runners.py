"""Connect guarded inputs and registered signals to the claim comparators."""

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta

import polars as pl

import tt.playbooks  # noqa: F401
from tt.access import DataAccess
from tt.config import Config
from tt.detect import detector_for
from tt.registry.families import Family, Variant
from tt.signals import SignalSpec, compute_signal, load_inputs, signal_for
from tt.validate.event import compare_event
from tt.validate.result import RunOutput
from tt.validate.state import compare_states
from tt.validate.strategy import compare_strategy
from tt.validate.timing import compare_windows

type Runner = Callable[[DataAccess, Family, Variant, Config, date, date, int], RunOutput]


def check_registrations(family: Family, config: Config) -> list[SignalSpec]:
    """Resolve the whole family before any of its variants runs."""
    specs = [signal_for(family, variant, config).spec for variant in family.variants]
    if family.claim_type == "timing_window":
        detector_for(family)
    return specs


def run_comparison(
    access: DataAccess,
    family: Family,
    variant: Variant,
    config: Config,
    start: date,
    end: date,
    seed: int,
) -> RunOutput:
    first = datetime.combine(start, time.min, tzinfo=UTC)
    until = datetime.combine(end + timedelta(days=1), time.min, tzinfo=UTC)
    series = str(family.outcome["series"])
    signal = signal_for(family, variant, config)
    inputs = load_inputs(access, config, signal.spec)

    recompute: Callable[[pl.DataFrame], pl.DataFrame] | None = None
    if family.claim_type == "state_filter" and signal.spec.price_link == "recompute":
        # Match the resampler's last bar and keep the full history before the start.
        inputs[series] = inputs[series].filter(pl.col("bar_end") <= until)

        def recompute_on_bars(bars: pl.DataFrame) -> pl.DataFrame:
            return compute_signal(signal, {**inputs, series: bars})

        recompute = recompute_on_bars

    decisions = compute_signal(signal, inputs)
    trades = ()
    match family.claim_type:
        case "event":
            result = compare_event(access, config, family, decisions, first, until, seed)
        case "timing_window":
            detector = detector_for(family)
            bars = access.bars(series, family.timeframe).filter(pl.col("available_at") < until)
            turns = detector(bars.sort("bar_end"), str(family.outcome["direction"]))
            result = compare_windows(access, config, family, decisions, turns, first, until, seed)
        case "state_filter":
            result = compare_states(
                access,
                config,
                family,
                decisions,
                first,
                until,
                seed,
                price_link=signal.spec.price_link,
                recompute=recompute,
            )
        case "strategy":
            result, trades = compare_strategy(access, config, family, decisions, first, until, seed)
        case _:
            raise ValueError(f"Unsupported comparison for {family.claim_type!r}")
    return RunOutput(result.metrics(series), trades)
