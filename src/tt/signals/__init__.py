"""Versioned signal resolution, guarded input loading and output validation."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal, Protocol

import polars as pl

from tt.access import DataAccess
from tt.config import Config
from tt.registry.families import Family, Variant

_CLAIM_KINDS = {
    "event": "event",
    "timing_window": "window",
    "state_filter": "state",
    "strategy": "score",
}


class SignalError(ValueError):
    """A signal's registration, inputs or output violate its contract."""


@dataclass(frozen=True)
class SignalSpec:
    name: str
    version: str
    inputs: list[str]
    timeframe: str
    params: dict
    kind: Literal["score", "state", "event", "window"]
    price_link: Literal["recompute", "linked", "none"] = field(default="linked", kw_only=True)
    source_note: str


class Signal(Protocol):
    spec: SignalSpec

    def compute(self, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame: ...


type SignalFactory = Callable[[Mapping[object, object], str, str], Signal]

SIGNALS: dict[str, SignalFactory] = {}


def signal_for(family: Family, variant: Variant, config: Config) -> Signal:
    """Build the family's registered signal for one variant and check its declaration."""
    name = family.signal
    context = f"{family.id}: signal {name!r}"
    factory = SIGNALS.get(name)
    if factory is None:
        raise SignalError(f"{family.id}: unknown signal {name!r}")

    outcome = family.outcome.get("series")
    if not isinstance(outcome, str) or not outcome:
        raise SignalError(f"{context}: outcome.series must name a series")
    # A copy, so a signal that alters its params cannot change the registered family.
    signal = factory(deepcopy(variant.params), outcome, family.timeframe)
    spec = signal.spec
    if f"{spec.name}@{spec.version}" != name:
        raise SignalError(f"{context}: spec.name@spec.version must match the registration key")
    if spec.timeframe != family.timeframe:
        raise SignalError(
            f"{context}: spec.timeframe {spec.timeframe!r} must match family timeframe "
            f"{family.timeframe!r}"
        )
    expected = _CLAIM_KINDS.get(family.claim_type)
    if expected is None or spec.kind != expected:
        raise SignalError(
            f"{context}: kind {spec.kind!r} does not fit claim_type {family.claim_type!r}"
        )
    if not spec.inputs:
        raise SignalError(f"{context}: inputs are empty")
    if len(set(spec.inputs)) != len(spec.inputs):
        raise SignalError(f"{context}: inputs contain duplicate series")
    if spec.price_link not in ("recompute", "linked", "none"):
        raise SignalError(f"{context}: unknown price_link {spec.price_link!r}")
    if spec.price_link == "recompute" and spec.inputs != [outcome]:
        raise SignalError(
            f"{context}: price_link 'recompute' requires exactly outcome.series {outcome!r}"
        )
    if spec.price_link == "none":
        instrument = config.instruments.get(family.instrument)
        price_ids = set(instrument.series) if instrument is not None else set()
        price_ids.update(
            series_id
            for series_id, series in config.observations.items()
            # On-chain metrics of the same instrument can contain its price (MVRV, market cap).
            if series.instrument == family.instrument and series.type != "positioning"
        )
        if overlap := price_ids.intersection(spec.inputs):
            raise SignalError(
                f"{context}: price_link 'none' cannot use price series or on-chain data "
                f"of {family.instrument}: {', '.join(sorted(overlap))}"
            )
        if not spec.source_note.strip():
            raise SignalError(f"{context}: price_link 'none' requires a non-blank source_note")
    if dict(spec.params) != dict(variant.params):
        raise SignalError(f"{context}: spec.params must equal the variant's params")
    return signal


def load_inputs(
    access: DataAccess, config: Config, spec: SignalSpec, *, allow_empty: bool = False
) -> dict[str, pl.DataFrame]:
    """Read inputs through the guard, allowing empty frames for chart cutoffs on request."""
    price_ids = {
        series_id for instrument in config.instruments.values() for series_id in instrument.series
    }
    data: dict[str, pl.DataFrame] = {}
    for series_id in spec.inputs:
        if series_id in price_ids:
            frame = access.bars(series_id, spec.timeframe)
        elif series_id in config.observations:
            frame = access.observations(series_id)
        else:
            raise SignalError(f"{spec.name}@{spec.version}: unknown input series {series_id!r}")
        if frame.is_empty() and not allow_empty:
            raise SignalError(f"{spec.name}@{spec.version}: empty input series {series_id!r}")
        data[series_id] = frame
    return data


def compute_signal(signal: Signal, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    """Compute and validate the result, preserving emission order within a timestamp."""
    result = signal.compute(data)
    spec = signal.spec
    context = f"{spec.name}@{spec.version}"
    if not isinstance(result, pl.DataFrame):
        raise SignalError(f"{context}: compute must return a Polars DataFrame")
    schema = result.schema
    stamp = schema.get("available_at")
    if not isinstance(stamp, pl.Datetime) or stamp.time_zone != "UTC":
        raise SignalError(f"{context}: available_at must be a UTC datetime column")
    if result["available_at"].null_count():
        raise SignalError(f"{context}: available_at must be non-null")

    value = schema.get("value")
    if spec.kind == "score":
        if value is None or not value.is_float():
            raise SignalError(f"{context}: score value must be a float column")
        scores = result["value"]
        if scores.null_count():
            raise SignalError(f"{context}: score value must be non-null")
        if not scores.is_finite().all():
            raise SignalError(f"{context}: score value must be finite")
        if not scores.is_between(0, 1).all():
            raise SignalError(f"{context}: score value must be in [0, 1]")
    elif value != pl.Boolean:
        raise SignalError(f"{context}: {spec.kind} value must be a Boolean column")

    if spec.kind == "window":
        for column in ("window_from", "window_to"):
            dtype = schema.get(column)
            if dtype is None or not dtype.is_integer():
                raise SignalError(f"{context}: {column} must be an integer column")
    if spec.kind in ("state", "score") and result["available_at"].n_unique() != result.height:
        raise SignalError(f"{context}: {spec.kind} available_at must be unique")
    return result.sort("available_at", maintain_order=True)
