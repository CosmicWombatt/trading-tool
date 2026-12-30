"""Build chart overlay data from registered signals and the visible registry record."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

from tt.access import DataAccess
from tt.calendar import nth_bar_after
from tt.config import Config
from tt.detect.cycle import CONFIRMATION_BARS, cycle_low_15d
from tt.playbooks.check import realised_price_by_bar
from tt.registry.families import Family, Variant, load_family, trial_sha256
from tt.registry.reads import RegistryReader
from tt.signals import SIGNALS, SignalError, compute_signal, load_inputs

_RANGE_RECLAIM = "donalt.range_reclaim@1"
_CYCLE_WINDOW = "camel.cycle_low_window@1"
_REALISED_PRICE = "check.realised_price_filter@1"
_OVERLAY_SIGNALS = {_RANGE_RECLAIM, _CYCLE_WINDOW, _REALISED_PRICE}
_BAR_COLUMNS = ("bar_start", "bar_end", "label_date")


@dataclass(frozen=True)
class OverlayChoice:
    family_id: str
    variant_id: str
    signal: str
    params: dict[object, object]
    series_id: str
    timeframe: str
    horizon_bars: int | None
    confirm_bars: int | None


@dataclass(frozen=True)
class SignalPoint:
    signal_at: datetime
    bar_start: datetime
    bar_end: datetime
    value: bool
    levels: tuple[tuple[str, float], ...]
    window: tuple[datetime, datetime] | None
    expiry: datetime


@dataclass(frozen=True)
class CycleLow:
    bar_start: datetime
    bar_end: datetime
    price: float
    confirmed_at: datetime
    confirming_bar_start: datetime


@dataclass(frozen=True)
class Overlay:
    choice: OverlayChoice
    signals: tuple[SignalPoint, ...]
    lows: tuple[CycleLow, ...]


def overlay_choices(repo_root: Path, series_id: str, timeframe: str) -> list[OverlayChoice]:
    """List matching family variants in file and variant order."""
    choices = []
    for path in sorted((repo_root / "config/families").glob("*.yaml")):
        if not path.is_file():
            continue
        family = load_family(path)
        if (
            family.signal not in _OVERLAY_SIGNALS
            or family.timeframe != timeframe
            or family.outcome["series"] != series_id
        ):
            continue
        horizon = family.outcome.get("max_bars")
        confirmation = family.outcome.get("confirm_within_bars")
        choices.extend(
            OverlayChoice(
                family.id,
                variant.id,
                family.signal,
                variant.params,
                series_id,
                timeframe,
                horizon if isinstance(horizon, int) else None,
                confirmation if isinstance(confirmation, int) else None,
            )
            for variant in family.variants
        )
    return choices


def _visible(access: DataAccess, choice: OverlayChoice, items: pl.DataFrame) -> pl.DataFrame:
    return access.hide_holdout(
        items,
        signal=choice.signal,
        params=choice.params,
        series_id=choice.series_id,
        timeframe=choice.timeframe,
    )


def _cycle_items(
    access: DataAccess, choice: OverlayChoice, bars: pl.DataFrame, output: pl.DataFrame
) -> tuple[pl.DataFrame, tuple[CycleLow, ...]]:
    locations = bars.sort("bar_end").select(
        "bar_start",
        "bar_end",
        "low",
        *(pl.col(name).shift(-CONFIRMATION_BARS).alias(f"issue_{name}") for name in _BAR_COLUMNS),
    )
    confirmed = cycle_low_15d(bars, "low").join(locations, on="bar_end", maintain_order="left")
    visible = _visible(access, choice, confirmed.rename({"confirmed_at": "available_at"}))
    lows = tuple(
        CycleLow(start, end, price, confirmed_at, confirming_bar_start)
        for start, end, price, confirmed_at, confirming_bar_start in visible.select(
            "bar_start", "bar_end", "low", "available_at", "issue_bar_start"
        ).iter_rows()
    )
    # The window signal emits from a suffix of the confirmed turns once it has
    # enough cycle lengths. Attaching those turns by position handles tied releases.
    issues = (
        confirmed.tail(output.height)
        .sort("confirmed_at", maintain_order=True)
        .select(
            pl.col("bar_end").alias("low_end"),
            *(pl.col(f"issue_{name}").alias(name) for name in _BAR_COLUMNS),
        )
    )
    return output.with_columns(issues).filter(pl.col("value")), lows


def build_overlay(
    access: DataAccess, config: Config, choice: OverlayChoice, cutoff: datetime
) -> Overlay:
    """Compute the selected overlay at the cutoff on the caller's pinned snapshot."""
    factory = SIGNALS.get(choice.signal)
    if factory is None:
        raise SignalError(f"{choice.family_id}: unknown signal {choice.signal!r}")
    if choice.signal not in _OVERLAY_SIGNALS:
        raise SignalError(f"{choice.family_id}: no overlay for signal {choice.signal!r}")
    signal = factory(deepcopy(choice.params), choice.series_id, choice.timeframe)

    if access.mode == "live":
        access = DataAccess(
            "live", access.data_root, access.snapshot_id, family_id=choice.family_id
        )
    data = {
        series: frame.filter(pl.col("available_at") <= cutoff)
        for series, frame in load_inputs(access, config, signal.spec, allow_empty=True).items()
    }
    if choice.signal == _REALISED_PRICE:
        # Each state depends on its own bar and the observations. Hide excluded
        # bars before validation so they cannot affect the states or their errors.
        data[choice.series_id] = _visible(access, choice, data[choice.series_id])
    if any(frame.is_empty() for frame in data.values()):
        return Overlay(choice, (), ())

    output = compute_signal(signal, data)
    bars = data[choice.series_id]
    lows: tuple[CycleLow, ...] = ()
    if choice.signal == _CYCLE_WINDOW:
        items, lows = _cycle_items(access, choice, bars, output)
    else:
        # These signals emit one row per input bar. Reclaim events preserve bar-end
        # order at tied publication times, so attaching the bars by position keeps that pairing.
        ordered = bars.sort("bar_end").sort("available_at", maintain_order=True)
        items = output.with_columns(ordered.select(*_BAR_COLUMNS))
        if choice.signal == _RANGE_RECLAIM:
            items = items.filter(pl.col("value"))
        else:
            items = items.filter(pl.col("value").is_not_null())

    if choice.signal != _REALISED_PRICE:
        items = _visible(access, choice, items)
    if items.is_empty():
        return Overlay(choice, (), lows)

    if choice.signal == _REALISED_PRICE:
        _, observation_series = signal.spec.inputs
        matches = realised_price_by_bar(bars, data[observation_series])
        items = items.join(
            matches.select("available_at", "realised_price"),
            on="available_at",
            maintain_order="left",
        )

    series = config.instruments[choice.series_id.partition(".")[0]].series[choice.series_id]
    calendar = config.bar_calendar(series.calendar)
    low_prices = {low.bar_end: low.price for low in lows}
    points: list[SignalPoint] = []
    for row in items.iter_rows(named=True):
        label = row["label_date"]
        signal_at = row["available_at"]
        window = None
        if choice.signal == _CYCLE_WINDOW:
            if choice.confirm_bars is None:
                raise SignalError(f"{choice.family_id}: missing confirmation horizon")
            first, last = row["window_from"], row["window_to"]
            window = (
                nth_bar_after(label, first, choice.timeframe, series.session, calendar)[0],
                nth_bar_after(label, last, choice.timeframe, series.session, calendar)[1],
            )
            horizon = last + choice.confirm_bars
            low = low_prices.get(row["low_end"])
            levels = (("cycle_low", low),) if low is not None else ()
        else:
            if choice.horizon_bars is None:
                raise SignalError(f"{choice.family_id}: missing outcome horizon")
            horizon = choice.horizon_bars
            names = (
                ("range_high", "reclaim_bar_low")
                if choice.signal == _RANGE_RECLAIM
                else ("realised_price",)
            )
            levels = tuple((name, row[name]) for name in names)
        _, expiry = nth_bar_after(label, horizon, choice.timeframe, series.session, calendar)
        points.append(
            SignalPoint(
                signal_at, row["bar_start"], row["bar_end"], row["value"], levels, window, expiry
            )
        )
    return Overlay(choice, tuple(points), lows)


def overlay_label(reader: RegistryReader, family: Family, variant: Variant) -> str:
    """Label the latest verdict of the highest visible stage for this trial."""
    attempts = reader.runs(family.id).filter(
        (pl.col("variant_id") == variant.id)
        & (pl.col("trial_sha256") == trial_sha256(family, variant))
    )
    verdicts = (
        reader.verdicts(family.id)
        .filter(pl.col("variant_id") == variant.id)
        .join(attempts.select("attempt_id"), on="attempt_id", how="semi")
        .with_columns(
            priority=pl.col("stage").replace_strict({"dev": 0, "confirm": 1, "forward": 2})
        )
        .sort("priority", "decided_at", "attempt_id")
    )
    if verdicts.is_empty():
        return "unvalidated"
    stage, verdict = verdicts.select("stage", "verdict").row(-1)
    if verdict == "supported":
        return f"supported ({stage})"
    return f"unvalidated ({stage}: {verdict.replace('_', ' ')})"
