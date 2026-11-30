"""Load and validate project configuration and local credentials."""

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TypeVar

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import ScalarNode

SERIES_TYPES = frozenset({"spot", "benchmark", "tradable", "futures", "monthly_context"})


class ConfigError(ValueError):
    """A configuration file could not be loaded or contains invalid values."""


@dataclass(frozen=True)
class NativeBars:
    timezone: str
    day_start: str
    week_start: str


@dataclass(frozen=True)
class Series:
    id: str
    instrument: str
    type: str
    source: str
    symbol: str
    price: str
    ccy: str
    units: str


@dataclass(frozen=True)
class Instrument:
    id: str
    calendar: str
    native_bars: NativeBars
    timeframes: tuple[str, ...]
    history_start: date | None
    series: dict[str, Series]
    cross_check: tuple[tuple[str, str], ...]
    fill_series: str


@dataclass(frozen=True)
class Curation:
    bar_delay_minutes: dict[str, int]
    cross_check_close_pct: float
    cross_check_min_overlap: int
    cross_check_min_share: float
    cross_check_start: date | None
    jump_pct: dict[str, float]


@dataclass(frozen=True)
class Settings:
    holdout_start: date
    holdout_end: date
    stale_after_hours: int


@dataclass(frozen=True)
class Config:
    instruments: dict[str, Instrument]
    curation: Curation
    settings: Settings
    calendars: dict[str, frozenset[date]]


@dataclass(frozen=True, repr=False)
class Secret:
    _value: str

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret('***')"

    __str__ = __repr__


@dataclass(frozen=True)
class Secrets:
    fred_api_key: Secret | None


class _ConfigLoader(yaml.SafeLoader):
    """Use PyYAML's safe types and keep the location of invalid timestamps."""


def _construct_timestamp(loader: yaml.SafeLoader, node: ScalarNode) -> date:
    try:
        return loader.construct_yaml_timestamp(node)
    except ValueError as error:
        raise ConstructorError(problem=str(error), problem_mark=node.start_mark) from error


_ConfigLoader.add_constructor("tag:yaml.org,2002:timestamp", _construct_timestamp)


def _load_yaml(path: Path) -> object:
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ConfigError(f"{path}: {error}") from error


def _iso_date(value: object) -> str:
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Cannot encode {type(value).__name__} as canonical JSON")


def content_hash(path: Path) -> str:
    """Hash the parsed YAML without depending on formatting or key order."""
    content = _load_yaml(path)
    try:
        canonical = json.dumps(
            content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_iso_date
        )
    except (TypeError, ValueError) as error:
        raise ConfigError(f"{path}: {error}") from error
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_T = TypeVar("_T")


class _ConfigFile:
    """Keep file and key context in validation errors."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = self.mapping(_load_yaml(path), "root")

    def error(self, key: str, reason: str) -> ConfigError:
        return ConfigError(f"{self.path}: {key}: {reason}")

    def expect(self, value: object, expected: type[_T], key: str) -> _T:
        if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
            raise self.error(key, f"expected {expected.__name__}")
        return value

    def mapping(self, value: object, key: str) -> dict[str, object]:
        mapping = self.expect(value, dict, key)
        return {self.expect(name, str, key): item for name, item in mapping.items()}

    def string(self, value: object, key: str) -> str:
        text = self.expect(value, str, key)
        if not text.strip():
            raise self.error(key, "expected nonempty text")
        return text

    def number(self, value: object, key: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self.error(key, "expected a number")
        return float(value)

    def date(self, value: object, key: str) -> date:
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return date.fromisoformat(value)
            except ValueError:
                pass
        raise self.error(key, "expected an ISO date")


def _load_calendars(directory: Path) -> dict[str, frozenset[date]]:
    calendars: dict[str, frozenset[date]] = {}
    for path in sorted(directory.glob("*.yaml")):
        file = _ConfigFile(path)
        holidays = file.expect(file.data.get("holidays"), list, "holidays")
        calendars[path.stem] = frozenset(
            file.date(holiday, f"holidays[{index}]") for index, holiday in enumerate(holidays)
        )
    return calendars


def _load_series(file: _ConfigFile, instrument: str, series_id: str, value: object) -> Series:
    data = file.mapping(value, series_id)
    series_type = file.string(data.get("type"), f"{series_id}.type")
    if series_type not in SERIES_TYPES:
        raise file.error(f"{series_id}.type", f"unknown series type {series_type!r}")
    parts = series_id.split(".")
    if len(parts) != 3 or parts[:2] != [instrument, series_type] or not parts[2].strip():
        raise file.error(
            series_id, f"expected a series id of the form {instrument}.{series_type}.<name>"
        )
    return Series(
        id=series_id,
        instrument=instrument,
        type=series_type,
        source=file.string(data.get("source"), f"{series_id}.source"),
        symbol=file.string(data.get("symbol"), f"{series_id}.symbol"),
        price=file.string(data.get("price"), f"{series_id}.price"),
        ccy=file.string(data.get("ccy"), f"{series_id}.ccy"),
        units=file.string(data.get("units"), f"{series_id}.units"),
    )


def _load_cross_checks(
    file: _ConfigFile, key: str, value: object, series: dict[str, Series]
) -> tuple[tuple[str, str], ...]:
    pairs = []
    for index, item in enumerate(file.expect(value, list, key)):
        pair_key = f"{key}[{index}]"
        pair = file.expect(item, list, pair_key)
        if len(pair) != 2:
            raise file.error(pair_key, "expected two series ids")
        left_id, right_id = (file.string(series_id, pair_key) for series_id in pair)
        for series_id in (left_id, right_id):
            if series_id not in series:
                raise file.error(pair_key, f"unknown series {series_id!r}")
        left, right = series[left_id], series[right_id]
        for field in ("type", "ccy", "units", "price"):
            if getattr(left, field) != getattr(right, field):
                raise file.error(pair_key, f"{left_id} and {right_id} differ in {field}")
        pairs.append((left_id, right_id))
    return tuple(pairs)


def _load_instrument(
    file: _ConfigFile, instrument_id: str, value: object, calendars: dict[str, frozenset[date]]
) -> Instrument:
    key = f"instruments.{instrument_id}"
    data = file.mapping(value, key)
    calendar = file.string(data.get("calendar"), f"{key}.calendar")
    if calendar not in calendars:
        raise file.error(f"{key}.calendar", f"unknown calendar {calendar!r}")

    bars_key = f"{key}.native_bars"
    bars = file.mapping(data.get("native_bars"), bars_key)
    native_bars = NativeBars(
        timezone=file.string(bars.get("timezone"), f"{bars_key}.timezone"),
        day_start=file.string(bars.get("day_start"), f"{bars_key}.day_start"),
        week_start=file.string(bars.get("week_start"), f"{bars_key}.week_start"),
    )

    timeframes_key = f"{key}.timeframes"
    timeframes = file.expect(data.get("timeframes"), list, timeframes_key)
    history_start_key = f"{key}.history_start"
    history_start = data.get("history_start")
    if history_start is not None:
        history_start = file.date(history_start, history_start_key)
    series = {
        series_id: _load_series(file, instrument_id, series_id, item)
        for series_id, item in file.mapping(data.get("series"), f"{key}.series").items()
    }
    cross_check = _load_cross_checks(file, f"{key}.cross_check", data.get("cross_check"), series)
    fill_series = file.string(data.get("fill_series"), f"{key}.fill_series")
    if fill_series not in series:
        raise file.error(f"{key}.fill_series", f"unknown series {fill_series!r}")

    return Instrument(
        id=instrument_id,
        calendar=calendar,
        native_bars=native_bars,
        timeframes=tuple(file.string(frame, timeframes_key) for frame in timeframes),
        history_start=history_start,
        series=series,
        cross_check=cross_check,
        fill_series=fill_series,
    )


def _load_curation(path: Path) -> Curation:
    file = _ConfigFile(path)
    delays = file.mapping(file.data.get("bar_delay_minutes"), "bar_delay_minutes")
    cross_check = file.mapping(file.data.get("cross_check"), "cross_check")
    quality = file.mapping(file.data.get("quality"), "quality")
    jumps = file.mapping(quality.get("jump_pct"), "quality.jump_pct")
    return Curation(
        bar_delay_minutes={
            source: file.expect(delay, int, f"bar_delay_minutes.{source}")
            for source, delay in delays.items()
        },
        cross_check_close_pct=file.number(cross_check.get("close_pct"), "cross_check.close_pct"),
        cross_check_min_overlap=file.expect(
            cross_check.get("min_overlap"), int, "cross_check.min_overlap"
        ),
        cross_check_min_share=file.number(cross_check.get("min_share"), "cross_check.min_share"),
        cross_check_start=(
            None
            if cross_check.get("start") is None
            else file.date(cross_check.get("start"), "cross_check.start")
        ),
        jump_pct={
            instrument: file.number(jump, f"quality.jump_pct.{instrument}")
            for instrument, jump in jumps.items()
        },
    )


def _load_settings(path: Path) -> Settings:
    file = _ConfigFile(path)
    holdout = file.mapping(file.data.get("holdout"), "holdout")
    start = file.date(holdout.get("start"), "holdout.start")
    end = file.date(holdout.get("end"), "holdout.end")
    if start > end:
        raise file.error("holdout.start", "must be on or before holdout.end")
    stale_after_hours = file.expect(file.data.get("stale_after_hours"), int, "stale_after_hours")
    return Settings(start, end, stale_after_hours)


def load_config(root: Path) -> Config:
    """Load the configuration under the given repository root."""
    directory = root / "config"
    calendars = _load_calendars(directory / "calendars")
    file = _ConfigFile(directory / "instruments.yaml")
    instruments_by_id = file.mapping(file.data.get("instruments"), "instruments")
    instruments = {
        instrument_id: _load_instrument(file, instrument_id, value, calendars)
        for instrument_id, value in instruments_by_id.items()
    }
    return Config(
        instruments=instruments,
        curation=_load_curation(directory / "curation.yaml"),
        settings=_load_settings(directory / "settings.yaml"),
        calendars=calendars,
    )


def _dotenv_value(path: Path, key: str) -> str | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None

    value = None
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, raw_value = line.partition("=")
        if not separator or name.strip() != key:
            continue
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
    return value


def load_secrets(root: Path) -> Secrets:
    """Read credentials with process environment taking precedence."""
    key = "FRED_API_KEY"
    value = os.environ.get(key)
    if value is None:
        value = _dotenv_value(root / ".env", key)
    return Secrets(fred_api_key=Secret(value) if value else None)
