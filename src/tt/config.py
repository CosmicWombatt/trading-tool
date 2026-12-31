"""Load and validate project configuration and local credentials."""

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import date, datetime, time
from itertools import pairwise
from pathlib import Path
from typing import TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import ScalarNode

SERIES_TYPES = frozenset({"spot", "benchmark", "tradable", "futures", "monthly_context"})
OBSERVATION_TYPES = SERIES_TYPES | {"macro", "positioning", "onchain"}
OBSERVATION_FREQUENCIES = frozenset({"daily", "weekly", "monthly"})
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_BUSINESS_DAYS = frozenset(range(5))


class ConfigError(ValueError):
    """A configuration file could not be loaded or contains invalid values."""


@dataclass(frozen=True)
class Session:
    timezone: ZoneInfo
    open: time
    close: time | None  # None denotes 24:00, midnight at the end of the trading date.


@dataclass(frozen=True)
class BarCalendar:
    holidays: frozenset[date]
    weekdays: frozenset[int]
    first: date | None = None
    through: date | None = None

    def expects(self, day: date) -> bool:
        return day.weekday() in self.weekdays and day not in self.holidays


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
    calendar: str
    session: Session
    weekend: str


@dataclass(frozen=True)
class ObservationSeries:
    id: str
    instrument: str
    type: str
    source: str
    symbol: str
    frequency: str
    units: str
    dataset: str | None
    fields: dict[str, str]
    alfred: bool = True


@dataclass(frozen=True)
class Instrument:
    id: str
    calendar: str
    session: Session
    timeframes: tuple[str, ...]
    history_start: date | None
    series: dict[str, Series]
    cross_check: tuple[tuple[str, str], ...]
    fill_series: str


@dataclass(frozen=True)
class Override:
    first: date
    last: date
    exact: date | None
    not_before: date | None
    note: str


@dataclass(frozen=True)
class Backfill:
    positions_before: date
    not_before: date


@dataclass(frozen=True)
class CftcReleases:
    calendar: str
    time: time
    business_days_after: int
    overrides: tuple[Override, ...]
    backfills: dict[str, Backfill]
    calendar_from: date | None = None


@dataclass(frozen=True)
class WorldBankReleases:
    calendar: str
    business_days_after: int


@dataclass(frozen=True)
class Releases:
    timezone: ZoneInfo
    fred_times: dict[str, time]
    fred_early_window_days: int
    cftc: CftcReleases
    coinmetrics_delay_hours: int | None = None
    worldbank: WorldBankReleases | None = None


@dataclass(frozen=True)
class Curation:
    bar_delay_minutes: dict[str, int]
    cross_check_close_pct: float
    cross_check_min_overlap: int
    cross_check_min_share: float
    cross_check_start: date | None
    jump_pct: dict[str, float]
    releases: Releases | None = None


@dataclass(frozen=True)
class Settings:
    holdout_start: date
    holdout_end: date
    stale_after_hours: int
    seed: int
    execution_delay_minutes: int
    cost_stress: tuple[int, ...]
    costs_bps: dict[str, float]
    q_value_cap: float


@dataclass(frozen=True)
class Config:
    instruments: dict[str, Instrument]
    curation: Curation
    settings: Settings
    calendars: dict[str, frozenset[date]]
    observations: dict[str, ObservationSeries] = dataclass_field(default_factory=dict)
    calendar_through: dict[str, date | None] = dataclass_field(default_factory=dict)
    calendar_from: dict[str, date | None] = dataclass_field(default_factory=dict)
    calendar_weekdays: dict[str, frozenset[int]] = dataclass_field(default_factory=dict)

    def bar_calendar(self, name: str) -> BarCalendar:
        return BarCalendar(
            self.calendars[name],
            self.calendar_weekdays.get(name, _BUSINESS_DAYS),
            self.calendar_from.get(name),
            self.calendar_through.get(name),
        )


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
    ntfy_topic: Secret | None = None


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
        try:
            return float(value)
        except OverflowError as error:
            raise self.error(key, "number is too large") from error

    def date(self, value: object, key: str) -> date:
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return date.fromisoformat(value)
            except ValueError:
                pass
        raise self.error(key, "expected an ISO date")

    def time(self, value: object, key: str) -> time:
        if isinstance(value, str) and re.fullmatch(r"[0-9]{2}:[0-9]{2}", value):
            try:
                return time.fromisoformat(value)
            except ValueError:
                pass
        raise self.error(key, "expected a time in HH:MM format")

    def timezone(self, value: object, key: str) -> ZoneInfo:
        name = self.string(value, key)
        try:
            return ZoneInfo(name)
        except (ValueError, ZoneInfoNotFoundError) as error:
            raise self.error(key, f"unknown timezone {name!r}") from error

    def positive_int(self, value: object, key: str) -> int:
        number = self.expect(value, int, key)
        if number < 1:
            raise self.error(key, "must be at least 1")
        return number


def _load_calendars(
    directory: Path,
) -> dict[str, BarCalendar]:
    calendars: dict[str, BarCalendar] = {}
    for path in sorted(directory.glob("*.yaml")):
        file = _ConfigFile(path)
        holidays = file.expect(file.data.get("holidays"), list, "holidays")
        dates = frozenset(
            file.date(holiday, f"holidays[{index}]") for index, holiday in enumerate(holidays)
        )
        weekdays = set()
        names = file.expect(file.data.get("weekdays", list(_WEEKDAYS[:5])), list, "weekdays")
        for index, name in enumerate(names):
            if name not in _WEEKDAYS:
                raise file.error(f"weekdays[{index}]", f"unknown weekday {name!r}")
            weekdays.add(_WEEKDAYS.index(name))
        from_value = file.data.get("from")
        through_value = file.data.get("through")
        first = None if from_value is None else file.date(from_value, "from")
        last = None if through_value is None else file.date(through_value, "through")
        if first is not None and last is not None and first > last:
            raise file.error("from", "must be on or before through")
        calendars[path.stem] = BarCalendar(dates, frozenset(weekdays), first, last)
    return calendars


def _load_session(file: _ConfigFile, key: str, value: object) -> Session:
    data = file.mapping(value, key)
    zone = file.timezone(data.get("timezone"), f"{key}.timezone")
    open_time = file.time(data.get("open"), f"{key}.open")
    close = data.get("close")
    return Session(zone, open_time, None if close == "24:00" else file.time(close, f"{key}.close"))


def _load_series(
    file: _ConfigFile,
    instrument: str,
    series_id: str,
    value: object,
    calendars: dict[str, BarCalendar],
    default_calendar: str,
    default_session: Session,
) -> Series:
    data = file.mapping(value, series_id)
    series_type = file.string(data.get("type"), f"{series_id}.type")
    if series_type not in SERIES_TYPES:
        raise file.error(f"{series_id}.type", f"unknown series type {series_type!r}")
    parts = series_id.split(".")
    if len(parts) != 3 or parts[:2] != [instrument, series_type] or not parts[2].strip():
        raise file.error(
            series_id, f"expected a series id of the form {instrument}.{series_type}.<name>"
        )
    calendar = file.string(data.get("calendar", default_calendar), f"{series_id}.calendar")
    if calendar not in calendars:
        raise file.error(f"{series_id}.calendar", f"unknown calendar {calendar!r}")
    session = default_session
    if "session" in data:
        session = _load_session(file, f"{series_id}.session", data["session"])
    weekend = file.string(data.get("weekend", "keep"), f"{series_id}.weekend")
    if weekend not in ("keep", "fold"):
        raise file.error(f"{series_id}.weekend", "expected keep or fold")
    return Series(
        id=series_id,
        instrument=instrument,
        type=series_type,
        source=file.string(data.get("source"), f"{series_id}.source"),
        symbol=file.string(data.get("symbol"), f"{series_id}.symbol"),
        price=file.string(data.get("price"), f"{series_id}.price"),
        ccy=file.string(data.get("ccy"), f"{series_id}.ccy"),
        units=file.string(data.get("units"), f"{series_id}.units"),
        calendar=calendar,
        session=session,
        weekend=weekend,
    )


def _load_observation(file: _ConfigFile, series_id: str, value: object) -> ObservationSeries:
    key = f"observations.{series_id}"
    parts = series_id.split(".")
    if len(parts) != 3 or any(not part.strip() for part in parts):
        raise file.error(key, "expected a series id of the form <INSTRUMENT>.<type>.<name>")
    instrument, series_type, _ = parts
    if series_type not in OBSERVATION_TYPES:
        raise file.error(f"{key}.type", f"unknown observation type {series_type!r}")

    data = file.mapping(value, key)
    source = file.string(data.get("source"), f"{key}.source")
    frequency = file.string(data.get("frequency"), f"{key}.frequency")
    if frequency not in OBSERVATION_FREQUENCIES:
        raise file.error(f"{key}.frequency", f"unknown frequency {frequency!r}")
    if source != "fred" and "alfred" in data:
        raise file.error(f"{key}.alfred", "only allowed for FRED observations")

    dataset = None
    fields: dict[str, str] = {}
    if source == "cftc":
        dataset = file.string(data.get("dataset"), f"{key}.dataset")
    elif "dataset" in data:
        raise file.error(f"{key}.dataset", "only allowed for CFTC observations")
    if source in ("cftc", "coinmetrics"):
        columns = file.mapping(data.get("fields"), f"{key}.fields")
        if not columns:
            raise file.error(f"{key}.fields", "expected a nonempty mapping")
        for name, column in columns.items():
            field_key = f"{key}.fields.{name}"
            fields[file.string(name, field_key)] = file.string(column, field_key)
    elif "fields" in data:
        raise file.error(f"{key}.fields", "only allowed for CFTC and Coin Metrics observations")

    return ObservationSeries(
        id=series_id,
        instrument=instrument,
        type=series_type,
        source=source,
        symbol=file.string(data.get("symbol"), f"{key}.symbol"),
        frequency=frequency,
        units=file.string(data.get("units"), f"{key}.units"),
        dataset=dataset,
        fields=fields,
        alfred=file.expect(data.get("alfred", True), bool, f"{key}.alfred"),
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
    file: _ConfigFile, instrument_id: str, value: object, calendars: dict[str, BarCalendar]
) -> Instrument:
    key = f"instruments.{instrument_id}"
    data = file.mapping(value, key)
    calendar = file.string(data.get("calendar"), f"{key}.calendar")
    if calendar not in calendars:
        raise file.error(f"{key}.calendar", f"unknown calendar {calendar!r}")

    session = _load_session(file, f"{key}.session", data.get("session"))

    timeframes_key = f"{key}.timeframes"
    timeframes = file.expect(data.get("timeframes"), list, timeframes_key)
    history_start_key = f"{key}.history_start"
    history_start = data.get("history_start")
    if history_start is not None:
        history_start = file.date(history_start, history_start_key)
    series = {
        series_id: _load_series(file, instrument_id, series_id, item, calendars, calendar, session)
        for series_id, item in file.mapping(data.get("series"), f"{key}.series").items()
    }
    cross_check = _load_cross_checks(file, f"{key}.cross_check", data.get("cross_check"), series)
    fill_series = file.string(data.get("fill_series"), f"{key}.fill_series")
    if fill_series not in series:
        raise file.error(f"{key}.fill_series", f"unknown series {fill_series!r}")
    if series[fill_series].type in ("futures", "monthly_context"):
        raise file.error(f"{key}.fill_series", f"{series[fill_series].type} cannot be filled")

    return Instrument(
        id=instrument_id,
        calendar=calendar,
        session=session,
        timeframes=tuple(file.string(frame, timeframes_key) for frame in timeframes),
        history_start=history_start,
        series=series,
        cross_check=cross_check,
        fill_series=fill_series,
    )


def _load_overrides(file: _ConfigFile, value: object, key: str) -> tuple[Override, ...]:
    overrides = []
    for index, item in enumerate(file.expect(value, list, key)):
        override_key = f"{key}[{index}]"
        data = file.mapping(item, override_key)
        positions_key = f"{override_key}.positions"
        positions = file.expect(data.get("positions"), list, positions_key)
        if len(positions) != 2:
            raise file.error(positions_key, "expected two position dates")
        first = file.date(positions[0], f"{positions_key}[0]")
        last = file.date(positions[1], f"{positions_key}[1]")
        if first > last:
            raise file.error(positions_key, "first position must be on or before last position")
        if ("exact" in data) == ("not_before" in data):
            raise file.error(override_key, "expected exactly one of exact and not_before")
        exact = file.date(data["exact"], f"{override_key}.exact") if "exact" in data else None
        if exact is not None and exact <= last:
            raise file.error(f"{override_key}.exact", "must be after the last position date")
        not_before = (
            file.date(data["not_before"], f"{override_key}.not_before")
            if "not_before" in data
            else None
        )
        note = file.string(data.get("note"), f"{override_key}.note")
        overrides.append(Override(first, last, exact, not_before, note))

    for previous, current in pairwise(sorted(overrides, key=lambda override: override.first)):
        if current.first <= previous.last:
            raise file.error(key, f"overlapping position ranges at {current.first}")
    return tuple(overrides)


def _load_cftc_releases(file: _ConfigFile, value: object) -> CftcReleases:
    key = "releases.cftc"
    data = file.mapping(value, key)
    backfills_key = f"{key}.backfills"
    backfills = {}
    for dataset, item in file.mapping(data.get("backfills"), backfills_key).items():
        dataset_key = f"{backfills_key}.{dataset}"
        backfill = file.mapping(item, dataset_key)
        backfills[dataset] = Backfill(
            positions_before=file.date(
                backfill.get("positions_before"), f"{dataset_key}.positions_before"
            ),
            not_before=file.date(backfill.get("not_before"), f"{dataset_key}.not_before"),
        )
    return CftcReleases(
        calendar=file.string(data.get("calendar"), f"{key}.calendar"),
        time=file.time(data.get("time"), f"{key}.time"),
        business_days_after=file.positive_int(
            data.get("business_days_after"), f"{key}.business_days_after"
        ),
        overrides=_load_overrides(file, data.get("overrides"), f"{key}.overrides"),
        backfills=backfills,
        calendar_from=(
            file.date(data["calendar_from"], f"{key}.calendar_from")
            if "calendar_from" in data
            else None
        ),
    )


def _load_releases(file: _ConfigFile) -> Releases:
    data = file.mapping(file.data["releases"], "releases")
    zone = file.timezone(data.get("timezone"), "releases.timezone")
    fred = file.mapping(data.get("fred"), "releases.fred")
    times = file.mapping(fred.get("times"), "releases.fred.times")
    coinmetrics_delay = None
    if "coinmetrics" in data:
        coinmetrics = file.mapping(data["coinmetrics"], "releases.coinmetrics")
        key = "releases.coinmetrics.delay_hours"
        coinmetrics_delay = file.expect(coinmetrics.get("delay_hours"), int, key)
        if coinmetrics_delay < 0:
            raise file.error(key, "must be non-negative")
    worldbank = None
    if "worldbank" in data:
        key = "releases.worldbank"
        rule = file.mapping(data["worldbank"], key)
        worldbank = WorldBankReleases(
            calendar=file.string(rule.get("calendar"), f"{key}.calendar"),
            business_days_after=file.positive_int(
                rule.get("business_days_after"), f"{key}.business_days_after"
            ),
        )
    return Releases(
        timezone=zone,
        fred_times={
            series_id: file.time(value, f"releases.fred.times.{series_id}")
            for series_id, value in times.items()
        },
        fred_early_window_days=file.positive_int(
            fred.get("early_window_days"), "releases.fred.early_window_days"
        ),
        cftc=_load_cftc_releases(file, data.get("cftc")),
        coinmetrics_delay_hours=coinmetrics_delay,
        worldbank=worldbank,
    )


def _load_curation(file: _ConfigFile) -> Curation:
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
        releases=_load_releases(file) if "releases" in file.data else None,
    )


def _load_settings(file: _ConfigFile) -> Settings:
    holdout = file.mapping(file.data.get("holdout"), "holdout")
    start = file.date(holdout.get("start"), "holdout.start")
    end = file.date(holdout.get("end"), "holdout.end")
    if start > end:
        raise file.error("holdout.start", "must be on or before holdout.end")
    stale_after_hours = file.expect(file.data.get("stale_after_hours"), int, "stale_after_hours")
    seed = file.expect(file.data.get("seed"), int, "seed")
    delay = file.expect(file.data.get("execution_delay_minutes"), int, "execution_delay_minutes")
    if delay < 0:
        raise file.error("execution_delay_minutes", "must be at least 0")

    stress_values = file.expect(file.data.get("cost_stress"), list, "cost_stress")
    cost_stress = tuple(
        file.positive_int(value, f"cost_stress[{index}]")
        for index, value in enumerate(stress_values)
    )
    if not cost_stress or cost_stress[0] != 1:
        raise file.error("cost_stress", "must start with 1")
    if any(first >= second for first, second in pairwise(cost_stress)):
        raise file.error("cost_stress", "must be strictly increasing")

    cost_limit = 10000 / cost_stress[-1]
    costs_bps = {}
    for series_id, value in file.mapping(file.data.get("costs_bps"), "costs_bps").items():
        key = f"costs_bps.{series_id}"
        cost = file.number(value, key)
        # Zero remains valid even if the cost limit underflows for a very large multiple.
        if cost != 0 and not 0 < cost < cost_limit:
            raise file.error(key, "must be finite, nonnegative and below 10000 / max(cost_stress)")
        costs_bps[series_id] = cost
    verdicts = file.mapping(file.data.get("verdicts"), "verdicts")
    q_value_cap = file.number(verdicts.get("q_value_max"), "verdicts.q_value_max")
    if not 0 < q_value_cap <= 0.10:
        raise file.error(
            "verdicts.q_value_max", "must be positive and at most the PRD limit of 0.10"
        )
    return Settings(start, end, stale_after_hours, seed, delay, cost_stress, costs_bps, q_value_cap)


def load_settings(root: Path) -> Settings:
    """Load settings under the given repository root."""
    return _load_settings(_ConfigFile(root / "config/settings.yaml"))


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
    bar_ids = {series_id for instrument in instruments.values() for series_id in instrument.series}
    observations = {}
    for series_id, value in file.mapping(file.data.get("observations", {}), "observations").items():
        if series_id in bar_ids:
            raise file.error(f"observations.{series_id}", "id also used by a bar series")
        observations[series_id] = _load_observation(file, series_id, value)

    curation_file = _ConfigFile(directory / "curation.yaml")
    curation = _load_curation(curation_file)
    releases = curation.releases
    if releases is None:
        if observations:
            raise curation_file.error("releases", "required when observations are configured")
    else:
        if releases.coinmetrics_delay_hours is None and any(
            observation.source == "coinmetrics" for observation in observations.values()
        ):
            raise curation_file.error(
                "releases.coinmetrics", "required when Coin Metrics observations are configured"
            )
        for series_id in releases.fred_times:
            observation = observations.get(series_id)
            if observation is None or observation.source != "fred":
                raise curation_file.error(
                    f"releases.fred.times.{series_id}", "expected a configured FRED observation id"
                )
        calendar = releases.cftc.calendar
        if calendar not in calendars:
            raise curation_file.error("releases.cftc.calendar", f"unknown calendar {calendar!r}")
        if calendars[calendar].first is None or calendars[calendar].through is None:
            raise curation_file.error(
                "releases.cftc.calendar", f"calendar {calendar!r} requires both from and through"
            )
        if releases.worldbank is not None:
            calendar = releases.worldbank.calendar
            if calendar not in calendars:
                raise curation_file.error(
                    "releases.worldbank.calendar", f"unknown calendar {calendar!r}"
                )
            if calendars[calendar].first is None or calendars[calendar].through is None:
                raise curation_file.error(
                    "releases.worldbank.calendar",
                    f"calendar {calendar!r} requires both from and through",
                )
        elif any(series.source == "worldbank" for series in observations.values()):
            raise curation_file.error(
                "releases.worldbank", "required when World Bank observations are configured"
            )
        cftc_datasets = {item.dataset for item in observations.values() if item.source == "cftc"}
        for dataset in releases.cftc.backfills:
            if dataset not in cftc_datasets:
                raise curation_file.error(
                    f"releases.cftc.backfills.{dataset}", "expected a configured CFTC dataset"
                )

    settings_file = _ConfigFile(directory / "settings.yaml")
    settings = _load_settings(settings_file)
    for series_id in settings.costs_bps:
        if series_id not in bar_ids:
            raise settings_file.error(f"costs_bps.{series_id}", "expected a configured bar series")
    for instrument in instruments.values():
        for series in instrument.series.values():
            if series.id not in settings.costs_bps and (
                series.id == instrument.fill_series or series.type == "tradable"
            ):
                raise settings_file.error(
                    f"costs_bps.{series.id}", "required for fill and tradable series"
                )

    return Config(
        instruments=instruments,
        curation=curation,
        settings=settings,
        calendars={name: calendar.holidays for name, calendar in calendars.items()},
        observations=observations,
        calendar_from={name: calendar.first for name, calendar in calendars.items()},
        calendar_through={name: calendar.through for name, calendar in calendars.items()},
        calendar_weekdays={name: calendar.weekdays for name, calendar in calendars.items()},
    )


def _dotenv_value(path: Path, key: str) -> str | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as error:
        # Only the error type: the message could quote bytes of the file. A missing key
        # then fails just the FRED series, so BTC still updates.
        logging.getLogger(__name__).warning("could not read .env (%s)", type(error).__name__)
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

    def credential(key: str) -> Secret | None:
        value = os.environ.get(key)
        if value is None:
            value = _dotenv_value(root / ".env", key)
        return Secret(value) if value else None

    return Secrets(fred_api_key=credential("FRED_API_KEY"), ntfy_topic=credential("NTFY_TOPIC"))
