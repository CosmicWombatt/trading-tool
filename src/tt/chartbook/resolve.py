"""Resolve saved scenario branches against published bars in a live snapshot."""

from bisect import bisect_right
from collections.abc import Callable, Iterator
from datetime import date, datetime, timedelta
from functools import cache, lru_cache

import polars as pl

from tt.access import DataAccess, HoldoutError
from tt.calendar import check_coverage, session_bounds
from tt.chartbook.replay import is_practice, latest_available_at
from tt.chartbook.scenarios import Branch, Outcome, Resolution, Scenario, ScenarioStore
from tt.config import Config, Series
from tt.validate.scenario import DailyPath, ScenarioBars, scenario_levels, scenario_touch

type ReadBars = Callable[[str, str, datetime, datetime], pl.DataFrame]


def _missing_sessions(
    config: Config,
    series: Series,
    daily: pl.DataFrame,
    after: datetime,
    until: datetime,
) -> str | None:
    session = series.session
    calendar = config.bar_calendar(series.calendar)
    present = set(daily["label_date"])
    first, last = (stamp.astimezone(session.timezone).date() for stamp in (after, until))
    missing = []
    for offset in range((last - first).days + 1):
        label = first + timedelta(days=offset)
        _, end = session_bounds(label, session)
        if after < end <= until:
            check_coverage(label, calendar.first, calendar.through)
            if calendar.expects(label) and label not in present:
                missing.append(label.isoformat())
    return "missing sessions " + ", ".join(missing) if missing else None


def _missing_periods(
    config: Config,
    series: Series,
    timeframe: str,
    bars: pl.DataFrame,
    after: datetime,
    until: datetime,
) -> str | None:
    """Name weekly or monthly bars that should have ended by now but are absent."""
    session = series.session
    calendar = config.bar_calendar(series.calendar)
    present = set(bars["label_date"])
    first, last = (stamp.astimezone(session.timezone).date() for stamp in (after, until))
    period = first.replace(day=1) if timeframe == "1M" else first - timedelta(first.weekday())
    missing = []
    while period <= last:
        following = period + timedelta(days=7)
        if timeframe == "1M":
            following = (period + timedelta(days=31)).replace(day=1)
        days = (period + timedelta(offset) for offset in range((following - period).days))
        expected = [day for day in days if calendar.expects(day)]
        if expected:
            _, end = session_bounds(expected[-1], session)
            if after < end <= until and period not in present:
                missing.append(period.isoformat())
        period = following
    return f"missing {timeframe} bars " + ", ".join(missing) if missing else None


def _evaluate_branch(
    scenario: Scenario,
    branch: Branch,
    series: Series,
    config: Config,
    read: ReadBars,
    snapshot_id: str,
    now: datetime,
) -> tuple[Resolution, date] | str | None:
    levels = scenario_levels(scenario, branch)
    if levels == "unsupported":
        return "trendline or window levels are unsupported"
    target, stop = levels.nearest_target, levels.stop_price
    if not (stop < target if levels.up else target < stop):
        return "target is on the wrong side of the invalidation"

    after = scenario.created_at
    if after >= now:
        return None
    daily = read(series.id, "1d", after, now)
    if daily.is_empty():
        return None

    day_bars = ScenarioBars.from_frame(daily)
    last = bisect_right(day_bars.ends, branch.expiry) - 1
    finished = day_bars.ends[-1] >= branch.expiry
    if last < 0:
        missing = _missing_sessions(config, series, daily, after, branch.expiry)
        return missing or "no daily bar ends after the save and by expiry"

    path = DailyPath(
        day_bars.ends, day_bars.values["high"], day_bars.values["low"], day_bars.values["close"]
    )
    stop_frame = levels.invalidation.timeframe
    stop_rows = daily if stop_frame == "1d" else read(series.id, stop_frame, after, path.ends[last])
    stops = day_bars if stop_frame == "1d" else ScenarioBars.from_frame(stop_rows)
    touch = scenario_touch(path, stops, 0, last, levels, created_at=after)
    outcome: Outcome
    if touch is None:
        outcome, frame, index, price = "expired", "1d", last, float(path.close[last])
        evidence = daily
        check_until = branch.expiry if finished else path.ends[last]
    elif touch.hit:
        outcome, frame, index, price = "target_hit", "1d", touch.daily_index, target
        evidence = daily
        check_until = path.ends[index]
    else:
        outcome, price = "invalidated", stop
        if touch.stop_index is None:
            frame, index, evidence = "1d", touch.daily_index, daily
        else:
            frame, index, evidence = stop_frame, touch.stop_index, stop_rows
        check_until = evidence["bar_end"][index]

    missing = _missing_sessions(config, series, daily, after, check_until)
    if missing is None and stop_frame != "1d":
        missing = _missing_periods(config, series, stop_frame, stop_rows, after, check_until)
    if missing:
        return missing
    if touch is None and not finished:
        return None

    start, end, label = evidence.select("bar_start", "bar_end", "label_date").row(index)
    return Resolution(outcome, frame, start, end, price, snapshot_id, now), label


def resolve_scenarios(
    store: ScenarioStore, access: DataAccess, config: Config, now: datetime
) -> Iterator[str]:
    """Resolve open branches, giving each line to print as soon as its result is recorded."""
    if access.mode != "live":
        raise ValueError("scenario resolution requires live access")
    if now.utcoffset() is None:
        raise ValueError("resolution time must be timezone-aware")

    @cache
    def own_latest(snapshot_id: str, series: str, timeframe: str) -> datetime | None:
        own = DataAccess("live", access.data_root, snapshot_id)
        return latest_available_at(own.bars(series, timeframe))

    @lru_cache(maxsize=16)
    def read(series: str, timeframe: str, after: datetime, until: datetime) -> pl.DataFrame:
        bars = access.outcome_bars(series, timeframe, after, until)
        return bars.filter(pl.col("available_at") <= now)

    scenarios = store.list()
    if not scenarios:
        yield "No scenarios."
        return
    resolved = still_open = practice = 0
    for scenario in scenarios:
        branches = [
            (position, branch)
            for position, branch in enumerate(scenario.branches)
            if branch.status == "open"
        ]
        if not branches:
            continue
        reason = None
        try:
            latest = own_latest(scenario.snapshot_id, scenario.series_id, scenario.timeframe)
        except FileNotFoundError:
            reason = f"own snapshot {scenario.snapshot_id} is missing"
        except (ValueError, pl.exceptions.PolarsError) as error:
            reason = f"own snapshot cannot be read: {error}"
        else:
            if is_practice(scenario.as_of, latest):
                yield f"{scenario.scenario_id}: practice, replay only"
                practice += 1
                continue

        instrument = config.instruments.get(scenario.instrument)
        series = instrument.series.get(scenario.series_id) if instrument else None
        for position, branch in branches:
            prefix = f"{scenario.scenario_id} {branch.label}"
            if reason is not None or series is None:
                result = reason or f"unknown series {scenario.series_id}"
            else:
                try:
                    result = _evaluate_branch(
                        scenario, branch, series, config, read, access.snapshot_id, now
                    )
                except (ValueError, HoldoutError) as error:
                    result = str(error)
                except (KeyError, pl.exceptions.PolarsError) as error:
                    result = f"cannot be evaluated: {error}"

            if result is None or isinstance(result, str):
                still_open += 1
                detail = f" ({result})" if result else ""
                yield f"{prefix}: still open{detail}"
                continue

            resolution, label = result
            assert scenario.scenario_id is not None
            if store.record_resolution(scenario.scenario_id, position, resolution):
                resolved += 1
                outcome = resolution.outcome.replace("_", " ")
                price = str(resolution.price).removesuffix(".0")
                yield f"{prefix}: {outcome} at {price} on {label} ({resolution.timeframe} bar)"
            else:
                yield f"{prefix}: already resolved by another run"

    yield f"{resolved} resolved, {still_open} still open, {practice} practice"
