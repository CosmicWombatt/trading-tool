"""Calculate session and release timestamps from configured schedules."""

from collections.abc import Set
from datetime import UTC, date, datetime, time, timedelta

from tt.config import BarCalendar, Config, Releases, Session

ONE_DAY = timedelta(days=1)
# Vendors may stamp a bar after its close (Yahoo: the newest ASX bar at 16:25).
LATE_STAMP_ALLOWANCE = timedelta(hours=1)


def trading_date(stamp: datetime, session: Session) -> date:
    """Return the local trading date identified by the source timestamp."""
    local = stamp.astimezone(session.timezone)
    day = local.date()
    if session.close is not None and session.open >= session.close and local.time() >= session.open:
        # An overnight session is labelled with the date on which it closes.
        day += ONE_DAY
    return day


def session_bounds(day: date, session: Session) -> tuple[datetime, datetime]:
    """Return UTC bounds for the session labelled with the given local trading date."""
    first = day
    last = day
    close = session.close
    if close is None:
        last += ONE_DAY
        close = time.min
    elif session.open >= close:
        first -= ONE_DAY
    return (
        datetime.combine(first, session.open, session.timezone).astimezone(UTC),
        datetime.combine(last, close, session.timezone).astimezone(UTC),
    )


def check_session_stamp(stamp: datetime, day: date, session: Session) -> tuple[datetime, datetime]:
    """Validate the source timestamp and return its session's UTC bounds."""
    start, end = session_bounds(day, session)
    if not start <= stamp < end + LATE_STAMP_ALLOWANCE:
        raise ValueError(f"source timestamp {stamp.isoformat()} is outside its session for {day}")
    if session.open == time.min and session.close is None and stamp != start:
        raise ValueError(f"bar_start must be at 00:00:00 {session.timezone.key}")
    return start, end


def check_coverage(day: date, calendar_from: date | None, through: date | None) -> None:
    if calendar_from is not None and day < calendar_from:
        raise ValueError(f"{day} is before calendar coverage from {calendar_from}")
    if through is not None and day > through:
        raise ValueError(f"{day} is after calendar coverage through {through}")


def nth_bar_after(
    label_date: date, n: int, timeframe: str, session: Session, calendar: BarCalendar
) -> tuple[datetime, datetime]:
    """Return the scheduled bounds of the nth daily or weekly bar after the given label."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if timeframe not in ("1d", "1w"):
        raise ValueError("timeframe must be 1d or 1w")
    if not calendar.weekdays:
        raise ValueError("calendar has no trading weekdays")
    check_coverage(label_date, calendar.first, calendar.through)
    days_per_bar = 1 if timeframe == "1d" else 7
    label = label_date
    while True:
        label += days_per_bar * ONE_DAY
        sessions = []
        for offset in range(days_per_bar):
            day = label + offset * ONE_DAY
            check_coverage(day, calendar.first, calendar.through)
            if calendar.expects(day):
                sessions.append(day)
        if sessions:
            n -= 1
            if n == 0:
                return session_bounds(sessions[0], session)[0], session_bounds(
                    sessions[-1], session
                )[1]


def nth_business_day_after(
    day: date,
    n: int,
    holidays: Set[date],
    through: date | None,
    *,
    calendar_from: date | None = None,
) -> date:
    """Count weekdays after day, excluding holidays and requiring calendar coverage."""
    if n < 1:
        raise ValueError("n must be at least 1")
    check_coverage(day, calendar_from, through)
    while n:
        day += ONE_DAY
        check_coverage(day, calendar_from, through)
        if day.weekday() < 5 and day not in holidays:
            n -= 1
    return day


def cftc_available_at(position: date, dataset: str, config: Config) -> tuple[datetime, bool]:
    """Return the CFTC release timestamp and whether it is estimated."""
    releases = config.curation.releases
    if releases is None:
        raise ValueError("CFTC releases are not configured")
    cftc = releases.cftc
    holidays = config.calendars[cftc.calendar]
    calendar_from = config.calendar_from[cftc.calendar]
    if cftc.calendar_from is not None:
        calendar_from = max(cftc.calendar_from, calendar_from or date.min)
    through = config.calendar_through[cftc.calendar]
    check_coverage(position, calendar_from, through)
    override = next((rule for rule in cftc.overrides if rule.first <= position <= rule.last), None)
    estimated = False
    if override is not None and override.exact is not None:
        release_day = override.exact
    else:
        release_day = nth_business_day_after(
            position, cftc.business_days_after, holidays, through, calendar_from=calendar_from
        )
        if override is not None and override.not_before is not None:
            release_day = max(release_day, override.not_before)
            estimated = True

    backfill = cftc.backfills.get(dataset)
    if backfill is not None and position < backfill.positions_before:
        release_day = max(release_day, backfill.not_before)
        estimated = True

    check_coverage(release_day, calendar_from, through)
    available_at = datetime.combine(release_day, cftc.time, releases.timezone).astimezone(UTC)
    return available_at, estimated


def fred_available_at(series_id: str, vintage: date, releases: Releases) -> datetime:
    """Return the FRED vintage timestamp, using next-day midnight if no time is listed."""
    release_time = releases.fred_times.get(series_id)
    if release_time is None:
        vintage += ONE_DAY
        release_time = time.min
    return datetime.combine(vintage, release_time, releases.timezone).astimezone(UTC)


def worldbank_release(period_end: date, config: Config) -> tuple[date, datetime]:
    """Return the Pink Sheet release day and next-day midnight in UTC."""
    releases = config.curation.releases
    if releases is None or releases.worldbank is None:
        raise ValueError("World Bank releases are not configured")
    rule = releases.worldbank
    day = nth_business_day_after(
        period_end,
        rule.business_days_after,
        config.calendars[rule.calendar],
        config.calendar_through[rule.calendar],
        calendar_from=config.calendar_from[rule.calendar],
    )
    available_at = datetime.combine(day + ONE_DAY, time.min, releases.timezone).astimezone(UTC)
    return day, available_at
