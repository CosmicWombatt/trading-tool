from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest

from tt.calendar import cftc_available_at, fred_available_at, nth_bar_after, nth_business_day_after
from tt.config import Backfill, Config, Override, Releases, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DISAGGREGATED = "72hh-3qpy"
FINANCIAL_FUTURES = "gpe5-46if"


@pytest.fixture(scope="module")
def release_config() -> Config:
    return load_config(REPO_ROOT)


@pytest.fixture(scope="module")
def releases(release_config: Config) -> Releases:
    releases = release_config.curation.releases
    assert releases is not None
    return releases


@pytest.mark.parametrize(
    ("position", "dataset", "expected", "estimated"),
    [
        ("2021-06-15", DISAGGREGATED, "2021-06-21 19:30", False),
        ("2021-06-01", DISAGGREGATED, "2021-06-04 19:30", False),
        ("2021-06-29", DISAGGREGATED, "2021-07-02 19:30", False),
        ("2014-12-23", DISAGGREGATED, "2014-12-30 20:30", False),
        ("2015-06-30", DISAGGREGATED, "2015-07-06 19:30", False),
        ("2025-01-07", DISAGGREGATED, "2025-01-13 20:30", False),
        ("2020-12-21", DISAGGREGATED, "2020-12-28 20:30", False),
        ("2026-01-20", DISAGGREGATED, "2026-01-23 20:30", False),
        ("2025-11-10", DISAGGREGATED, "2025-12-10 20:30", False),
        ("2025-12-23", DISAGGREGATED, "2025-12-29 20:30", False),
        ("2019-01-15", DISAGGREGATED, "2019-03-29 19:30", True),
        ("2013-10-08", DISAGGREGATED, "2013-11-08 20:30", True),
        ("2006-06-13", DISAGGREGATED, "2010-05-07 19:30", True),
        ("2008-12-22", FINANCIAL_FUTURES, "2010-12-03 20:30", True),
        ("2008-12-30", DISAGGREGATED, "2010-05-07 19:30", True),
        ("2009-12-29", DISAGGREGATED, "2010-05-07 19:30", True),
        ("2010-01-05", DISAGGREGATED, "2010-01-08 20:30", False),
        ("2006-06-13", FINANCIAL_FUTURES, "2010-12-03 20:30", True),
        ("2031-12-23", DISAGGREGATED, "2031-12-29 20:30", False),
    ],
)
def test_cftc_release_dates(
    release_config: Config,
    position: str,
    dataset: str,
    expected: str,
    estimated: bool,
) -> None:
    result = cftc_available_at(date.fromisoformat(position), dataset, release_config)
    assert result == (datetime.fromisoformat(expected).replace(tzinfo=UTC), estimated)
    assert result[0].tzinfo is UTC


@pytest.mark.parametrize(
    ("position", "expected"),
    [(date(2008, 12, 22), date(2008, 12, 29)), (date(2008, 12, 30), date(2009, 1, 5))],
)
def test_cftc_2008_schedule_without_backfills(
    release_config: Config, releases: Releases, position: date, expected: date
) -> None:
    cftc = replace(releases.cftc, backfills={})
    config = replace(
        release_config,
        curation=replace(release_config.curation, releases=replace(releases, cftc=cftc)),
    )
    assert cftc_available_at(position, FINANCIAL_FUTURES, config) == (
        datetime.combine(expected, time(20, 30), UTC),
        False,
    )


POSITIONS_2026 = [date(2025, 12, 30) + timedelta(weeks=week) for week in range(52)]
SCHEDULE_EXCEPTIONS_2026 = {
    date(2025, 12, 30): date(2026, 1, 5),
    date(2026, 6, 16): date(2026, 6, 22),
    date(2026, 6, 30): date(2026, 7, 6),
    date(2026, 11, 10): date(2026, 11, 16),
    date(2026, 11, 24): date(2026, 11, 30),
    date(2026, 12, 22): date(2026, 12, 28),
}


@pytest.mark.parametrize("position", POSITIONS_2026, ids=date.isoformat)
def test_cftc_2026_schedule(release_config: Config, position: date) -> None:
    expected = SCHEDULE_EXCEPTIONS_2026.get(position, position + timedelta(days=3))
    hour = 19 if date(2026, 3, 8) <= expected < date(2026, 11, 1) else 20
    available_at, estimated = cftc_available_at(position, DISAGGREGATED, release_config)
    assert available_at == datetime(
        expected.year, expected.month, expected.day, hour, 30, tzinfo=UTC
    )
    assert estimated is False


@pytest.mark.parametrize(
    ("position", "out_of_coverage"),
    [
        (date(1999, 12, 28), "1999-12-28"),
        (date(2031, 12, 30), "2032-01-01"),
        (date(2032, 1, 6), "2032-01-06"),
    ],
)
def test_cftc_rejects_dates_outside_calendar(
    release_config: Config, position: date, out_of_coverage: str
) -> None:
    with pytest.raises(ValueError, match=out_of_coverage):
        cftc_available_at(position, DISAGGREGATED, release_config)


def test_cftc_uses_configured_calendar(release_config: Config, releases: Releases) -> None:
    position = date(2026, 1, 20)
    calendar = "alternative"
    cftc = replace(releases.cftc, calendar=calendar)
    config = replace(
        release_config,
        curation=replace(release_config.curation, releases=replace(releases, cftc=cftc)),
        calendars={**release_config.calendars, calendar: frozenset({date(2026, 1, 23)})},
        calendar_from={**release_config.calendar_from, calendar: position},
        calendar_through={**release_config.calendar_through, calendar: date(2026, 1, 26)},
    )
    assert cftc_available_at(position, DISAGGREGATED, config) == (
        datetime(2026, 1, 26, 20, 30, tzinfo=UTC),
        False,
    )


def test_cftc_rejects_override_release_past_coverage(
    release_config: Config, releases: Releases
) -> None:
    position = date(2031, 12, 23)
    override = Override(position, position, date(2032, 1, 2), None, "Test")
    cftc = replace(releases.cftc, overrides=(override,))
    config = replace(
        release_config,
        curation=replace(release_config.curation, releases=replace(releases, cftc=cftc)),
    )
    with pytest.raises(ValueError, match="2032-01-02"):
        cftc_available_at(position, DISAGGREGATED, config)


def test_business_day_checks_starting_date() -> None:
    with pytest.raises(ValueError, match="1999-12-31"):
        nth_business_day_after(
            date(1999, 12, 31), 1, frozenset(), None, calendar_from=date(2000, 1, 1)
        )
    with pytest.raises(ValueError, match="2032-01-06"):
        nth_business_day_after(date(2032, 1, 6), 1, frozenset(), date(2031, 12, 31))


def test_business_day_checks_coverage_before_skipping_a_weekend() -> None:
    friday = date(2026, 1, 23)
    assert nth_business_day_after(friday, 1, frozenset(), None) == date(2026, 1, 26)
    with pytest.raises(ValueError, match="2026-01-24"):
        nth_business_day_after(friday, 1, frozenset(), friday)


@pytest.mark.parametrize("use_override", [True, False], ids=["override", "backfill"])
def test_cftc_marks_estimated_when_bound_does_not_move_release(
    release_config: Config, releases: Releases, use_override: bool
) -> None:
    position = date(2026, 1, 20)
    bound = date(2026, 1, 22)
    if use_override:
        cftc = replace(
            releases.cftc, overrides=(Override(position, position, None, bound, "Test"),)
        )
    else:
        cftc = replace(releases.cftc, backfills={DISAGGREGATED: Backfill(date(2026, 1, 21), bound)})
    config = replace(
        release_config,
        curation=replace(release_config.curation, releases=replace(releases, cftc=cftc)),
    )
    available_at, estimated = cftc_available_at(position, DISAGGREGATED, config)
    assert available_at == datetime(2026, 1, 23, 20, 30, tzinfo=UTC)
    assert estimated is True


@pytest.mark.parametrize(
    ("series_id", "vintage", "expected"),
    [
        ("US.macro.CPIAUCSL", "2025-10-24", "2025-10-25 04:00"),
        ("US.macro.CPIAUCSL", "2026-02-13", "2026-02-14 05:00"),
        ("US.macro.DGS10", "2005-07-06", "2005-07-07 04:00"),
        ("US.macro.DGS10", "2026-01-15", "2026-01-16 05:00"),
    ],
)
def test_fred_release_dates(
    releases: Releases, series_id: str, vintage: str, expected: str
) -> None:
    available_at = fred_available_at(series_id, date.fromisoformat(vintage), releases)
    assert available_at == datetime.fromisoformat(expected).replace(tzinfo=UTC)
    assert available_at.tzinfo is UTC


@pytest.mark.parametrize(
    ("vintage", "expected"),
    [
        ("2025-10-24", "2025-10-24 12:30"),
        ("2026-02-13", "2026-02-13 13:30"),
        ("1971-11-23", "1971-11-23 13:30"),
        ("1972-08-22", "1972-08-22 12:30"),
    ],
)
def test_fred_uses_configured_release_time(releases: Releases, vintage: str, expected: str) -> None:
    series_id = "US.macro.CPIAUCSL"
    configured = replace(releases, fred_times={series_id: time(8, 30)})
    available_at = fred_available_at(series_id, date.fromisoformat(vintage), configured)
    assert available_at == datetime.fromisoformat(expected).replace(tzinfo=UTC)
    assert available_at.tzinfo is UTC


@pytest.mark.parametrize(
    ("instrument", "series_id", "timeframe", "label", "n", "start", "end"),
    [
        ("BTC", "BTC.spot.bitstamp", "1d", "2021-04-16", 17, "2021-05-03", "2021-05-04"),
        ("BTC", "BTC.spot.bitstamp", "1w", "2021-09-27", 3, "2021-10-18", "2021-10-25"),
        (
            "XAU",
            "XAU.tradable.GLD",
            "1w",
            "2021-03-22",
            1,
            "2021-03-29 13:30",
            "2021-04-01 20:00",
        ),
        (
            "XAU",
            "XAU.tradable.GLD",
            "1d",
            "2021-04-01",
            1,
            "2021-04-05 13:30",
            "2021-04-05 20:00",
        ),
    ],
)
def test_nth_bar_after(
    release_config: Config,
    instrument: str,
    series_id: str,
    timeframe: str,
    label: str,
    n: int,
    start: str,
    end: str,
) -> None:
    series = release_config.instruments[instrument].series[series_id]
    assert nth_bar_after(
        date.fromisoformat(label),
        n,
        timeframe,
        series.session,
        release_config.bar_calendar(series.calendar),
    ) == (
        datetime.fromisoformat(start).replace(tzinfo=UTC),
        datetime.fromisoformat(end).replace(tzinfo=UTC),
    )


@pytest.mark.parametrize(("n", "timeframe"), [(0, "1d"), (1, "1M")])
def test_nth_bar_rejects_unsupported_input(release_config: Config, n: int, timeframe: str) -> None:
    series = release_config.instruments["BTC"].series["BTC.spot.bitstamp"]
    with pytest.raises(ValueError):
        nth_bar_after(
            date(2021, 4, 16),
            n,
            timeframe,
            series.session,
            release_config.bar_calendar(series.calendar),
        )


def test_nth_week_skips_a_week_with_no_sessions(release_config: Config) -> None:
    series = release_config.instruments["XAU"].series["XAU.tradable.GLD"]
    calendar = release_config.bar_calendar(series.calendar)
    closed = frozenset(date(2021, 3, day) for day in range(22, 27))
    calendar = replace(calendar, holidays=calendar.holidays | closed)
    assert nth_bar_after(date(2021, 3, 15), 1, "1w", series.session, calendar) == (
        datetime(2021, 3, 29, 13, 30, tzinfo=UTC),
        datetime(2021, 4, 1, 20, tzinfo=UTC),
    )
    with pytest.raises(ValueError, match="2021-03-29"):
        nth_bar_after(
            date(2021, 3, 15),
            1,
            "1w",
            series.session,
            replace(calendar, through=date(2021, 3, 28)),
        )
