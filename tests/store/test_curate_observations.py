import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from random import Random

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from worldbank_fixture import MONTHS, pink_sheet

from tt.config import Config, load_config
from tt.sources.cftc import CftcAdapter
from tt.sources.fred import FredAdapter
from tt.sources.registry import get_parser
from tt.store.curate import (
    OBSERVATIONS_SCHEMA,
    CuratedObservations,
    ParsedRaw,
    curate_observations,
)

REPO = Path(__file__).parents[2]
FIXTURES = REPO / "tests/fixtures/handchecked"
CPI = "US.macro.CPIAUCSL"
DGS10 = "US.macro.DGS10"
GOLD = "XAU.positioning.cftc"
ONCHAIN = "BTC.onchain.coinmetrics"
PINK_GOLD = "XAU.monthly_context.worldbank"
SPX = "SPX.spot.fred"
FETCHED_AT = datetime(2026, 11, 30, 1, tzinfo=UTC)
REPORT_DATE = "report_date_as_yyyy_mm_dd"


def _utc(day: str, time: str) -> datetime:
    return datetime.fromisoformat(f"{day}T{time}Z")


def _fred_raw(
    *rows: tuple[str, str, str], fetched_at: datetime = FETCHED_AT, name: str = "fred.json"
) -> ParsedRaw:
    content = json.dumps(
        {
            "observations": [
                {
                    "date": period,
                    "realtime_start": vintage,
                    "realtime_end": vintage,
                    "value": value,
                }
                for period, vintage, value in rows
            ]
        }
    ).encode()
    return ParsedRaw(fetched_at, name, FredAdapter.parse(content))


def _cftc_raw(
    *reports: dict[str, str], fetched_at: datetime = FETCHED_AT, name: str = "cftc.json"
) -> ParsedRaw:
    return ParsedRaw(fetched_at, name, CftcAdapter.parse(json.dumps(reports).encode()))


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(REPO)


@pytest.fixture(scope="module")
def cpi_raw() -> tuple[ParsedRaw, ParsedRaw]:
    early = FIXTURES / "fred_CPIAUCSL_1971-1973.json"
    recent = FIXTURES / "fred_CPIAUCSL_2025.json"
    return (
        ParsedRaw(FETCHED_AT, early.name, FredAdapter.parse(early.read_bytes())),
        ParsedRaw(
            FETCHED_AT + timedelta(seconds=1), recent.name, FredAdapter.parse(recent.read_bytes())
        ),
    )


@pytest.fixture(scope="module")
def gold_raw() -> ParsedRaw:
    path = FIXTURES / "cftc_gold_2021-06.json"
    return ParsedRaw(FETCHED_AT, path.name, CftcAdapter.parse(path.read_bytes()))


@pytest.fixture
def gold_report(config: Config) -> dict[str, str]:
    reports: list[dict[str, str]] = json.loads((FIXTURES / "cftc_gold_2021-06.json").read_bytes())
    position_date = "2021-06-15T00:00:00.000"
    report = next(report for report in reports if report[REPORT_DATE] == position_date)
    return {REPORT_DATE: position_date} | {
        field: report[field] for field in config.observations[GOLD].fields.values()
    }


@pytest.fixture(scope="module")
def cpi(config: Config, cpi_raw: tuple[ParsedRaw, ParsedRaw]) -> CuratedObservations:
    return curate_observations(config.observations[CPI], config, cpi_raw)


@pytest.fixture
def spx_raw() -> ParsedRaw:
    return _fred_raw(
        ("2016-12-01", "2026-11-30", "2191.08"),
        ("2026-11-27", "2026-11-30", "7297.49"),
        fetched_at=_utc("2026-11-30", "12:00"),
    )


def _period(frame: pl.DataFrame, day: str, field: str = "value") -> pl.DataFrame:
    return frame.filter(pl.col("period_date") == date.fromisoformat(day), pl.col("field") == field)


def _vintages(frame: pl.DataFrame) -> list[tuple[object, ...]]:
    return frame.select("vintage", "value", "available_at", "estimated").rows()


def test_spx_first_values_are_estimated_from_period_end(config: Config, spx_raw: ParsedRaw) -> None:
    result = curate_observations(config.observations[SPX], config, [spx_raw])

    assert result.frame.height == 2
    assert _vintages(_period(result.frame, "2016-12-01")) == [
        (date(2026, 11, 30), 2191.08, _utc("2016-12-02", "05:00"), True),
    ]
    assert _vintages(_period(result.frame, "2026-11-27")) == [
        (date(2026, 11, 30), 7297.49, _utc("2026-11-28", "05:00"), True),
    ]
    assert result.notes == {"first_vintage": "2026-11-30", "early_lag_days": 0, "alfred": False}


@pytest.mark.parametrize(
    ("value", "later_vintages"),
    [
        pytest.param(
            "7298.00",
            [(date(2026, 12, 2), 7298.0, _utc("2026-12-03", "05:00"), False)],
            id="changed",
        ),
        pytest.param("7297.49", [], id="unchanged"),
    ],
)
def test_spx_later_fetch(
    config: Config, spx_raw: ParsedRaw, value: str, later_vintages: list[tuple[object, ...]]
) -> None:
    later = _fred_raw(
        ("2026-11-27", "2026-12-02", value),
        ("2026-11-30", "2026-12-02", "7300.00"),
        fetched_at=_utc("2026-12-03", "12:00"),
    )
    result = curate_observations(config.observations[SPX], config, [spx_raw, later])

    assert result.frame.height == 3 + len(later_vintages)
    assert _vintages(_period(result.frame, "2026-11-27")) == [
        (date(2026, 11, 30), 7297.49, _utc("2026-11-28", "05:00"), True),
        *later_vintages,
    ]
    assert _vintages(_period(result.frame, "2026-11-30")) == [
        (date(2026, 12, 2), 7300.0, _utc("2026-12-01", "05:00"), True),
    ]


def test_cpi_schema_and_notes(cpi: CuratedObservations) -> None:
    expected_schema = pl.Schema(
        {
            "series_id": pl.Utf8,
            "field": pl.Utf8,
            "period_date": pl.Date,
            "period_end": pl.Date,
            "vintage": pl.Date,
            "value": pl.Float64,
            "available_at": pl.Datetime("us", "UTC"),
            "estimated": pl.Boolean,
            "quality": pl.Utf8,
        }
    )
    assert cpi.frame.schema == OBSERVATIONS_SCHEMA == expected_schema
    assert cpi.frame.height == 78
    assert cpi.frame["series_id"].to_list() == [CPI] * 78
    assert cpi.frame["quality"].to_list() == ["ok"] * 78
    assert cpi.notes == {"first_vintage": "1972-07-21", "early_lag_days": 23}
    assert_frame_equal(cpi.frame, cpi.frame.sort("series_id", "field", "period_date", "vintage"))


def test_cpi_pre_vintage_and_revisions(cpi: CuratedObservations) -> None:
    october = _period(cpi.frame, "1971-10-01")
    assert october["period_end"].to_list() == [date(1971, 10, 31)] * 4
    assert _vintages(october) == [
        (date(1972, 7, 21), 122.39, _utc("1971-11-24", "05:00"), True),
        (date(1973, 5, 22), 122.4, _utc("1973-05-23", "04:00"), False),
        (date(1973, 6, 21), None, _utc("1973-06-22", "04:00"), False),
        (date(1994, 2, 17), 40.9, _utc("1994-02-18", "05:00"), False),
    ]


def test_cpi_first_seen_cap_and_pre_vintage_boundary(cpi: CuratedObservations) -> None:
    june = _vintages(_period(cpi.frame, "1972-06-01"))[0]
    july = _vintages(_period(cpi.frame, "1972-07-01"))[0]
    august = _vintages(_period(cpi.frame, "1972-08-01"))[0]
    assert (june[0], *june[2:]) == (date(1972, 7, 21), _utc("1972-07-22", "04:00"), True)
    assert july == (date(1972, 8, 22), 125.31, _utc("1972-08-23", "04:00"), True)
    assert (august[0], *august[2:]) == (date(1972, 9, 22), _utc("1972-09-23", "04:00"), False)


def test_delayed_cpi_is_only_visible_at_availability(cpi: CuratedObservations) -> None:
    september = _period(cpi.frame, "2025-09-01")
    assert september["period_end"].to_list() == [date(2025, 9, 30)] * 2
    assert _vintages(september) == [
        (date(2025, 10, 24), 324.368, _utc("2025-10-25", "04:00"), False),
        (date(2026, 2, 13), 324.245, _utc("2026-02-14", "05:00"), False),
    ]
    assert september.filter(pl.col("available_at") <= _utc("2025-10-25", "03:59")).is_empty()
    known = september.filter(pl.col("available_at") <= _utc("2025-10-25", "04:00"))
    assert known.sort("vintage").tail(1)["value"].to_list() == [324.368]
    assert _vintages(_period(cpi.frame, "2025-10-01")) == [
        (date(2025, 12, 18), None, _utc("2025-12-19", "05:00"), False)
    ]


def test_cpi_clipped_repeat_is_dropped_and_return_to_old_value_is_kept(
    config: Config, cpi_raw: tuple[ParsedRaw, ParsedRaw], cpi: CuratedObservations
) -> None:
    repeated = _fred_raw(("2025-09-01", "2026-03-01", "324.245"))
    returned = _fred_raw(("2025-09-01", "2026-04-01", "324.368"))
    series = config.observations[CPI]

    same = curate_observations(series, config, (*cpi_raw, repeated))
    assert same.frame.height == 78
    assert_frame_equal(same.frame, cpi.frame, check_exact=True)
    changed = curate_observations(series, config, (*cpi_raw, returned))
    assert changed.frame.height == 79
    assert _vintages(_period(changed.frame, "2025-09-01"))[-1][:2] == (date(2026, 4, 1), 324.368)


def test_cpi_is_independent_of_payload_order(
    config: Config, cpi_raw: tuple[ParsedRaw, ParsedRaw], cpi: CuratedObservations
) -> None:
    shuffled = list(cpi_raw)
    Random(1).shuffle(shuffled)
    assert shuffled[0].name == cpi_raw[1].name
    result = curate_observations(config.observations[CPI], config, shuffled)
    assert_frame_equal(result.frame, cpi.frame, check_exact=True)
    assert result.notes == cpi.notes


def test_fred_daily_default_release_time(config: Config) -> None:
    daily = _fred_raw(("2005-07-06", "2005-07-07", "4.00"), ("2005-07-07", "2005-07-08", "4.01"))
    result = curate_observations(config.observations[DGS10], config, [daily])

    assert result.notes == {"first_vintage": "2005-07-07", "early_lag_days": 1}
    assert result.frame["period_date"].equals(result.frame["period_end"])
    assert _vintages(result.frame) == [
        (date(2005, 7, 7), 4.00, _utc("2005-07-08", "04:00"), True),
        (date(2005, 7, 8), 4.01, _utc("2005-07-09", "04:00"), False),
    ]


def test_fred_pre_vintage_without_lag_evidence(config: Config) -> None:
    daily = _fred_raw(("2005-06-01", "2005-06-28", "4.00"), ("2005-06-02", "2005-06-28", "4.01"))
    result = curate_observations(config.observations[DGS10], config, [daily])

    assert result.notes == {"first_vintage": "2005-06-28", "early_lag_days": None}
    assert _vintages(result.frame) == [
        (date(2005, 6, 28), 4.00, _utc("2005-06-29", "04:00"), True),
        (date(2005, 6, 28), 4.01, _utc("2005-06-29", "04:00"), True),
    ]


def test_fred_same_vintage_uses_latest_fetch_then_filename(config: Config) -> None:
    older = _fred_raw(("2005-07-08", "2005-07-08", "3.90"), name="zz.json")
    newer = _fred_raw(
        ("2005-07-08", "2005-07-08", "4.01"),
        fetched_at=FETCHED_AT + timedelta(seconds=1),
        name="a.json",
    )
    winner = _fred_raw(
        ("2005-07-08", "2005-07-08", "."),
        ("2005-07-08", "2005-07-09", "."),
        fetched_at=newer.fetched_at,
        name="z.json",
    )
    series = config.observations[DGS10]
    result = curate_observations(series, config, [winner, older, newer])

    assert _vintages(result.frame) == [(date(2005, 7, 8), None, _utc("2005-07-09", "04:00"), False)]
    assert result.notes == {"first_vintage": "2005-07-08", "early_lag_days": None}
    assert_frame_equal(
        result.frame, curate_observations(series, config, [newer, older, winner]).frame
    )


def test_cftc_holiday_shift(config: Config, gold_raw: ParsedRaw) -> None:
    result = curate_observations(config.observations[GOLD], config, [gold_raw])

    assert result.frame.height == 70
    assert set(result.frame["field"].to_list()) == config.observations[GOLD].fields.keys()
    assert result.frame["quality"].to_list() == ["ok"] * 70
    assert result.frame["period_date"].equals(result.frame["period_end"])
    assert "missing_fields" not in result.notes
    assert _vintages(_period(result.frame, "2021-06-15", "managed_money_long")) == [
        (date(2021, 6, 21), 138546.0, _utc("2021-06-21", "19:30"), False)
    ]
    assert _vintages(_period(result.frame, "2021-06-22", "managed_money_short")) == [
        (date(2021, 6, 25), 47502.0, _utc("2021-06-25", "19:30"), False)
    ]
    assert _vintages(_period(result.frame, "2021-06-29", "open_interest")) == [
        (date(2021, 7, 2), 453360.0, _utc("2021-07-02", "19:30"), False)
    ]


@pytest.mark.parametrize(("value", "rows"), [("138600", 71), ("138546", 70)])
def test_cftc_only_changed_value_adds_a_vintage(
    config: Config, gold_raw: ParsedRaw, gold_report: dict[str, str], value: str, rows: int
) -> None:
    fetched_at = _utc("2026-12-07", "01:00")
    correction = _cftc_raw(
        gold_report | {"m_money_positions_long_all": value}, fetched_at=fetched_at
    )
    series = config.observations[GOLD]
    result = curate_observations(series, config, [correction, gold_raw])
    past = _period(result.frame, "2021-06-15", "managed_money_long")

    assert result.frame.height == rows
    expected = [(date(2021, 6, 21), 138546.0, _utc("2021-06-21", "19:30"), False)]
    if rows == 71:
        expected.append((date(2026, 12, 7), 138600.0, fetched_at, False))
    assert _vintages(past) == expected
    known = past.filter(pl.col("available_at") < fetched_at)
    assert known.tail(1)["value"].to_list() == [138546.0]
    assert_frame_equal(
        result.frame,
        curate_observations(series, config, [gold_raw, correction]).frame,
        check_exact=True,
    )


def test_cftc_same_correction_vintage_uses_latest_fetch_then_filename(
    config: Config, gold_raw: ParsedRaw, gold_report: dict[str, str]
) -> None:
    first = _cftc_raw(
        gold_report | {"m_money_positions_long_all": "138600"},
        fetched_at=_utc("2026-12-07", "00:55"),
        name="zz.json",
    )
    last = _cftc_raw(
        gold_report | {"m_money_positions_long_all": "138602"},
        fetched_at=datetime(2026, 12, 6, 20, tzinfo=timezone(timedelta(hours=-5))),
        name="z.json",
    )
    tie = _cftc_raw(
        gold_report | {"m_money_positions_long_all": "138601"},
        fetched_at=_utc("2026-12-07", "01:00"),
        name="a.json",
    )
    result = curate_observations(config.observations[GOLD], config, [last, gold_raw, tie, first])

    assert result.frame.height == 71
    assert _vintages(_period(result.frame, "2021-06-15", "managed_money_long")) == [
        (date(2021, 6, 21), 138546.0, _utc("2021-06-21", "19:30"), False),
        (date(2026, 12, 7), 138602.0, _utc("2026-12-07", "01:00"), False),
    ]


def test_cftc_missing_field_is_noted(config: Config, gold_report: dict[str, str]) -> None:
    del gold_report["swap__positions_spread_all"]
    raw = _cftc_raw(gold_report)
    result = curate_observations(config.observations[GOLD], config, [raw])

    assert result.frame.height == 13
    assert result.notes["missing_fields"] == [["2021-06-15", "swap_spread"]]


def test_cftc_shutdown_correction_keeps_estimated_release_bound(
    config: Config, gold_report: dict[str, str]
) -> None:
    report = gold_report | {REPORT_DATE: "2019-01-08T00:00:00.000"}
    first = _cftc_raw(report, fetched_at=_utc("2019-03-01", "12:00"))
    correction = _cftc_raw(
        report | {"m_money_positions_long_all": "138600"},
        fetched_at=_utc("2019-03-05", "12:00"),
    )
    result = curate_observations(config.observations[GOLD], config, [correction, first])

    assert _vintages(_period(result.frame, "2019-01-08", "managed_money_long")) == [
        (date(2019, 3, 29), 138546.0, _utc("2019-03-29", "19:30"), True),
        (date(2019, 3, 30), 138600.0, _utc("2019-03-29", "19:30"), True),
    ]
    assert result.frame.height == 15
    other_fields = result.frame.filter(pl.col("field") != "managed_money_long")
    assert other_fields["field"].n_unique() == other_fields.height == 13


def test_cftc_release_day_correction_is_visible_only_after_fetch(
    config: Config, gold_report: dict[str, str]
) -> None:
    first = _cftc_raw(gold_report, fetched_at=_utc("2021-06-21", "20:00"))
    correction = _cftc_raw(
        gold_report | {"m_money_positions_long_all": "138600"},
        fetched_at=_utc("2021-06-21", "22:00"),
    )
    result = curate_observations(config.observations[GOLD], config, [first, correction])
    history = _period(result.frame, "2021-06-15", "managed_money_long")

    assert _vintages(history) == [
        (date(2021, 6, 21), 138546.0, _utc("2021-06-21", "19:30"), False),
        (date(2021, 6, 22), 138600.0, _utc("2021-06-21", "22:00"), False),
    ]
    for decision_time, value in [("21:00", 138546.0), ("22:00", 138600.0)]:
        known = history.filter(pl.col("available_at") <= _utc("2021-06-21", decision_time))
        assert known.sort("vintage").tail(1)["value"].to_list() == [value]
    assert result.frame.height == 15


def test_cftc_release_day_corrections_keep_latest_fetch(
    config: Config, gold_report: dict[str, str]
) -> None:
    first = _cftc_raw(gold_report, fetched_at=_utc("2021-06-21", "20:00"))
    intermediate = _cftc_raw(
        gold_report | {"m_money_positions_long_all": "138600"},
        fetched_at=_utc("2021-06-21", "21:00"),
    )
    last = _cftc_raw(
        gold_report | {"m_money_positions_long_all": "138700"},
        fetched_at=_utc("2021-06-21", "22:00"),
    )
    result = curate_observations(config.observations[GOLD], config, [last, first, intermediate])

    assert _vintages(_period(result.frame, "2021-06-15", "managed_money_long")) == [
        (date(2021, 6, 21), 138546.0, _utc("2021-06-21", "19:30"), False),
        (date(2021, 6, 22), 138700.0, _utc("2021-06-21", "22:00"), False),
    ]
    assert result.frame.height == 15


def test_cftc_correction_reverting_to_first_value_is_kept(
    config: Config, gold_report: dict[str, str]
) -> None:
    first = _cftc_raw(gold_report, fetched_at=_utc("2021-06-21", "20:00"))
    correction = _cftc_raw(
        gold_report | {"m_money_positions_long_all": "138600"},
        fetched_at=_utc("2021-06-23", "01:00"),
    )
    reverted = _cftc_raw(gold_report, fetched_at=_utc("2021-06-24", "01:00"))
    result = curate_observations(config.observations[GOLD], config, [first, correction, reverted])

    assert _vintages(_period(result.frame, "2021-06-15", "managed_money_long")) == [
        (date(2021, 6, 21), 138546.0, _utc("2021-06-21", "19:30"), False),
        (date(2021, 6, 23), 138600.0, _utc("2021-06-23", "01:00"), False),
        (date(2021, 6, 24), 138546.0, _utc("2021-06-24", "01:00"), False),
    ]
    assert result.frame.height == 16


def test_cftc_field_supplied_by_another_payload_is_not_missing(
    config: Config, gold_raw: ParsedRaw, gold_report: dict[str, str]
) -> None:
    del gold_report["swap__positions_spread_all"]
    incomplete = _cftc_raw(gold_report, fetched_at=FETCHED_AT + timedelta(days=1))
    result = curate_observations(config.observations[GOLD], config, [gold_raw, incomplete])

    assert "missing_fields" not in result.notes
    assert result.frame.height == 70


def test_cftc_backfill_availability(config: Config, gold_report: dict[str, str]) -> None:
    raw = _cftc_raw(gold_report | {REPORT_DATE: "2006-06-13T00:00:00.000"})
    result = curate_observations(config.observations[GOLD], config, [raw])

    assert _vintages(_period(result.frame, "2006-06-13", "managed_money_long")) == [
        (date(2010, 5, 7), 138546.0, _utc("2010-05-07", "19:30"), True)
    ]


def test_cftc_release_outside_calendar_coverage(
    config: Config, gold_report: dict[str, str]
) -> None:
    raw = _cftc_raw(gold_report | {REPORT_DATE: "2031-12-30T00:00:00.000"})

    with pytest.raises(ValueError, match="2032-01-01.*after calendar coverage"):
        curate_observations(config.observations[GOLD], config, [raw])


@pytest.fixture(scope="module")
def onchain_raw() -> ParsedRaw:
    path = REPO / "tests/fixtures/sources/coinmetrics_btc_2024-03-25_7d.json"
    return ParsedRaw(
        _utc("2024-04-01", "06:00"), path.name, get_parser("coinmetrics")(path.read_bytes())
    )


def test_coinmetrics_uses_estimated_utc_release(config: Config, onchain_raw: ParsedRaw) -> None:
    result = curate_observations(config.observations[ONCHAIN], config, [onchain_raw])

    assert result.frame.height == 49
    assert result.frame["quality"].to_list() == ["ok"] * 49
    assert result.frame["period_date"].equals(result.frame["period_end"])
    assert result.notes == {}
    assert _vintages(_period(result.frame, "2024-03-29", "mvrv")) == [
        (date(2024, 3, 31), 2.50681430136, _utc("2024-03-31", "00:00"), True)
    ]


def test_coinmetrics_drops_incomplete_utc_day(config: Config, onchain_raw: ParsedRaw) -> None:
    series = config.observations[ONCHAIN]
    early = replace(onchain_raw, fetched_at=_utc("2024-03-31", "23:59"))
    complete = replace(onchain_raw, fetched_at=_utc("2024-04-01", "00:00"))

    incomplete = curate_observations(series, config, [early])
    assert incomplete.frame.height == 42
    assert incomplete.frame.filter(pl.col("period_date") == date(2024, 3, 31)).is_empty()
    assert incomplete.notes == {}

    finished = curate_observations(series, config, [early, complete])
    assert finished.frame.height == 49
    assert _vintages(_period(finished.frame, "2024-03-31", "mvrv")) == [
        (date(2024, 4, 2), 2.54947270434, _utc("2024-04-02", "00:00"), True)
    ]


@pytest.mark.parametrize(
    ("first_fetch", "fetched_at", "vintage", "available_at", "estimated", "height"),
    [
        (
            "2024-04-01T06:00Z",
            "2024-04-05T10:00Z",
            date(2024, 4, 5),
            "2024-04-05T10:00Z",
            False,
            50,
        ),
        (
            "2024-03-30T06:00Z",
            "2024-03-30T12:00Z",
            date(2024, 4, 1),
            "2024-03-31T00:00Z",
            True,
            36,
        ),
    ],
)
def test_coinmetrics_only_changed_values_add_vintages(
    config: Config,
    onchain_raw: ParsedRaw,
    first_fetch: str,
    fetched_at: str,
    vintage: date,
    available_at: str,
    estimated: bool,
    height: int,
) -> None:
    first = replace(onchain_raw, fetched_at=datetime.fromisoformat(first_fetch))
    rows = get_parser("coinmetrics")(
        b'{"data":[{"asset":"btc","time":"2024-03-29T00:00:00.000000000Z",'
        b'"CapMVRVCur":"2.6","AdrActCnt":"847610"}]}'
    )
    correction = ParsedRaw(datetime.fromisoformat(fetched_at), "correction.json", rows)
    result = curate_observations(config.observations[ONCHAIN], config, [correction, first])

    assert result.frame.height == height
    assert result.notes == {}
    assert _vintages(_period(result.frame, "2024-03-29", "mvrv")) == [
        (date(2024, 3, 31), 2.50681430136, _utc("2024-03-31", "00:00"), True),
        (vintage, 2.6, datetime.fromisoformat(available_at), estimated),
    ]
    assert _vintages(_period(result.frame, "2024-03-29", "active_addresses")) == [
        (date(2024, 3, 31), 847610.0, _utc("2024-03-31", "00:00"), True)
    ]


def test_coinmetrics_notes_missing_fields(config: Config) -> None:
    rows = get_parser("coinmetrics")(
        b'{"data":[{"asset":"btc","time":"2024-03-29T00:00:00.000000000Z",'
        b'"CapMrktCurUSD":"100","CapMVRVCur":"2","PriceUSD":"20","SplyCur":"5"}]}'
    )
    raw = ParsedRaw(_utc("2024-04-01", "06:00"), "missing-field.json", rows)
    result = curate_observations(config.observations[ONCHAIN], config, [raw])

    assert result.frame.height == 6
    assert result.notes["missing_fields"] == [["2024-03-29", "active_addresses"]]


def test_worldbank_first_values_and_correction(config: Config) -> None:
    parse = get_parser("worldbank")
    first = ParsedRaw(_utc("2024-04-10", "12:00"), "first.xlsx", parse(pink_sheet()))
    corrected = parse(pink_sheet((*MONTHS[:2], ("2024M03", "2160.00", "24.64"))))
    correction = ParsedRaw(_utc("2024-05-03", "15:00"), "correction.xlsx", corrected)
    repeat = replace(correction, fetched_at=_utc("2024-06-03", "15:00"))
    result = curate_observations(
        config.observations[PINK_GOLD], config, [repeat, correction, first]
    )

    january = _period(result.frame, "2024-01-01")
    assert _vintages(january) == [
        (date(2024, 2, 5), 2034.48, _utc("2024-02-06", "05:00"), True),
    ]
    march = _period(result.frame, "2024-03-01")
    assert march["period_end"].to_list() == [date(2024, 3, 31)] * 2
    assert _vintages(march) == [
        (date(2024, 4, 3), 2158.37, _utc("2024-04-04", "04:00"), True),
        (date(2024, 5, 3), 2160.0, _utc("2024-05-03", "15:00"), False),
    ]
    assert result.frame.height == 4
    assert result.frame["field"].to_list() == ["value"] * 4


@pytest.mark.parametrize(
    ("first_fetch", "march_vintage", "march_available", "estimated"),
    [
        ("2024-04-05", date(2024, 4, 6), _utc("2024-04-06", "12:00"), False),
        ("2024-04-03", date(2024, 4, 3), _utc("2024-04-04", "04:00"), True),
    ],
    ids=["missing-after-release", "missing-before-release"],
)
def test_worldbank_missing_month_and_first_release(
    config: Config,
    first_fetch: str,
    march_vintage: date,
    march_available: datetime,
    estimated: bool,
) -> None:
    parse = get_parser("worldbank")
    first = ParsedRaw(_utc(first_fetch, "12:00"), "first.xlsx", parse(pink_sheet(MONTHS[:2])))
    second = ParsedRaw(_utc("2024-04-06", "12:00"), "second.xlsx", parse(pink_sheet()))
    result = curate_observations(config.observations[PINK_GOLD], config, [second, first])

    assert _vintages(_period(result.frame, "2024-01-01")) == [
        (date(2024, 2, 5), 2034.48, _utc("2024-02-06", "05:00"), True),
    ]
    assert _vintages(_period(result.frame, "2024-02-01")) == [
        (date(2024, 3, 5), 2023.27, _utc("2024-03-06", "05:00"), True),
    ]
    assert _vintages(_period(result.frame, "2024-03-01")) == [
        (march_vintage, 2158.37, march_available, estimated),
    ]


@pytest.mark.parametrize("first_fetch", ["2024-03-15T00:00Z", "2024-04-01T03:59Z"])
def test_worldbank_drops_part_month_prices(config: Config, first_fetch: str) -> None:
    parse = get_parser("worldbank")
    first = ParsedRaw(datetime.fromisoformat(first_fetch), "first.xlsx", parse(pink_sheet()))
    completed = parse(pink_sheet((*MONTHS[:2], ("2024M03", "2160.00", "24.64"))))
    second = ParsedRaw(_utc("2024-04-10", "12:00"), "second.xlsx", completed)
    result = curate_observations(config.observations[PINK_GOLD], config, [first, second])

    assert _vintages(_period(result.frame, "2024-03-01")) == [
        (date(2024, 4, 3), 2160.0, _utc("2024-04-04", "04:00"), True),
    ]


def test_worldbank_historical_federal_holiday(config: Config) -> None:
    # Labor Day on September 5 delays the third federal business day to September 6.
    rows = get_parser("worldbank")(pink_sheet([("1960M08", "35.0", None)]))
    raw = ParsedRaw(_utc("2024-04-10", "12:00"), "first.xlsx", rows)
    result = curate_observations(config.observations[PINK_GOLD], config, [raw])

    assert _vintages(result.frame) == [
        (date(1960, 9, 6), 35.0, _utc("1960-09-07", "04:00"), True),
    ]


@pytest.mark.parametrize("series_id", [CPI, GOLD, ONCHAIN, PINK_GOLD])
def test_empty_observations_keep_schema(config: Config, series_id: str) -> None:
    result = curate_observations(config.observations[series_id], config, [])

    assert result.frame.is_empty()
    assert result.frame.schema == OBSERVATIONS_SCHEMA


def test_fred_price_observations_are_single_source(config: Config) -> None:
    series = config.observations["AUDUSD.spot.fred"]
    raw = _fred_raw(("2005-07-07", "2005-07-08", "0.75"))
    result = curate_observations(series, config, [raw])

    assert result.frame["quality"].to_list() == ["single_source"]


def test_unsupported_observation_source_raises(config: Config) -> None:
    series = replace(config.observations[CPI], source="unknown")
    with pytest.raises(ValueError, match="unknown"):
        curate_observations(series, config, [_fred_raw(("2005-07-07", "2005-07-08", "4.00"))])


def test_fred_value_is_never_available_before_its_period_ends(config: Config) -> None:
    # Live ALFRED VIXCLS: Monday-holiday rows carry the previous Friday's vintage date.
    daily = _fred_raw(
        ("2022-07-01", "2022-07-01", "26.7"),
        ("2022-07-04", "2022-07-01", "27.53"),
        ("2022-07-04", "2022-07-06", "27.60"),
    )
    result = curate_observations(config.observations[DGS10], config, [daily])
    assert result.notes == {"first_vintage": "2022-07-01", "early_lag_days": 0}
    assert _vintages(_period(result.frame, "2022-07-01")) == [
        (date(2022, 7, 1), 26.7, _utc("2022-07-02", "04:00"), False),
    ]
    assert _vintages(_period(result.frame, "2022-07-04")) == [
        (date(2022, 7, 1), 27.53, _utc("2022-07-05", "04:00"), True),
        (date(2022, 7, 6), 27.60, _utc("2022-07-07", "04:00"), False),
    ]

    # Winter: the floor is 00:00 EST, 05:00 UTC (live VIXCLS 2023-01-16, vintage 2023-01-13).
    winter = _fred_raw(("2023-01-13", "2023-01-13", "18.35"), ("2023-01-16", "2023-01-13", "19.0"))
    result = curate_observations(config.observations[DGS10], config, [winter])
    assert _vintages(_period(result.frame, "2023-01-16")) == [
        (date(2023, 1, 13), 19.0, _utc("2023-01-17", "05:00"), True),
    ]

    # Pre-vintage path; live ALFRED UNRATE has an August 1961 vintage dated 1961-08-29.
    monthly = _fred_raw(("1961-08-01", "1961-08-29", "6.9"), ("1961-09-01", "1961-10-05", "6.7"))
    result = curate_observations(config.observations["US.macro.UNRATE"], config, [monthly])
    assert _vintages(_period(result.frame, "1961-08-01")) == [
        (date(1961, 8, 29), 6.9, _utc("1961-09-01", "04:00"), True),
    ]


def test_worldbank_later_absence_does_not_move_first_value(config: Config) -> None:
    # A month that a later file no longer shows says nothing about when it was published.
    parse = get_parser("worldbank")
    early = ParsedRaw(_utc("2024-04-02", "15:00"), "early.xlsx", parse(pink_sheet()))
    later = ParsedRaw(_utc("2024-05-10", "12:00"), "later.xlsx", parse(pink_sheet(MONTHS[:2])))
    result = curate_observations(config.observations[PINK_GOLD], config, [early, later])

    assert _vintages(_period(result.frame, "2024-03-01")) == [
        (date(2024, 4, 3), 2158.37, _utc("2024-04-04", "04:00"), True),
    ]


def test_worldbank_later_withdrawn_value_keeps_release_time(config: Config) -> None:
    parse = get_parser("worldbank")
    first = ParsedRaw(_utc("2024-04-10", "12:00"), "first.xlsx", parse(pink_sheet()))
    withdrawn = parse(pink_sheet((("2024M01", "2034.48", "…"), *MONTHS[1:])))
    later = ParsedRaw(_utc("2024-09-10", "12:00"), "later.xlsx", withdrawn)
    result = curate_observations(
        config.observations["XAG.monthly_context.worldbank"], config, [first, later]
    )

    assert _vintages(_period(result.frame, "2024-01-01")) == [
        (date(2024, 2, 5), 23.08, _utc("2024-02-06", "05:00"), True),
    ]
