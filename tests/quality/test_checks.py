from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tt.config import Config, load_config
from tt.quality.checks import QualityReport, run_checks, run_observation_checks
from tt.sources.base import DAILY_BARS_SCHEMA, DailyBar
from tt.sources.bitstamp import BitstampAdapter
from tt.sources.coinbase import CoinbaseAdapter
from tt.sources.http import HttpClient
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA, ParsedRaw, curate_bars

REPO = Path(__file__).resolve().parents[2]
LEFT = "BTC.spot.bitstamp"
RIGHT = "BTC.spot.coinbase"
START = datetime(2023, 1, 1, tzinfo=UTC)
AS_OF = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config(REPO)


def _curate(config: Config, series_id: str, raw: ParsedRaw) -> pl.DataFrame:
    instrument = config.instruments["BTC"]
    series = instrument.series[series_id]
    return curate_bars(
        series,
        instrument,
        config.bar_calendar(series.calendar),
        config.curation.bar_delay_minutes[series.source],
        [raw],
    )


def _synthetic(
    config: Config,
    series_id: str,
    *,
    start: datetime = START,
    days: int = 300,
    closes: dict[int, float] | None = None,
    missing: frozenset[datetime] = frozenset(),
) -> pl.DataFrame:
    rows: list[DailyBar] = []
    closes = closes or {}
    for index in range(days):
        bar_start = start + index * DAY
        if bar_start in missing:
            continue
        close = closes.get(index, 100.0)
        rows.append((bar_start, 100.0, max(100.0, close), min(100.0, close), close, 1.0))
    raw = pl.DataFrame(rows, schema=DAILY_BARS_SCHEMA, orient="row")
    return _curate(config, series_id, ParsedRaw(AS_OF, "synthetic.json", raw))


@pytest.fixture(scope="module")
def bars(config: Config) -> pl.DataFrame:
    return pl.concat([_synthetic(config, LEFT), _synthetic(config, RIGHT)])


def _quality(
    report: QualityReport, timeframe: str, *, series_id: str | None = None
) -> pl.DataFrame:
    selected = report.bars.filter(pl.col("timeframe") == timeframe)
    if series_id is not None:
        selected = selected.filter(pl.col("series_id") == series_id)
    return selected


def _pair_warning(report: QualityReport) -> None:
    warnings = [issue for issue in report.issues if issue.check == "cross_check"]
    assert len(warnings) == 1
    assert warnings[0].severity == "warning"
    assert LEFT in warnings[0].detail and RIGHT in warnings[0].detail


def test_equal_closes(config: Config, bars: pl.DataFrame) -> None:
    report = run_checks(bars, config, AS_OF)
    (pair,) = report.cross_checks

    assert (pair.left, pair.right, pair.status) == (LEFT, RIGHT, "ok")
    assert (pair.n_overlap, pair.n_within, pair.share_within) == (300, 300, 1.0)
    assert pair.exceptions == []
    assert _quality(report, "1d")["quality"].to_list() == ["ok"] * 600
    assert report.issues == []


def test_exceptions_flag_both_series_even_when_pair_passes(config: Config) -> None:
    bars = pl.concat(
        [
            _synthetic(config, LEFT),
            _synthetic(config, RIGHT, closes={31: 100.6, 5: 100.6, 6: 100.4}),
        ]
    )
    report = run_checks(bars, config, AS_OF)
    (pair,) = report.cross_checks

    assert pair.status == "ok"
    assert (pair.n_overlap, pair.n_within, pair.share_within) == (300, 298, 298 / 300)
    assert pair.exceptions == [
        (START + days * DAY, 100.0, 100.6, pytest.approx(0.0059642, abs=1e-6)) for days in (6, 32)
    ]
    daily = _quality(report, "1d")
    assert daily.filter(pl.col("quality") == "cross_check_fail").select(
        "series_id", "bar_start"
    ).rows() == [(series_id, START + days * DAY) for series_id in (LEFT, RIGHT) for days in (5, 31)]
    assert daily.filter(pl.col("bar_start") == START + 6 * DAY)["quality"].to_list() == ["ok"] * 2
    for timeframe in ("1w", "1M"):
        containing = _quality(report, timeframe).filter(
            (pl.col("bar_start") <= START + 31 * DAY) & (pl.col("bar_end") > START + 31 * DAY)
        )
        assert containing["quality"].to_list() == ["cross_check_fail"] * 2


def test_pair_below_minimum_share_warns(config: Config) -> None:
    bars = pl.concat(
        [_synthetic(config, LEFT), _synthetic(config, RIGHT, closes=dict.fromkeys(range(4), 100.6))]
    )
    report = run_checks(bars, config, AS_OF)
    (pair,) = report.cross_checks

    assert (pair.n_overlap, pair.n_within, pair.share_within) == (300, 296, 296 / 300)
    assert pair.status == "fail"
    _pair_warning(report)


def test_tolerance_includes_float_rounding_at_boundary(config: Config) -> None:
    bars = pl.concat([_synthetic(config, LEFT, closes={5: 100.5}), _synthetic(config, RIGHT)])
    (pair,) = run_checks(bars, config, AS_OF).cross_checks

    assert pair.n_within == 300
    assert pair.exceptions == []


def test_insufficient_overlap(config: Config) -> None:
    bars = pl.concat([_synthetic(config, series_id, days=249) for series_id in (LEFT, RIGHT)])
    report = run_checks(bars, config, AS_OF)
    (pair,) = report.cross_checks

    assert (pair.n_overlap, pair.status, pair.share_within) == (249, "insufficient_overlap", None)
    assert _quality(report, "1d")["quality"].to_list() == ["single_source"] * 498
    _pair_warning(report)


def test_unmatched_history_and_its_month_are_single_source(config: Config) -> None:
    december = datetime(2022, 12, 1, tzinfo=UTC)
    bars = pl.concat(
        [_synthetic(config, LEFT, start=december, days=331), _synthetic(config, RIGHT)]
    )
    report = run_checks(bars, config, AS_OF)
    daily = _quality(report, "1d")
    monthly = _quality(report, "1M", series_id=LEFT)

    assert daily.filter(pl.col("bar_start") < START)["quality"].to_list() == ["single_source"] * 31
    assert daily.filter(pl.col("bar_start") >= START)["quality"].to_list() == ["ok"] * 600
    assert monthly.filter(pl.col("bar_start") == december)["quality"].item() == "single_source"
    assert monthly.filter(pl.col("bar_start") == START)["quality"].item() == "ok"


def test_real_fixtures_preserve_low_week(config: Config) -> None:
    fixture_dir = REPO / "tests" / "fixtures" / "sources"
    frames = []
    for series_id, adapter_type in ((LEFT, BitstampAdapter), (RIGHT, CoinbaseAdapter)):
        adapter = adapter_type(Mock(spec=HttpClient), lambda: AS_OF)
        path = fixture_dir / f"{adapter.name}_2024-03-01_14d.json"
        raw = ParsedRaw(AS_OF, path.name, adapter.parse(path.read_bytes()))
        frames.append(_curate(config, series_id, raw))

    report = run_checks(pl.concat(frames), config, AS_OF)
    (pair,) = report.cross_checks
    assert (pair.status, pair.n_overlap) == ("insufficient_overlap", 14)
    partial_week = (pl.col("timeframe") == "1w") & (
        pl.col("bar_start") == datetime(2024, 2, 26, tzinfo=UTC)
    )
    assert report.bars.filter(partial_week)["quality"].to_list() == ["low"] * 2
    other = report.bars.filter(~partial_week)
    assert other["quality"].to_list() == ["single_source"] * other.height


@pytest.mark.parametrize(
    ("check", "corrupt"),
    [
        ("duplicate", lambda bars: pl.concat([bars, bars.head(1)])),
        ("non_positive_price", lambda bars: _change_first(bars, "close", 0.0)),
        ("negative_volume", lambda bars: _change_first(bars, "volume", -1.0)),
        ("bar_after_fetch", lambda bars: _change_first(bars, "bar_end", AS_OF + DAY)),
        ("schema", lambda bars: bars.drop("quality")),
    ],
)
def test_blocking_check(
    config: Config, bars: pl.DataFrame, check: str, corrupt: Callable[[pl.DataFrame], pl.DataFrame]
) -> None:
    invalid = corrupt(bars)
    report = run_checks(invalid, config, AS_OF)
    (issue,) = [issue for issue in report.issues if issue.severity == "blocking"]
    assert issue.check == check
    if check == "schema":
        assert report.issues == [issue]
        assert report.cross_checks == []
        assert_frame_equal(report.bars, invalid, check_exact=True)


def _change_first(bars: pl.DataFrame, column: str, value: float | datetime) -> pl.DataFrame:
    return bars.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.lit(value))
        .otherwise(pl.col(column))
        .alias(column)
    )


def test_gap_excludes_configured_holiday(config: Config) -> None:
    missing = datetime(2023, 3, 15, tzinfo=UTC)
    bars = pl.concat(
        [_synthetic(config, LEFT, missing=frozenset({missing})), _synthetic(config, RIGHT)]
    )
    report = run_checks(bars, config, AS_OF)
    (gap,) = [issue for issue in report.issues if issue.check == "gap"]
    assert (gap.series_id, gap.timeframe, gap.severity) == (LEFT, "1d", "warning")
    assert "2023-03-15" in gap.detail

    calendar = config.instruments["BTC"].calendar
    with_holiday = replace(
        config,
        calendars={**config.calendars, calendar: config.calendars[calendar] | {date(2023, 3, 15)}},
    )
    report = run_checks(bars, with_holiday, AS_OF)
    assert all(issue.check != "gap" for issue in report.issues)


def test_gap_uses_series_calendar_weekdays(config: Config) -> None:
    btc = config.instruments["BTC"]
    series = replace(btc.series[LEFT], calendar="nyse")
    config = replace(
        config,
        instruments={"BTC": replace(btc, series={LEFT: series}, cross_check=())},
        calendars={**config.calendars, "nyse": frozenset({date(2024, 3, 29)})},
    )
    fetched_at = datetime(2024, 4, 10, tzinfo=UTC)
    stamps = [datetime(2024, 3, day, 13, 30, tzinfo=UTC) for day in range(25, 29)]
    stamps.append(datetime(2024, 4, 1, 13, 30, tzinfo=UTC))
    prices = [
        (201.19000244140625, 201.9499969482422, 200.97000122070312, 200.99000549316406, 4034800),
        (202.64999389648438, 202.75999450683594, 201.07000732421875, 201.63999938964844, 5752700),
        (202.32000732421875, 203.22000122070312, 202.32000732421875, 203.10000610351562, 6041000),
        (204.5399932861328, 206.0500030517578, 203.8699951171875, 205.72000122070312, 9194500),
        (208.67999267578125, 208.72999572753906, 206.2899932861328, 207.82000732421875, 13677100),
    ]
    bars = pl.DataFrame(
        [
            (
                LEFT,
                "1d",
                stamp,
                stamp + timedelta(hours=6, minutes=30),
                stamp.date(),
                *ohlcv,
                stamp + timedelta(hours=7),
                "ok",
            )
            for stamp, ohlcv in zip(stamps, prices, strict=True)
        ],
        schema=BARS_SCHEMA,
        orient="row",
    )

    assert [
        issue for issue in run_checks(bars, config, fetched_at).issues if issue.check == "gap"
    ] == []
    missing = bars.filter(pl.col("label_date") != date(2024, 3, 27))
    (gap,) = [
        issue for issue in run_checks(missing, config, fetched_at).issues if issue.check == "gap"
    ]
    assert gap.detail == "Missing dates: 2024-03-27"


def test_inconsistent_ohlc_warns(config: Config, bars: pl.DataFrame) -> None:
    invalid = _change_first(_change_first(bars, "high", 99.0), "low", 101.0)
    report = run_checks(invalid, config, AS_OF)
    (issue,) = report.issues

    assert (issue.check, issue.severity) == ("ohlc", "warning")
    assert (issue.series_id, issue.timeframe, issue.bar_start) == (LEFT, "1d", START)


def test_unpaired_series_is_single_source(config: Config, bars: pl.DataFrame) -> None:
    btc = replace(config.instruments["BTC"], cross_check=())
    report = run_checks(bars, replace(config, instruments={"BTC": btc}), AS_OF)

    assert report.cross_checks == []
    assert _quality(report, "1d")["quality"].to_list() == ["single_source"] * 600


@pytest.mark.parametrize(("close", "jump_indices"), [(134.0, [5, 6]), (124.0, []), (130.0, [5])])
def test_daily_jumps(config: Config, close: float, jump_indices: list[int]) -> None:
    bars = pl.concat([_synthetic(config, LEFT, closes={5: close}), _synthetic(config, RIGHT)])
    report = run_checks(bars, config, AS_OF)
    jumps = [issue for issue in report.issues if issue.check == "jump"]

    assert [issue.bar_start for issue in jumps] == [START + index * DAY for index in jump_indices]
    assert all(
        (issue.series_id, issue.timeframe, issue.severity) == (LEFT, "1d", "warning")
        for issue in jumps
    )


def test_checks_are_pure(config: Config) -> None:
    bars = pl.concat([_synthetic(config, LEFT, closes={5: 100.6}), _synthetic(config, RIGHT)])
    before = bars.clone()

    first = run_checks(bars, config, AS_OF)
    second = run_checks(bars, config, AS_OF)

    assert first.issues == second.issues
    assert first.cross_checks == second.cross_checks
    assert_frame_equal(first.bars, second.bars, check_exact=True)
    assert_frame_equal(bars, before, check_exact=True)
    assert_frame_equal(first.bars.drop("quality"), before.drop("quality"), check_exact=True)
    assert not first.bars["quality"].equals(before["quality"])


def test_cross_check_start_excludes_earlier_days(config: Config) -> None:
    # Closes differ by 10% in early January; comparison starts on 2023-03-01.
    closes = {index: 110.0 for index in range(4)}
    bars = pl.concat(
        [
            _synthetic(config, LEFT, days=400, closes=closes),
            _synthetic(config, RIGHT, days=400),
        ]
    )
    curation = replace(config.curation, cross_check_start=date(2023, 3, 1))
    report = run_checks(bars, replace(config, curation=curation), AS_OF)
    (pair,) = report.cross_checks
    daily = _quality(report, "1d")
    monthly = _quality(report, "1M", series_id=LEFT)
    march = datetime(2023, 3, 1, tzinfo=UTC)

    assert (pair.status, pair.n_overlap, pair.n_within, pair.exceptions) == ("ok", 341, 341, [])
    assert daily.filter(pl.col("bar_start") < march)["quality"].unique().to_list() == [
        "single_source"
    ]
    assert daily.filter(pl.col("bar_start") < march).height == 2 * 59
    assert daily.filter(pl.col("bar_start") >= march)["quality"].unique().to_list() == ["ok"]
    assert monthly.filter(pl.col("bar_start") == START)["quality"].item() == "single_source"


@pytest.fixture
def observation() -> pl.DataFrame:
    return pl.DataFrame(
        [
            (
                "US.macro.CPIAUCSL",
                "value",
                date(2025, 9, 1),
                date(2025, 9, 30),
                date(2025, 10, 24),
                324.368,
                datetime(2025, 10, 25, 4, tzinfo=UTC),
                False,
                "ok",
            )
        ],
        schema=OBSERVATIONS_SCHEMA,
        orient="row",
    )


def test_observation_schema_and_duplicate_are_blocking(observation: pl.DataFrame) -> None:
    (schema,) = run_observation_checks(observation.drop("quality"), {})
    duplicate = observation.with_columns(value=pl.lit(300.0))
    (issue,) = run_observation_checks(pl.concat([observation, duplicate]), {})

    assert (schema.check, schema.severity) == ("schema", "blocking")
    assert (issue.check, issue.severity, issue.series_id) == (
        "duplicate",
        "blocking",
        "US.macro.CPIAUCSL",
    )
    revision = observation.with_columns(vintage=pl.lit(date(2026, 2, 13)))
    assert run_observation_checks(pl.concat([observation, revision]), {}) == []


@pytest.mark.parametrize(("day", "warns"), [(29, True), (30, False)])
def test_observation_availability_check_uses_utc_date(
    observation: pl.DataFrame, day: int, warns: bool
) -> None:
    rows = observation.with_columns(available_at=pl.lit(datetime(2025, 9, day, 1, tzinfo=UTC)))
    issues = run_observation_checks(rows, {})

    assert [(issue.check, issue.severity, issue.series_id) for issue in issues] == (
        [("available_before_period_end", "warning", "US.macro.CPIAUCSL")] if warns else []
    )
