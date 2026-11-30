"""Validate curated data and cross-check aligned daily closes."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal

import polars as pl

from tt.config import Config, Curation
from tt.store.curate import BARS_SCHEMA, OBSERVATIONS_SCHEMA

type Severity = Literal["blocking", "warning"]
type CrossCheckStatus = Literal["ok", "fail", "insufficient_overlap"]
type BarException = tuple[datetime, float, float, float]
type SeriesClose = tuple[str, datetime]

BAR_KEY = ["series_id", "timeframe", "bar_start"]
OBSERVATION_KEY = ["series_id", "field", "period_date", "vintage"]
QUALITY_ORDER = ("ok", "single_source", "low", "cross_check_fail")


@dataclass(frozen=True)
class Issue:
    check: str
    severity: Severity
    series_id: str | None
    timeframe: str | None
    bar_start: datetime | None
    detail: str


@dataclass(frozen=True)
class CrossCheck:
    left: str
    right: str
    n_overlap: int
    n_within: int
    share_within: float | None
    status: CrossCheckStatus
    exceptions: list[BarException]


@dataclass(frozen=True)
class QualityReport:
    issues: list[Issue]
    cross_checks: list[CrossCheck]
    bars: pl.DataFrame


def run_observation_checks(
    observations: pl.DataFrame, notes: Mapping[str, Mapping[str, object]]
) -> list[Issue]:
    if observations.schema != OBSERVATIONS_SCHEMA:
        return [
            Issue(
                "schema",
                "blocking",
                None,
                None,
                None,
                f"Unexpected observations schema: {observations.schema}",
            )
        ]

    keys = observations.select(OBSERVATION_KEY)
    issues = [
        Issue(
            "duplicate",
            "blocking",
            series_id,
            None,
            None,
            f"Duplicate observation key for {field}, period {period}, vintage {vintage}",
        )
        for series_id, field, period, vintage in keys.filter(keys.is_duplicated())
        .unique(maintain_order=True)
        .iter_rows()
    ]
    for series_id, series_notes in sorted(notes.items()):
        missing = series_notes.get("missing_fields")
        if isinstance(missing, list) and missing:
            issues.append(
                Issue(
                    "missing_field",
                    "warning",
                    series_id,
                    None,
                    None,
                    f"{len(missing)} missing period/field entries",
                )
            )

    early = observations.filter(pl.col("available_at").dt.date() < pl.col("period_end"))
    issues.extend(
        Issue(
            "available_before_period_end",
            "warning",
            series_id,
            None,
            None,
            f"{field}, period {period}, vintage {vintage} available before period end",
        )
        for series_id, field, period, vintage in early.select(OBSERVATION_KEY).iter_rows()
    )
    return issues


def _bar_issues(bars: pl.DataFrame, as_of: datetime) -> list[Issue]:
    keys = bars.select(BAR_KEY)
    issues = [
        Issue("duplicate", "blocking", series_id, timeframe, start, "Duplicate bar key")
        for series_id, timeframe, start in keys.filter(keys.is_duplicated())
        .unique(maintain_order=True)
        .iter_rows()
    ]
    rules: list[tuple[str, Severity, pl.Expr, str]] = [
        (
            "non_positive_price",
            "blocking",
            pl.any_horizontal(pl.col("open", "high", "low", "close") <= 0),
            "Open, high, low and close must be positive",
        ),
        ("negative_volume", "blocking", pl.col("volume") < 0, "Volume must be non-negative"),
        (
            "bar_after_fetch",
            "blocking",
            pl.col("bar_end") > as_of,
            f"Bar ends after {as_of.isoformat()}",
        ),
        (
            "ohlc",
            "warning",
            (pl.col("high") < pl.max_horizontal("open", "close"))
            | (pl.col("low") > pl.min_horizontal("open", "close")),
            "High is below open or close, or low is above open or close",
        ),
    ]
    for check, severity, condition, detail in rules:
        issues.extend(
            Issue(check, severity, series_id, timeframe, start, detail)
            for series_id, timeframe, start in bars.filter(condition).select(BAR_KEY).iter_rows()
        )
    return issues


def _daily_issues(
    series_id: str, daily: pl.DataFrame, holidays: frozenset[date], jump_pct: float | None
) -> list[Issue]:
    issues: list[Issue] = []
    dates = set(daily["label_date"].to_list())
    first, last = min(dates), max(dates)
    expected = (first + timedelta(days=offset) for offset in range(1, (last - first).days))
    missing = [day.isoformat() for day in expected if day not in dates and day not in holidays]
    if missing:
        issues.append(
            Issue("gap", "warning", series_id, "1d", None, "Missing dates: " + ", ".join(missing))
        )
    if jump_pct is not None:
        previous = pl.col("close").shift()
        jumps = daily.select(
            "bar_start",
            deviation=pl.when(previous > 0).then((pl.col("close") / previous - 1).abs()),
        ).filter(pl.col("deviation") > jump_pct)
        issues.extend(
            Issue("jump", "warning", series_id, "1d", start, f"Close changed by {deviation:.2%}")
            for start, deviation in jumps.iter_rows()
        )
    return issues


def _cross_check(left: str, right: str, aligned: pl.DataFrame, curation: Curation) -> CrossCheck:
    n_overlap = aligned.height
    if not n_overlap or n_overlap < curation.cross_check_min_overlap:
        return CrossCheck(left, right, n_overlap, 0, None, "insufficient_overlap", [])

    tolerance = curation.cross_check_close_pct + 1e-12
    exceptions: list[BarException] = (
        aligned.with_columns(deviation=(pl.col("left_close") / pl.col("right_close") - 1).abs())
        .filter(pl.col("deviation") > tolerance)
        .sort("bar_end")
        .select("bar_end", "left_close", "right_close", "deviation")
        .rows()
    )
    n_within = n_overlap - len(exceptions)
    share = n_within / n_overlap
    status = "ok" if share >= curation.cross_check_min_share else "fail"
    return CrossCheck(left, right, n_overlap, n_within, share, status, exceptions)


def _update_quality(
    indexed: pl.DataFrame,
    daily_by_series: dict[str, pl.DataFrame],
    paired: set[str],
    unverified: set[SeriesClose],
    failed: set[SeriesClose],
) -> pl.DataFrame:
    ranks = [QUALITY_ORDER.index(quality) for quality in indexed["quality"]]
    daily_starts: dict[str, list[datetime]] = {}
    daily_rows: dict[str, list[tuple[int, datetime]]] = {}
    for series_id, daily in daily_by_series.items():
        daily_starts[series_id] = daily["bar_start"].to_list()
        daily_rows[series_id] = daily.select("index", "bar_end").rows()
        for index, end in daily_rows[series_id]:
            key = (series_id, end)
            if key in failed:
                ranks[index] = QUALITY_ORDER.index("cross_check_fail")
            elif series_id not in paired or key in unverified:
                ranks[index] = max(ranks[index], QUALITY_ORDER.index("single_source"))

    aggregates = indexed.filter(pl.col("timeframe").is_in(["1w", "1M"]))
    for index, series_id, start, end in aggregates.select(
        "index", "series_id", "bar_start", "bar_end"
    ).iter_rows():
        if series_id in daily_starts:
            starts = daily_starts[series_id]
            first, stop = bisect_left(starts, start), bisect_left(starts, end)
            for day_index, day_end in daily_rows[series_id][first:stop]:
                if day_end <= end:
                    ranks[index] = max(ranks[index], ranks[day_index])

    quality = pl.Series("quality", [QUALITY_ORDER[rank] for rank in ranks], dtype=pl.String)
    return indexed.with_columns(quality).drop("index")


def run_checks(bars: pl.DataFrame, config: Config, as_of: datetime) -> QualityReport:
    """Check bars using the latest input fetch time and return their updated quality."""
    if bars.schema != BARS_SCHEMA:
        issue = Issue(
            "schema", "blocking", None, None, None, f"Unexpected bars schema: {bars.schema}"
        )
        return QualityReport([issue], [], bars)

    issues = _bar_issues(bars, as_of)
    indexed = bars.with_row_index()
    daily = indexed.filter(pl.col("timeframe") == "1d")
    daily_by_series = {
        group["series_id"][0]: group.sort("bar_start")
        for group in daily.partition_by("series_id", maintain_order=True)
    }
    instrument_by_series = {
        series_id: instrument
        for instrument in config.instruments.values()
        for series_id in instrument.series
    }
    for series_id, group in daily_by_series.items():
        instrument = instrument_by_series.get(series_id)
        if instrument is not None:
            issues.extend(
                _daily_issues(
                    series_id,
                    group,
                    config.calendars[instrument.calendar],
                    config.curation.jump_pct.get(instrument.id),
                )
            )

    cross_checks: list[CrossCheck] = []
    paired: set[str] = set()
    unverified: set[SeriesClose] = set()
    failed: set[SeriesClose] = set()
    empty = daily.clear()
    # Config validates pair compatibility. The UTC bar end enforces close-time alignment.
    for instrument in config.instruments.values():
        for left, right in instrument.cross_check:
            paired.update((left, right))
            left_daily = daily_by_series.get(left, empty)
            right_daily = daily_by_series.get(right, empty)
            # Days before the configured start are not compared and stay single_source.
            since = config.curation.cross_check_start
            in_window = pl.lit(True) if since is None else pl.col("label_date") >= since
            aligned = (
                left_daily.filter(in_window)
                .select("bar_end", left_close="close")
                .join(
                    right_daily.filter(in_window).select("bar_end", right_close="close"),
                    on="bar_end",
                    how="inner",
                )
            )
            result = _cross_check(left, right, aligned, config.curation)
            cross_checks.append(result)
            if result.status != "ok":
                issues.append(
                    Issue(
                        "cross_check",
                        "warning",
                        None,
                        "1d",
                        None,
                        f"{left} / {right}: {result.status} ({result.n_overlap} aligned closes)",
                    )
                )
            verified = set()
            if result.status != "insufficient_overlap":
                verified = set(aligned["bar_end"].to_list())
            for series_id, group in ((left, left_daily), (right, right_daily)):
                unverified.update((series_id, end) for end in set(group["bar_end"]) - verified)
                failed.update((series_id, end) for end, _, _, _ in result.exceptions)

    return QualityReport(
        issues, cross_checks, _update_quality(indexed, daily_by_series, paired, unverified, failed)
    )
