from datetime import UTC, datetime, timedelta, timezone

import polars as pl
import pytest

from tt.chartbook.chart import anchor_from_box, build_figure, parse_targets
from tt.chartbook.overlays import CycleLow, Overlay, OverlayChoice, SignalPoint
from tt.chartbook.scenarios import Anchor, Target
from tt.store.curate import BARS_SCHEMA

FIRST = datetime(2021, 5, 3, tzinfo=UTC)
SECOND = datetime(2021, 5, 10, tzinfo=UTC)
LAST = datetime(2021, 5, 17, tzinfo=UTC)
AS_OF = datetime(2021, 5, 24, 0, 5, tzinfo=UTC)
SNAPSHOT_ID = "0123456789abcdef"
TITLE = "Bitcoin weekly"
ZONE = Anchor("Z1", "zone", "Support", FIRST, 95.0, SECOND, 105.0)
LEVEL = Anchor("L1", "level", "Resistance", None, 120.0)


@pytest.fixture
def weekly() -> pl.DataFrame:
    rows = []
    for start, close in zip((FIRST, SECOND, LAST), (100.0, 110.0, 121.0), strict=True):
        end = start + timedelta(weeks=1)
        rows.append(
            {
                "series_id": "BTC.spot.bitstamp",
                "timeframe": "1w",
                "bar_start": start,
                "bar_end": end,
                "label_date": (end - timedelta(days=1)).date(),
                "open": close - 1,
                "high": close + 2,
                "low": close - 2,
                "close": close,
                "volume": 10.0,
                "available_at": end + timedelta(minutes=5),
                "quality": "ok",
            }
        )
    return pl.DataFrame(rows, schema=BARS_SCHEMA)


def test_build_log_figure(weekly: pl.DataFrame) -> None:
    figure = build_figure(
        weekly, [ZONE, LEVEL], snapshot_id=SNAPSHOT_ID, title=TITLE, log_scale=True, as_of=AS_OF
    )

    traces = figure.to_dict()["data"]
    assert [trace["name"] for trace in traces] == ["price", "select-target", "Z1", "L1"]
    candle, selection, zone, level = traces
    assert candle["type"] == "candlestick"
    assert candle["x"] == [FIRST, SECOND, LAST]
    for field in ("open", "high", "low", "close"):
        assert candle[field] == weekly[field].to_list()
    assert selection["x"] == [FIRST, SECOND, LAST]
    assert selection["y"] == [100.0, 110.0, 121.0]
    assert selection["mode"] == "markers"
    assert selection["marker"]["opacity"] == 0
    assert selection["hoverinfo"] == "skip"
    assert selection["showlegend"] is False
    assert zone["fill"] == "toself"
    assert zone["x"] == [FIRST, SECOND, SECOND, FIRST, FIRST]
    assert zone["y"] == [95, 95, 105, 105, 95]
    assert level["x"] == [FIRST, LAST]
    assert level["y"] == [120, 120]
    assert zone["showlegend"] is level["showlegend"] is False
    assert zone["text"] == ZONE.label
    assert level["text"] == LEVEL.label

    layout = figure.layout
    assert layout.yaxis.type == "log"
    assert layout.xaxis.rangeslider.visible is False
    assert layout.dragmode == "select"
    assert layout.uirevision == TITLE
    (shape,) = layout.shapes
    assert shape.x0 == shape.x1 == AS_OF
    assert (shape.yref, shape.y0, shape.y1) == ("paper", 0, 1)
    assert shape.line.dash == "dash"
    (annotation,) = layout.annotations
    assert annotation.text == "snapshot 0123456789ab"
    assert annotation.xref == annotation.yref == "paper"
    assert (annotation.x, annotation.y) == (1, 1)
    assert (annotation.xanchor, annotation.yanchor) == ("right", "bottom")


def test_build_linear_figure_without_as_of(weekly: pl.DataFrame) -> None:
    figure = build_figure(
        weekly, [ZONE, LEVEL], snapshot_id=SNAPSHOT_ID, title=TITLE, log_scale=False
    )

    assert figure.layout.yaxis.type == "linear"
    assert not figure.layout.shapes


def test_build_empty_figure() -> None:
    figure = build_figure(
        pl.DataFrame(), [ZONE, LEVEL], snapshot_id=SNAPSHOT_ID, title=TITLE, log_scale=False
    )

    traces = figure.to_dict()["data"]
    assert not traces[0]["x"]
    assert [trace["name"] for trace in traces] == ["price", "select-target", "Z1", "L1"]


def test_build_figure_with_other_anchor_types(weekly: pl.DataFrame) -> None:
    anchors = [
        Anchor("T1", "trendline", "Trend", FIRST, 100, SECOND, 110),
        Anchor("P1", "point", "Peak", SECOND, 105),
        Anchor("W1", "window", "Window", FIRST, None, SECOND),
        Anchor("L2", "level", "Dated level", SECOND, 115),
    ]
    figure = build_figure(weekly, anchors, snapshot_id=SNAPSHOT_ID, title=TITLE, log_scale=False)

    trend, point, level = figure.to_dict()["data"][2:]
    assert trend["name"] == "T1"
    assert trend["mode"] == "lines"
    assert trend["x"] == [FIRST, SECOND]
    assert trend["y"] == [100, 110]
    assert point["name"] == "P1"
    assert point["mode"] == "markers"
    assert point["x"] == [SECOND]
    assert point["y"] == [105]
    assert level["name"] == "L2"
    assert level["x"] == [SECOND, LAST]
    assert level["y"] == [115, 115]
    (window,) = figure.layout.shapes
    assert (window.name, window.x0, window.x1) == ("W1", FIRST, SECOND)
    assert (window.yref, window.y0, window.y1) == ("paper", 0, 1)


@pytest.mark.parametrize("x", [[FIRST, SECOND], [SECOND, FIRST]])
def test_window_from_box_uses_times_only(x: list[datetime]) -> None:
    assert anchor_from_box({"x": x}, "window", "W1", "Window", y_log=True) == Anchor(
        "W1", "window", "Window", FIRST, None, SECOND
    )


def test_zero_width_window_from_box_is_refused() -> None:
    with pytest.raises(ValueError, match="Window requires distinct times"):
        anchor_from_box({"x": [FIRST, FIRST], "y": [95, 105]}, "window", "W1", "", y_log=False)


@pytest.mark.parametrize("verdict", ["unvalidated", "supported (dev)"])
def test_range_reclaim_overlay(weekly: pl.DataFrame, verdict: str) -> None:
    expiry = LAST + timedelta(weeks=3)
    choice = OverlayChoice("F0003", "v1", "donalt.range_reclaim@1", {}, "", "1w", 3, None)
    point = SignalPoint(
        AS_OF,
        LAST,
        LAST + timedelta(weeks=1),
        True,
        (("range_high", 130), ("reclaim_bar_low", 119)),
        None,
        expiry,
    )
    overlay = Overlay(choice, (point,), ())
    label = f"F0003 v1 · range reclaim · {verdict}"

    def build():
        return build_figure(
            weekly,
            [],
            snapshot_id=SNAPSHOT_ID,
            title=TITLE,
            log_scale=False,
            overlay=overlay,
            overlay_label=label,
        )

    figure = build()
    marker, high, low = figure.to_dict()["data"][2:]
    assert (marker["mode"], marker["x"], marker["y"]) == ("markers", [LAST], [121])
    assert marker["name"] == label and marker["showlegend"]
    assert label in figure.layout.title.text
    assert (high["mode"], high["x"], high["y"]) == ("lines", [LAST, expiry], [130, 130])
    assert (low["mode"], low["x"], low["y"]) == ("lines", [LAST, expiry], [119, 119])
    start, end = figure.layout.xaxis.range
    assert start <= FIRST < LAST < expiry <= end
    assert figure.to_json() == build().to_json()


def test_cycle_overlay_and_owner_window(weekly: pl.DataFrame) -> None:
    choice = OverlayChoice("F0002", "v1", "camel.cycle_low_window@1", {}, "", "1d", None, 15)
    method_end = LAST + timedelta(weeks=2)
    owner_end = method_end + timedelta(days=5)
    low = CycleLow(FIRST, SECOND, 98, AS_OF, LAST)
    point = SignalPoint(AS_OF, LAST, AS_OF, True, (), (LAST, method_end), owner_end)
    overlay = Overlay(choice, (point,), (low,))
    window = Anchor("W1", "window", "Owner window", SECOND, None, owner_end)
    figure = build_figure(
        weekly,
        [window],
        snapshot_id=SNAPSHOT_ID,
        title=TITLE,
        log_scale=True,
        overlay=overlay,
        overlay_label="F0002 v1 · cycle lows · unvalidated",
    )

    (marker,) = figure.to_dict()["data"][2:]
    assert (marker["mode"], marker["x"], marker["y"]) == ("markers", [FIRST], [98])
    owner, method = figure.layout.shapes
    assert (owner.x0, owner.x1, owner.yref, owner.y0, owner.y1) == (
        SECOND,
        owner_end,
        "paper",
        0,
        1,
    )
    assert (method.x0, method.x1, method.yref, method.y0, method.y1) == (
        LAST,
        method_end,
        "paper",
        0,
        1,
    )
    assert owner.fillcolor != method.fillcolor
    assert figure.layout.xaxis.range[1] >= owner_end


def test_cost_basis_line_and_merged_bands_with_gap(weekly: pl.DataFrame) -> None:
    week = timedelta(weeks=1)
    bars = pl.concat([weekly, weekly.with_columns(pl.col("bar_start", "bar_end") + 3 * week)])
    choice = OverlayChoice("F0001", "v1", "check.realised_price_filter@1", {}, "", "1w", 4, None)
    points = tuple(
        SignalPoint(
            start + week + timedelta(minutes=5),
            start,
            start + week,
            above,
            (("realised_price", price),),
            None,
            start + 5 * week,
        )
        for start, above, price in (
            (FIRST, True, 90),
            (SECOND, True, 95),
            (FIRST + 3 * week, True, 98),
            (FIRST + 4 * week, False, 120),
            (FIRST + 5 * week, False, 125),
        )
    )
    figure = build_figure(
        bars,
        [],
        snapshot_id=SNAPSHOT_ID,
        title=TITLE,
        log_scale=False,
        overlay=Overlay(choice, points, ()),
        overlay_label="F0001 v1 · cost basis · unvalidated",
    )

    (line,) = figure.to_dict()["data"][2:]
    assert line["mode"] == "lines"
    assert line["connectgaps"] is False
    assert line["x"] == [FIRST, SECOND, None, FIRST + 3 * week, FIRST + 4 * week, FIRST + 5 * week]
    assert line["y"] == [90, 95, None, 98, 120, 125]
    above, after_gap, below = figure.layout.shapes
    assert [(band.x0, band.x1, band.yref, band.y0, band.y1) for band in figure.layout.shapes] == [
        (FIRST, LAST, "paper", 0, 1),
        (FIRST + 3 * week, FIRST + 4 * week, "paper", 0, 1),
        (FIRST + 4 * week, FIRST + 6 * week, "paper", 0, 1),
    ]
    assert above.fillcolor == after_gap.fillcolor != below.fillcolor


def test_zone_from_box_sorts_times_and_prices() -> None:
    box = {"x": ["2021-05-17", "2021-05-03 12:00:00"], "y": [105.0, 95.0]}

    assert anchor_from_box(box, "zone", "Z1", "box", y_log=False) == Anchor(
        "Z1", "zone", "box", datetime(2021, 5, 3, 12, tzinfo=UTC), 95.0, LAST, 105.0
    )


def test_log_box_zone_and_level() -> None:
    box = {"x": [FIRST, SECOND], "y": [2.0, 3.0]}

    assert anchor_from_box(box, "zone", "Z1", "box", y_log=True) == Anchor(
        "Z1", "zone", "box", FIRST, 100.0, SECOND, 1000.0
    )
    assert anchor_from_box(box, "level", "L1", "box", y_log=True) == Anchor(
        "L1", "level", "box", FIRST, 550.0
    )


def test_linear_box_level() -> None:
    box = {"x": [LAST, FIRST], "y": [95.0, 105.0]}

    assert anchor_from_box(box, "level", "L1", "box", y_log=False) == Anchor(
        "L1", "level", "box", FIRST, 100.0
    )


def test_box_rounds_prices_and_normalizes_times_to_utc() -> None:
    offset = timezone(timedelta(hours=10))
    box = {
        "x": [datetime(2021, 5, 3, 10, tzinfo=offset), "2021-05-10 00:00:00.789"],
        "y": [1.0 / 3.0, 2.0],
    }

    assert anchor_from_box(box, "zone", "Z1", "box", y_log=False) == Anchor(
        "Z1", "zone", "box", FIRST, 0.33333333, SECOND + timedelta(milliseconds=789), 2.0
    )


@pytest.mark.parametrize(
    "box",
    [
        {"x": [FIRST, SECOND]},
        {"y": [95.0, 105.0]},
        {"x": [FIRST], "y": [95.0, 105.0]},
        {"x": [FIRST, SECOND], "y": [95.0]},
        {"x": [FIRST, SECOND], "y": [100.0, 100.0]},
        {"x": [FIRST, SECOND], "y": [100.0, 100.0000001]},
        {"x": [FIRST, FIRST], "y": [95.0, 105.0]},
    ],
)
def test_invalid_zone_box(box: dict[str, list[object]]) -> None:
    with pytest.raises(ValueError):
        anchor_from_box(box, "zone", "Z1", "box", y_log=False)


def test_parse_targets() -> None:
    assert parse_targets("50000, 52000.5") == (Target(price=50000.0), Target(price=52000.5))


def test_parse_targets_with_drawings() -> None:
    assert parse_targets("L1, 50000 ,Z2", anchor_ids=("Z2", "L1")) == (
        Target(anchor_id="L1"),
        Target(price=50000.0),
        Target(anchor_id="Z2"),
    )


@pytest.mark.parametrize("text", ["", "   ", " , "])
def test_empty_targets_say_so(text: str) -> None:
    with pytest.raises(ValueError, match="Enter at least one target"):
        parse_targets(text)


@pytest.mark.parametrize("text", ["abc", "L3", "-5", "0", "50000,", "nan", "inf"])
def test_invalid_targets(text: str) -> None:
    with pytest.raises(ValueError, match="Target"):
        parse_targets(text, anchor_ids=("L1",))
