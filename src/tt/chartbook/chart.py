"""Build chartbook figures and turn chart selections into scenario anchors."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from math import isfinite
from statistics import mean
from typing import Literal, cast

import plotly.graph_objects as go
import polars as pl

from tt.chartbook.overlays import Overlay
from tt.chartbook.scenarios import Anchor, Scenario, Target

OVERLAY_METHOD_NAMES = {
    "donalt.range_reclaim@1": "range reclaim",
    "camel.cycle_low_window@1": "cycle lows",
    "check.realised_price_filter@1": "cost basis",
}


def _time_band(
    figure: go.Figure,
    start: datetime,
    end: datetime,
    *,
    name: str,
    color: str,
    label: str | None = None,
) -> None:
    figure.add_shape(
        type="rect",
        name=name,
        x0=start,
        x1=end,
        yref="paper",
        y0=0,
        y1=1,
        fillcolor=color,
        layer="below",
        line=dict(color=color, width=1, dash="dot") if label is not None else dict(width=0),
        label=dict(text=label) if label is not None else None,
    )


def _method_trace(
    figure: go.Figure, label: str, x: list[datetime | None], y: list[float | None], mode: str
) -> None:
    # Keep the legend entry when the selected method has no visible items.
    figure.add_trace(
        go.Scatter(
            x=x or [None],
            y=y or [None],
            mode=mode,
            name=label,
            showlegend=True,
            connectgaps=False,
            line_color="#7562a8",
            marker_color="#7562a8",
        )
    )


def _draw_cost_basis(figure: go.Figure, overlay: Overlay, label: str) -> None:
    x: list[datetime | None] = []
    y: list[float | None] = []
    bands: list[tuple[datetime, datetime, bool]] = []
    for point in sorted(overlay.signals, key=lambda point: point.bar_start):
        price = dict(point.levels).get("realised_price")
        if price is None:
            continue
        start, end = point.bar_start, point.bar_end
        if bands and bands[-1][1] != start:
            x.append(None)
            y.append(None)
        x.append(start)
        y.append(price)
        if bands and bands[-1][1:] == (start, point.value):
            bands[-1] = (bands[-1][0], end, point.value)
        else:
            bands.append((start, end, point.value))

    _method_trace(figure, label, x, y, "lines")
    for start, end, above in bands:
        _time_band(
            figure,
            start,
            end,
            name="Above realised price" if above else "Below realised price",
            color="rgba(31, 148, 104, 0.12)" if above else "rgba(206, 74, 63, 0.12)",
        )


def _draw_method(figure: go.Figure, bars: pl.DataFrame, overlay: Overlay, label: str) -> None:
    match overlay.choice.signal:
        case "donalt.range_reclaim@1":
            closes = {} if bars.is_empty() else dict(bars.select("bar_start", "close").iter_rows())
            _method_trace(
                figure,
                label,
                [point.bar_start for point in overlay.signals],
                [closes[point.bar_start] for point in overlay.signals],
                "markers",
            )
            for point in overlay.signals:
                for level, price in point.levels:
                    figure.add_trace(
                        go.Scatter(
                            x=[point.bar_start, point.expiry],
                            y=[price, price],
                            mode="lines",
                            name=level.replace("_", " "),
                            line_color="#7562a8",
                            showlegend=False,
                        )
                    )
        case "camel.cycle_low_window@1":
            _method_trace(
                figure,
                label,
                [low.bar_start for low in overlay.lows],
                [low.price for low in overlay.lows],
                "markers",
            )
            for point in overlay.signals:
                if point.window is not None:
                    _time_band(
                        figure, *point.window, name="Cycle window", color="rgba(117, 98, 168, 0.18)"
                    )
        case "check.realised_price_filter@1":
            _draw_cost_basis(figure, overlay, label)


def _extend_x_range(figure: go.Figure, bars: pl.DataFrame, last: datetime | None) -> None:
    traces = cast(tuple[go.Candlestick | go.Scatter, ...], figure.data)
    coordinates = [
        x for trace in traces if trace.x is not None for x in trace.x if isinstance(x, datetime)
    ]
    coordinates.extend(
        x for shape in figure.layout.shapes for x in (shape.x0, shape.x1) if isinstance(x, datetime)
    )
    if coordinates and (last is None or max(coordinates) > last):
        half_bar = timedelta()
        if not bars.is_empty():
            coordinates.append(bars["bar_end"][-1])
            half_bar = (bars["bar_end"][0] - bars["bar_start"][0]) / 2
        start, end = min(coordinates), max(coordinates)
        padding = max((end - start) * 0.02, half_bar)
        left = start - min(padding, start - datetime.min.replace(tzinfo=UTC))
        right = end + min(padding, datetime.max.replace(tzinfo=UTC) - end)
        figure.update_xaxes(range=[left, right])


def build_figure(
    bars: pl.DataFrame,
    anchors: Sequence[Anchor],
    *,
    snapshot_id: str,
    title: str,
    log_scale: bool,
    as_of: datetime | None = None,
    overlay: Overlay | None = None,
    overlay_label: str | None = None,
) -> go.Figure:
    """Plot the caller's visible bars, anchors, and optional method or replay marker."""
    times = [] if bars.is_empty() else bars["bar_start"].to_list()
    prices = {
        field: bars[field].to_list() if times else [] for field in ("open", "high", "low", "close")
    }
    figure = go.Figure(
        [
            go.Candlestick(x=times, name="price", **prices),
            go.Scatter(
                x=times,
                y=prices["close"],
                name="select-target",
                mode="markers",
                marker_opacity=0,
                hoverinfo="skip",
                showlegend=False,
            ),
        ]
    )
    first = times[0] if times else None
    last = times[-1] if times else None
    for anchor in anchors:
        time_1, time_2 = anchor.time_1, anchor.time_2
        price_1, price_2 = anchor.price_1, anchor.price_2
        match anchor.type:
            case "zone":
                x = [time_1, time_2, time_2, time_1, time_1]
                y = [price_1, price_1, price_2, price_2, price_1]
            case "level":
                x = [time_1 if time_1 is not None else first, last]
                y = [price_1, price_1]
            case "trendline":
                x = [time_1, time_2]
                y = [price_1, price_2]
            case "point":
                x = [time_1]
                y = [price_1]
            case "window":
                if time_1 is not None and time_2 is not None:
                    name = (
                        f"{anchor.anchor_id} · {anchor.label}" if anchor.label else anchor.anchor_id
                    )
                    _time_band(
                        figure,
                        time_1,
                        time_2,
                        name=anchor.anchor_id,
                        color="rgba(33, 126, 172, 0.25)",
                        label=name,
                    )
                continue
        figure.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=anchor.anchor_id,
                mode="markers" if anchor.type == "point" else "lines",
                fill="toself" if anchor.type == "zone" else None,
                text=anchor.label,
                hoverinfo="text",
                showlegend=False,
            )
        )

    chart_title = title
    if overlay is not None:
        choice = overlay.choice
        label = overlay_label or (
            f"{choice.family_id} {choice.variant_id} · "
            f"{OVERLAY_METHOD_NAMES[choice.signal]} · unvalidated"
        )
        _draw_method(figure, bars, overlay, label)
        chart_title = f"{title} · {label}"

    if overlay is not None or any(anchor.type == "window" for anchor in anchors):
        _extend_x_range(figure, bars, last)
    if as_of is not None:
        figure.add_shape(
            type="line", x0=as_of, x1=as_of, yref="paper", y0=0, y1=1, line_dash="dash"
        )
    figure.update_layout(
        title=chart_title,
        yaxis_type="log" if log_scale else "linear",
        xaxis_rangeslider_visible=False,
        dragmode="select",
        uirevision=title,
    )
    figure.add_annotation(
        text=f"snapshot {snapshot_id[:12]}",
        xref="paper",
        yref="paper",
        x=1,
        y=1,
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
    )
    return figure


def build_replay_figure(
    bars: pl.DataFrame, scenario: Scenario, overlay: Overlay | None, *, log_scale: bool
) -> go.Figure:
    return build_figure(
        bars,
        scenario.anchors,
        snapshot_id=scenario.snapshot_id,
        title=f"{scenario.series_id} {scenario.timeframe}",
        log_scale=log_scale,
        as_of=scenario.as_of,
        overlay=overlay,
        overlay_label=OVERLAY_METHOD_NAMES[overlay.choice.signal] if overlay is not None else None,
    )


def _box_time(value: object) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        raise ValueError("Box x coordinates must be datetimes or ISO date strings")
    return value.replace(tzinfo=UTC) if value.utcoffset() is None else value.astimezone(UTC)


def _box_price(value: object, y_log: bool) -> float:
    if not isinstance(value, (int, float, str)):
        raise ValueError("Box y coordinates must be numbers")
    try:
        price = float(value)
        if y_log:
            price = 10**price
    except OverflowError as error:
        raise ValueError("Box price is out of range") from error
    if not isfinite(price):
        raise ValueError("Box prices must be finite")
    return price


def _round_price(price: float) -> float:
    return float(f"{price:.8g}")


def anchor_from_box(
    box: Mapping[str, Sequence[object]],
    kind: Literal["zone", "level", "window"],
    anchor_id: str,
    label: str,
    *,
    y_log: bool,
) -> Anchor:
    """Convert a box to a price drawing or a time window."""
    x, y = box.get("x", ()), box.get("y", ())
    if kind == "window":
        if len(x) < 2:
            raise ValueError("Window requires two x coordinates")
        start, end = sorted((_box_time(x[0]), _box_time(x[1])))
        if start == end:
            raise ValueError("Window requires distinct times")
        return Anchor(anchor_id, kind, label, start, None, end)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("Box selection requires two x and two y coordinates")
    time_1, time_2 = sorted((_box_time(x[0]), _box_time(x[1])))
    low, high = sorted((_box_price(y[0], y_log), _box_price(y[1], y_log)))

    if kind == "level":
        return Anchor(anchor_id, kind, label, time_1, _round_price(mean((low, high))))

    price_1, price_2 = _round_price(low), _round_price(high)
    if time_1 == time_2 or price_1 == price_2:
        raise ValueError("Zone requires distinct times and prices")
    return Anchor(anchor_id, kind, label, time_1, price_1, time_2, price_2)


def parse_targets(
    text: str, anchor_ids: Sequence[str] = (), *, window_ids: Sequence[str] = ()
) -> tuple[Target, ...]:
    """Parse comma-separated targets: positive prices or ids of the scenario's drawings."""
    tokens = [token.strip() for token in text.split(",")]
    if not any(tokens):
        raise ValueError(
            "Enter at least one target: a price such as 20000, or a drawing id such as L1"
        )
    targets = []
    for token in tokens:
        if token in window_ids:
            raise ValueError(f"Target {token!r} is a time window. Use a price or a price drawing.")
        if token in anchor_ids:
            targets.append(Target(anchor_id=token))
            continue
        try:
            price = float(token)
        except ValueError:
            raise ValueError(f"Target {token!r} is not a price or a drawing id") from None
        if not isfinite(price) or price <= 0:
            raise ValueError(f"Target {token!r} must be a positive price")
        targets.append(Target(price=price))
    return tuple(targets)
