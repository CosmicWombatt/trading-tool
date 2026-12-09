"""Build chartbook figures and turn chart selections into scenario anchors."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from math import isfinite
from statistics import mean
from typing import Literal

import plotly.graph_objects as go
import polars as pl

from tt.chartbook.scenarios import Anchor, Target


def build_figure(
    bars: pl.DataFrame,
    anchors: Sequence[Anchor],
    *,
    snapshot_id: str,
    title: str,
    log_scale: bool,
    as_of: datetime | None = None,
) -> go.Figure:
    """Plot the caller's visible bars, saved anchors, and optional replay marker."""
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

    if as_of is not None:
        figure.add_shape(
            type="line", x0=as_of, x1=as_of, yref="paper", y0=0, y1=1, line_dash="dash"
        )
    figure.update_layout(
        title=title,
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
    kind: Literal["zone", "level"],
    anchor_id: str,
    label: str,
    *,
    y_log: bool,
) -> Anchor:
    """Convert the first two box coordinates on each axis to a zone or level."""
    x, y = box.get("x", ()), box.get("y", ())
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


def parse_targets(text: str, anchor_ids: Sequence[str] = ()) -> tuple[Target, ...]:
    """Parse comma-separated targets: positive prices or ids of the scenario's drawings."""
    tokens = [token.strip() for token in text.split(",")]
    if not any(tokens):
        raise ValueError(
            "Enter at least one target: a price such as 20000, or a drawing id such as L1"
        )
    targets = []
    for token in tokens:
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
