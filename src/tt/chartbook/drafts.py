"""Build editable scenario defaults from a visible signal point."""

from dataclasses import dataclass
from datetime import datetime

from tt.chartbook.overlays import Overlay, SignalPoint
from tt.chartbook.scenarios import Anchor, Invalidation, Target


@dataclass(frozen=True)
class ScenarioDraft:
    method: str
    anchors: tuple[Anchor, ...]
    invalidation: Invalidation | None
    targets: tuple[Target, ...]
    expiry: datetime


def draft_from_signal(overlay: Overlay, point: SignalPoint) -> ScenarioDraft:
    """Build the drawings and rules from one of the overlay's visible points."""
    if point not in overlay.signals:
        raise ValueError("Choose a visible signal to start a scenario")
    method = overlay.choice.signal
    levels = dict(point.levels)
    targets: tuple[Target, ...] = ()
    rule = None
    match method:
        case "donalt.range_reclaim@1":
            anchors = (
                Anchor("L1", "level", "range high", point.bar_start, levels["range_high"]),
                Anchor(
                    "L2", "level", "reclaim week low", point.bar_start, levels["reclaim_bar_low"]
                ),
            )
            rule = Invalidation("low", "below", "1d", anchor_id="L2")
            targets = (Target(anchor_id="L1"),)
        case "camel.cycle_low_window@1":
            if point.window is None:
                raise ValueError("A cycle window signal requires a window")
            start, end = point.window
            anchors = (Anchor("W1", "window", "cycle window", start, None, end),)
            if "cycle_low" in levels:
                anchors += (
                    Anchor("L1", "level", "last cycle low", point.bar_start, levels["cycle_low"]),
                )
                rule = Invalidation("close", "below", "1d", anchor_id="L1")
        case "check.realised_price_filter@1":
            anchors = (
                Anchor("L1", "level", "realised price", point.bar_start, levels["realised_price"]),
            )
            rule = Invalidation("close", "below" if point.value else "above", "1w", anchor_id="L1")
        case _:
            raise ValueError(f"No scenario draft for signal {method!r}")
    return ScenarioDraft(method, anchors, rule, targets, point.expiry)
