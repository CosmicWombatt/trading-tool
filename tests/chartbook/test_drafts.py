from dataclasses import replace

import pytest
from chartbook.test_overlays import (
    CHECK,
    CYCLE,
    RANGE,
    check_inputs,
    choice,
    cycle_bars,
    publish,
    range_bars,
    utc,
)
from chartbook.test_overlays import config as config
from chartbook.test_overlays import repo as repo

from tt.chartbook.drafts import ScenarioDraft, draft_from_signal
from tt.chartbook.overlays import SignalPoint, build_overlay
from tt.chartbook.scenarios import Anchor, Invalidation, Target


def test_range_reclaim_draft(repo, config) -> None:
    start = utc("2021-09-27")
    expiry = utc("2021-10-25")
    point = SignalPoint(
        utc("2021-10-04 00:05"),
        start,
        utc("2021-10-04"),
        True,
        (("range_high", 112), ("reclaim_bar_low", 93)),
        None,
        expiry,
    )
    overlay = build_overlay(
        publish(repo, range_bars()),
        config,
        choice(repo, RANGE),
        point.signal_at,
    )
    assert overlay.signals == (point,)
    assert draft_from_signal(overlay, point) == ScenarioDraft(
        RANGE,
        (
            Anchor("L1", "level", "range high", start, 112),
            Anchor("L2", "level", "reclaim week low", start, 93),
        ),
        Invalidation("low", "below", "1d", anchor_id="L2"),
        (Target(anchor_id="L1"),),
        expiry,
    )


@pytest.mark.parametrize("hidden", [False, True])
def test_cycle_window_draft(repo, config, hidden: bool) -> None:
    start = utc("2025-09-21" if hidden else "2021-01-01")
    access = publish(repo, cycle_bars(start))
    cutoff = utc("2026-01-05 00:05" if hidden else "2021-04-17 00:05")
    overlay = build_overlay(access, config, choice(repo, CYCLE), cutoff)
    (point,) = overlay.signals
    window_start, window_end, expiry = (
        ("2026-01-21", "2026-01-28", "2026-02-12")
        if hidden
        else ("2021-05-03", "2021-05-10", "2021-05-25")
    )
    anchors = (Anchor("W1", "window", "cycle window", utc(window_start), None, utc(window_end)),)
    if not hidden:
        anchors += (Anchor("L1", "level", "last cycle low", utc("2021-04-16"), 100),)
    assert draft_from_signal(overlay, point) == ScenarioDraft(
        CYCLE,
        anchors,
        None if hidden else Invalidation("close", "below", "1d", anchor_id="L1"),
        (),
        utc(expiry),
    )


@pytest.mark.parametrize(("above", "op"), [(True, "below"), (False, "above")])
def test_cost_basis_draft(repo, config, above, op) -> None:
    overlay = build_overlay(
        publish(repo, *check_inputs()), config, choice(repo, CHECK), utc("2021-04-01")
    )
    point = next(point for point in overlay.signals if point.value == above)
    start, price, expiry = (
        ("2021-03-01", 100, "2021-04-05") if above else ("2021-03-15", 104, "2021-04-19")
    )
    assert draft_from_signal(overlay, point) == ScenarioDraft(
        CHECK,
        (Anchor("L1", "level", "realised price", utc(start), price),),
        Invalidation("close", op, "1w", anchor_id="L1"),
        (),
        utc(expiry),
    )


def test_draft_requires_a_visible_point(repo, config) -> None:
    overlay = build_overlay(
        publish(repo, range_bars()), config, choice(repo, RANGE), utc("2021-10-04 00:05")
    )
    (point,) = overlay.signals
    with pytest.raises(ValueError, match="visible"):
        draft_from_signal(overlay, replace(point, levels=(("range_high", 999),)))
