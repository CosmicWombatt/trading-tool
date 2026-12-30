"""Versioned detectors for turns used by timing-window families."""

from collections.abc import Callable

import polars as pl

from tt.registry.families import Family

# Arguments are bars and direction ("low" or "high"). The result has bar_end and confirmed_at.
type Detector = Callable[[pl.DataFrame, str], pl.DataFrame]

DETECTORS: dict[str, Detector] = {}


class DetectorError(ValueError):
    """A family's outcome detector could not be resolved."""


def detector_for(family: Family) -> Detector:
    """Resolve the versioned detector named by a family's outcome."""
    name = family.outcome.get("detector")
    if not isinstance(name, str) or not name:
        raise DetectorError(f"{family.id}: outcome.detector must be a name@version")
    detector = DETECTORS.get(name)
    if detector is None:
        raise DetectorError(f"{family.id}: outcome.detector names unknown detector {name!r}")
    return detector
