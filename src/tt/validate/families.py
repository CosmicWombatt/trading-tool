"""Family settings resolved at comparison time."""

from tt.config import Config, Series
from tt.registry.families import Family


class ComparatorError(ValueError):
    """A claim or its inputs cannot be compared as configured."""


def outcome_series(config: Config, family: Family, claim_type: str) -> Series:
    """Resolve the family's exact outcome series under its configured instrument."""
    if family.claim_type != claim_type:
        raise ComparatorError(f"{family.id}: expected claim type {claim_type!r}")
    instrument = config.instruments.get(family.instrument)
    series_id = family.outcome.get("series")
    series = instrument.series.get(series_id) if instrument and isinstance(series_id, str) else None
    if series is None or series.instrument != family.instrument:
        raise ComparatorError(
            f"{family.id}: outcome.series {series_id!r} is not configured under {family.instrument}"
        )
    if series.type in ("futures", "monthly_context"):
        raise ComparatorError(f"{family.id}: {series.type} series cannot be used for outcomes")
    return series


def draw_count(family: Family) -> int:
    draws = family.comparator.get("draws")
    if type(draws) is not int or draws < 1000:
        raise ComparatorError(f"{family.id}: comparator.draws must be an integer of at least 1000")
    return draws
