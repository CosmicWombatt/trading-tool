"""Register the built-in signals and detectors on import."""

from tt.detect import DETECTORS
from tt.detect.cycle import cycle_low_15d
from tt.signals import SIGNALS

from .camel import cycle_low_window
from .donalt import range_reclaim

DETECTORS["cycle.low_15d@1"] = cycle_low_15d
SIGNALS["camel.cycle_low_window@1"] = cycle_low_window
SIGNALS["donalt.range_reclaim@1"] = range_reclaim
