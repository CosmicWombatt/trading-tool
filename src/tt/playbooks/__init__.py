"""Register the built-in playbook signals on import."""

from tt.signals import SIGNALS

from .donalt import range_reclaim

SIGNALS["donalt.range_reclaim@1"] = range_reclaim
