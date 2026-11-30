"""Logging settings for the trading tool."""

import logging


def configure() -> None:
    """Suppress HTTP request URLs and low-level network tracing."""
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
