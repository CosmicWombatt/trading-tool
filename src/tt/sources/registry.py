"""Load source adapters by their configured names."""

from collections.abc import Callable
from datetime import datetime
from importlib import import_module
from typing import Protocol, cast

import polars as pl

from tt.config import Secrets
from tt.sources.base import SourceAdapter
from tt.sources.http import HttpClient


class _AdapterClass(Protocol):
    def __call__(
        self, client: HttpClient, now: Callable[[], datetime], /, *, secrets: Secrets | None = None
    ) -> SourceAdapter: ...

    @staticmethod
    def parse(content: bytes, name: str = "") -> pl.DataFrame: ...


class _AdapterModule(Protocol):
    ADAPTER: _AdapterClass
    MIN_INTERVAL_S: dict[str, float]


def _load_adapter_module(source: str) -> _AdapterModule:
    if not source.isidentifier():
        raise KeyError(source)

    module_name = f"tt.sources.{source}"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        raise KeyError(source) from None

    if not hasattr(module, "ADAPTER"):
        raise KeyError(source)
    return cast(_AdapterModule, module)


def get_adapter(
    source: str, client: HttpClient, now: Callable[[], datetime], secrets: Secrets | None = None
) -> SourceAdapter:
    return _load_adapter_module(source).ADAPTER(client, now, secrets=secrets)


class _Parser(Protocol):
    def __call__(self, content: bytes, name: str = "") -> pl.DataFrame: ...


def get_parser(source: str) -> _Parser:
    return _load_adapter_module(source).ADAPTER.parse


def min_interval_s(source: str) -> dict[str, float]:
    return _load_adapter_module(source).MIN_INTERVAL_S
