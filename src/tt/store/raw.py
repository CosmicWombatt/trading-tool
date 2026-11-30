"""Publish and enumerate immutable raw downloads."""

import hashlib
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

_FETCH_TIME_FORMAT = "%Y%m%dT%H%M%S%fZ"
_RAW_NAME = re.compile(r"([0-9]{8}T[0-9]{12}Z)\..+")


class RawFileExists(FileExistsError):
    """A raw download already exists at the requested path."""


@dataclass(frozen=True)
class RawFile:
    path: Path
    sha256: str
    bytes: int
    fetched_at: datetime


def _path_component(value: str) -> str:
    if value in ("", ".", "..") or any(char in value for char in ("/", "\\", "\0")):
        raise ValueError("Expected a single nonempty raw path component")
    return value


class RawStore:
    def __init__(self, root: Path) -> None:
        self._root = root / "raw"

    def _directory(self, source: str, series_id: str) -> Path:
        source_dir = self._root / _path_component(source)
        directory = source_dir / _path_component(series_id)
        if any(path.is_symlink() for path in (self._root, source_dir, directory)):
            raise ValueError("Expected raw directories without symbolic links")
        return directory

    def write(
        self, source: str, series_id: str, fetched_at: datetime, content: bytes, ext: str
    ) -> RawFile:
        if fetched_at.utcoffset() is None:
            raise ValueError("fetched_at must be timezone-aware")
        fetched_at = fetched_at.astimezone(UTC)
        directory = self._directory(source, series_id)
        timestamp = f"{fetched_at.year:04d}{fetched_at:%m%dT%H%M%S%fZ}"
        path = directory / f"{timestamp}.{_path_component(ext)}"
        directory.mkdir(parents=True, exist_ok=True)

        with NamedTemporaryFile(
            dir=directory, prefix=".download-", suffix=".tmp", delete_on_close=False
        ) as temporary:
            temporary.write(content)
            temporary.flush()
            # The final link exposes the payload and its read-only mode together.
            os.fchmod(temporary.fileno(), 0o444)
            try:
                os.link(temporary.name, path)
            except FileExistsError as error:
                raise RawFileExists(path) from error

        return RawFile(path, hashlib.sha256(content).hexdigest(), len(content), fetched_at)

    def list_files(self, source: str, series_id: str) -> list[RawFile]:
        files = []
        for path in self._directory(source, series_id).glob("*"):
            match = _RAW_NAME.fullmatch(path.name)
            if match is None or path.is_symlink() or not path.is_file():
                continue
            try:
                fetched_at = datetime.strptime(match[1], _FETCH_TIME_FORMAT).replace(tzinfo=UTC)
            except ValueError:
                continue
            with path.open("rb") as payload:
                sha256 = hashlib.file_digest(payload, "sha256").hexdigest()
                size = os.fstat(payload.fileno()).st_size
            files.append(RawFile(path, sha256, size, fetched_at))
        return sorted(files, key=lambda file: (file.fetched_at, file.path.name))
