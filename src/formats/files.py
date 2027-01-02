"""Stage asset exports and restore previous files if replacement fails."""

from __future__ import annotations
from pathlib import Path
from typing import Iterable, Tuple, Union
import os
import shutil
import tempfile
from ..errors import UgxError

__all__ = ('ExportSpool', 'LastPayloadCache', 'write_ugx_export_files')


_BLOCK_SIZE = 1024 * 1024


class LastPayloadCache(dict):
    """Reuse adjacent variants without pinning every source in the batch."""

    def __setitem__(self, key, value):
        self.clear()
        super().__setitem__(key, value)


def _copy_payload(payload, handle):
    if isinstance(payload, Path):
        with payload.open('rb') as source:
            shutil.copyfileobj(source, handle, _BLOCK_SIZE)
    else:
        handle.write(payload)


def file_matches_payload(path, payload):
    try:
        handle = open(path, 'rb')
    except FileNotFoundError:
        return False
    with handle:
        size = os.fstat(handle.fileno()).st_size
        if isinstance(payload, Path):
            with payload.open('rb') as source:
                if size != os.fstat(source.fileno()).st_size:
                    return False
                return all(handle.read(_BLOCK_SIZE) == block
                           for block in iter(lambda: source.read(_BLOCK_SIZE), b''))
        if size != len(payload):
            return False
        view = memoryview(payload)
        for offset in range(0, size, _BLOCK_SIZE):
            chunk = view[offset:offset + _BLOCK_SIZE]
            if handle.read(len(chunk)) != chunk:
                return False
        return True


def _same_payload(left, right):
    if isinstance(left, Path):
        return file_matches_payload(left, right)
    if isinstance(right, Path):
        return file_matches_payload(right, left)
    return left == right


class ExportSpool:
    """Hold small dependencies in memory and spill larger batches until commit."""

    def __init__(self, budget=4 * _BLOCK_SIZE):
        self._remaining = budget
        self._directory = None
        self._variants = {}
        self._next_file = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._variants.clear()
        if self._directory is not None:
            self._directory.cleanup()

    def keep(self, payload):
        # Variant groups need identical bytes to share a key even across the
        # spill threshold. Hashes only narrow the search; compare exact bytes.
        payload = bytes(payload)
        key = (len(payload), hash(payload))
        variants = self._variants.setdefault(key, [])
        for previous in variants:
            if _same_payload(previous, payload):
                return previous
        if len(payload) <= self._remaining:
            self._remaining -= len(payload)
            stored = payload
        else:
            if self._directory is None:
                self._directory = tempfile.TemporaryDirectory(prefix='anders-export-')
            stored = Path(self._directory.name) / str(self._next_file)
            self._next_file += 1
            stored.write_bytes(payload)
        variants.append(stored)
        return stored


def write_ugx_export_files(outputs: Iterable[Tuple[str, Union[bytes, Path]]], *, verify_staged=False):
    destinations = {}
    for path, payload in outputs:
        path = os.path.abspath(path)
        key = os.path.normcase(path).casefold()
        previous = destinations.get(key)
        if previous is not None and not _same_payload(previous[1], payload):
            raise UgxError(f'Export contains different data for {path}. Give these resources separate paths.')
        if previous is None:
            destinations[key] = (path, payload)
    staged = []
    replaced = []
    retain_backups = False
    try:
        for path, payload in destinations.values():
            if file_matches_payload(path, payload):
                continue
            directory = os.path.dirname(path)
            os.makedirs(directory, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".ugx-export-", dir=directory)
            staged.append([path, temporary, None])
            with os.fdopen(fd, "wb") as handle:
                _copy_payload(payload, handle)
            if verify_staged and not file_matches_payload(temporary, payload):
                raise UgxError(f'Export verification failed before replacing {path}.')
            if os.path.isfile(path):
                fd, backup = tempfile.mkstemp(prefix=".ugx-backup-", dir=directory)
                os.close(fd)
                staged[-1][2] = backup
                os.remove(backup)
                try:
                    # Both names share the old bytes until the export commits.
                    os.link(path, backup)
                except OSError:
                    shutil.copy2(path, backup)
                shutil.copymode(path, temporary)
        # Stage every file before replacing any member of the export.
        for item in staged:
            os.replace(item[1], item[0])
            replaced.append(item)
    except Exception as exc:
        failures = []
        for path, _, backup in reversed(replaced):
            try:
                if backup is None:
                    os.remove(path)
                else:
                    os.replace(backup, path)
            except OSError as restore_error:
                failures.append(f"{path}: {restore_error}; backup: {backup or '<new file>'}")
        if failures:
            retain_backups = True
            raise UgxError(f"Export failed ({exc}); restoring previous files failed: " + "; ".join(failures)) from exc
        raise
    finally:
        for _, temporary, backup in staged:
            for path in (temporary, None if retain_backups else backup):
                if path is not None and os.path.isfile(path):
                    os.remove(path)
