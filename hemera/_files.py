"""Shared file handling for checkpoints, tokenizers and datasets."""
from contextlib import contextmanager
import mmap
import os
from pathlib import Path
import sys
import tempfile


@contextmanager
def atomic_write(path, *, binary=True):
    tmp = tempfile.NamedTemporaryFile("wb" if binary else "w", dir=Path(path).parent,
                                      encoding=None if binary else "utf-8", delete=False)
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def mapped_file(path, *, private=False):
    if sys.byteorder != "little":
        raise RuntimeError("Mapped datasets and weights require a little-endian CPU")
    # ctypes needs an addressable buffer. A private mapping lets Blood borrow
    # IPC bytes without granting write access to the file.
    with open(path, "rb") as stream:
        if not os.fstat(stream.fileno()).st_size:
            raise ValueError("Empty binary file")
        return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY if private else mmap.ACCESS_READ)


def unique_keys(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key {name!r}")
        result[name] = value
    return result
