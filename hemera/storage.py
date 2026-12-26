"""Pinned CPU storage and layouts measured in elements, including reversed axes."""
from array import array
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import math
from threading import local

from .dtypes import decode, as_compute, float32


@dataclass(slots=True)
class StorageStats:
    """Cumulative tensor storage and tape input bytes, excluding native scratch."""
    owned_bytes: int = 0
    borrowed_bytes: int = 0
    views: int = 0
    tape_input_bytes: int = 0
    workspace_allocated_bytes: int = 0
    workspace_reused_bytes: int = 0


_profile: ContextVar[StorageStats | None] = ContextVar("hemera_storage", default=None)


@contextmanager
def profile_storage():
    """Count logical storage creation in this context, without keeping tensors alive."""
    stats = StorageStats()
    token = _profile.set(stats)
    try:
        yield stats
    finally:
        _profile.reset(token)


_workspace = local()


def clear_workspace() -> None:
    """Release this thread's idle packed gradient buffer."""
    _workspace.grad = None


def acquire_grad(n):
    # The engine overwrites every element on success. A checked-out array
    # is absent from the cache, including during reentrant execution.
    buf = getattr(_workspace, "grad", None)
    clear_workspace()
    stats = _profile.get()
    if buf is not None and len(buf) == n:
        if stats is not None:
            stats.workspace_reused_bytes += 4 * n
        return buf
    if stats is not None:
        stats.workspace_allocated_bytes += 4 * n
    return array("f", [0]) * n


def release_grad(buf):
    if len(buf) <= 16_777_216:
        _workspace.grad = buf


@lru_cache(maxsize=512)
def strides(shape):
    result = []
    step = 1
    for d in reversed(shape):
        result.append(step)
        step *= d
    return tuple(reversed(result))


def contiguous(shape, steps):
    return all(n == 1 or a == b for n, a, b in zip(shape, steps, strides(shape)))


class Storage:
    """A memoryview keeps the original exporter alive and pins its size."""
    __slots__ = ("raw", "dtype", "external")

    def __init__(self, raw, dtype=float32, external=False):
        self.raw, self.dtype, self.external = raw, dtype, external

    @property
    def nbytes(self):
        return len(self.raw) * self.dtype.itemsize

    def packed(self, shape, steps, offset):
        n = math.prod(shape)
        if contiguous(shape, steps):
            if isinstance(self.raw, array) and offset == 0 and n == len(self.raw):
                return self.raw
            out = array(self.dtype.typecode)
            out.frombytes(memoryview(self.raw)[offset:offset+n].cast("B"))
            return out
        out = array(self.dtype.typecode)
        # Traverse rows without constructing an index array proportional to
        # the size of any axis.
        for row in range(n // shape[-1]):
            start = offset
            for axis in range(len(shape) - 2, -1, -1):
                row, pos = divmod(row, shape[axis])
                start += pos * steps[axis]
            stop = start + steps[-1] * shape[-1]
            piece = self.raw[start:None if stop < 0 else stop:steps[-1]]
            if isinstance(piece, array):
                out.extend(piece)
            else:
                out.frombytes(piece.tobytes())
        return out

    def compute(self, shape, steps, offset):
        packed = self.packed(shape, steps, offset)
        return as_compute(decode(packed, self.dtype), self.dtype)
