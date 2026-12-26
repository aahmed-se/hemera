"""Explicit, synchronous MPS buffers with manual gradient updates."""
import math
import os
from threading import RLock
from weakref import finalize

from . import _native
from .tensor import Tensor, _as_tensor, _broadcast, _leaf, _shape

# ctypes releases the GIL. Serialize releases and in-place operations with reads.
_lock = RLock()


def _release(handle, pid):
    if pid == os.getpid():
        with _lock:
            _native.metal_release(handle)


class MetalTensor[*Dims]:
    """An owned MTLBuffer. Use cpu() for a host copy and close() for early release."""
    __slots__ = ("_shape", "_half", "_ptr", "_pid", "_release", "__weakref__")
    device = "metal"

    def __new__(cls):
        raise TypeError("Create a MetalTensor using hemera.metal.tensor")

    @classmethod
    def _owned(cls, ptr, shape, half):
        obj = object.__new__(cls)
        obj._shape, obj._half, obj._ptr, obj._pid = shape, half, ptr, os.getpid()
        obj._release = finalize(obj, _release, ptr, obj._pid)
        return obj

    def __reduce_ex__(self, protocol):
        raise TypeError("Metal buffers are process-local. Transfer a host copy instead.")

    def _handle(self):
        if self._pid != os.getpid() or not self._release.alive:
            raise RuntimeError("Closed or foreign Metal buffer")
        return self._ptr

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self):
        return "float16" if self._half else "float32"

    @property
    def nbytes(self):
        return math.prod(self.shape) * (2 if self._half else 4)

    def close(self):
        with _lock:
            self._release()

    def __enter__(self):
        self._handle()
        return self

    def __exit__(self, *exc):
        self.close()

    def cpu(self) -> Tensor[*Dims]:
        with _lock:
            return _leaf(self.shape, _native.metal_read(self._handle(), math.prod(self.shape), self._half))

    def matmul(self, other, *, transpose_left=False, transpose_right=False):
        return _product(self, other, transpose_left, transpose_right, None, 1.0, 0.0)

    __matmul__ = matmul

    def addmm_(self, left, right, *, alpha=1.0, beta=1.0, transpose_left=False, transpose_right=False):
        """Update the FP32 destination with beta * self + alpha * op(left) @ op(right)."""
        return _product(left, right, transpose_left, transpose_right, self, alpha, beta)


def _product(a, b, ta, tb, dest, alpha, beta):
    if not isinstance(a, MetalTensor) or not isinstance(b, MetalTensor):
        raise TypeError("Both inputs must be Metal tensors")
    if (a.dtype != b.dtype or min(len(a.shape), len(b.shape)) < 2 or
            type(ta) is not bool or type(tb) is not bool):
        raise ValueError("Expected matching matrix dtypes and boolean transpose flags")
    m, k = a.shape[-2:][::-1] if ta else a.shape[-2:]
    inner, n = b.shape[-2:][::-1] if tb else b.shape[-2:]
    if k != inner:
        raise ValueError("Matrix inner dimensions must agree")
    shape = _shape((*_broadcast(a.shape[:-2], b.shape[:-2]), m, n))
    if dest is not None and (dest.shape != shape or dest._half or dest is a or dest is b):
        raise ValueError("Expected a separate FP32 destination of the output shape")
    flags = int(ta) | (int(tb) << 1) | (int(a._half) << 2)
    with _lock:
        ptr = _native.metal_product(a._handle(), a.shape, b._handle(), b.shape, flags,
                                    float(alpha), float(beta), shape, dest._handle() if dest is not None else 0)
        return dest if dest is not None else MetalTensor._owned(ptr, shape, False)


def tensor(data, *, dtype="float32") -> MetalTensor:
    if not _native.HAS_METAL:
        raise RuntimeError("Metal is unavailable on this device")
    if dtype not in ("float16", "float32"):
        raise ValueError("Expected float16 or float32")
    x = _as_tensor(data)
    if not x.dtype.is_floating_point:
        raise TypeError("GPU uploads require floating-point values")
    if x.requires_grad:
        raise ValueError("Use detach() before moving a tracked tensor to manual Metal execution")
    half = dtype == "float16"
    return MetalTensor._owned(_native.metal_upload(x.shape, x._read(), half), x.shape, half)


def _weight_buffer(node, half):
    # Updates replace the entire leaf node. Its cached buffer and any
    # in-flight evaluations share an owner until the last reference dies.
    with _lock:
        if not isinstance(node.resident, MetalTensor) or node.resident._half != half:
            ptr = _native.metal_upload(node.shape, node.values, half)
            node.resident = MetalTensor._owned(ptr, node.shape, half)
        return node.resident
