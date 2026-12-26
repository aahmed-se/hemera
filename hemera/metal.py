"""Explicit, synchronous MPS buffers with manual gradient updates."""
import os
from threading import RLock
from weakref import finalize

from . import _native
from .devices import METAL, Device, DeviceTensor
from .tensor import Tensor, _as_tensor, _leaf

# ctypes releases the GIL. Serialize releases and in-place operations with reads.
_lock = RLock()


def _release(handle, pid):
    if pid == os.getpid():
        with _lock:
            _native.metal_release(handle)


class MetalTensor[*Dims](DeviceTensor[*Dims]):
    """An owned MTLBuffer. Use cpu() for a host copy and close() for early release."""
    __slots__ = ("_shape", "_half", "_ptr", "_pid", "_release", "__weakref__")

    def __new__(cls):
        raise TypeError("Create a MetalTensor using hemera.metal.tensor")

    @classmethod
    def _owned(cls, ptr, shape, half):
        obj = object.__new__(cls)
        obj._shape, obj._half, obj._ptr, obj._pid = shape, half, ptr, os.getpid()
        obj._release = finalize(obj, _release, ptr, obj._pid)
        return obj

    @property
    def device(self) -> Device:
        return METAL

    @property
    def closed(self) -> bool:
        return self._pid != os.getpid() or not self._release.alive

    def _handle(self):
        self._check_live()
        return self._ptr

    def close(self):
        with _lock:
            self._release()

    def cpu(self) -> Tensor[*Dims]:
        with _lock:
            return _leaf(self.shape, _native.metal_read(self._handle(), self.numel(), self._half))

    def _dispatch(self, other, shape, flags, dest, alpha, beta):
        with _lock:
            ptr = _native.metal_product(self._handle(), self.shape, other._handle(), other.shape, flags,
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
        if (not isinstance(node.resident, MetalTensor) or node.resident.closed
                or node.resident._half != half or node.resident.shape != node.shape):
            ptr = _native.metal_upload(node.shape, node.values, half)
            node.resident = MetalTensor._owned(ptr, node.shape, half)
        return node.resident
