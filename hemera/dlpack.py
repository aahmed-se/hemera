"""CPU DLPack interchange. Import only from trusted, in-process producers.

No tensor data is owned by a capsule. The producer pins its storage until the
consumer invokes its deleter. CPython's API is accessed only through ctypes.
"""
import ctypes as ct
import math

from . import dtypes as dt
from .storage import Storage, strides
from .tensor import Tensor, _Node, _shape, _wrap, _leaf

_ptr = ct.c_void_p
_word = ct.c_int64
_dims = ct.POINTER(_word)


class _Device(ct.Structure):
    _fields_ = [("kind", ct.c_int32), ("index", ct.c_int32)]


class _Type(ct.Structure):
    _fields_ = [("code", ct.c_uint8), ("bits", ct.c_uint8), ("lanes", ct.c_uint16)]


class _Tensor(ct.Structure):
    _fields_ = [("data", _ptr), ("device", _Device), ("ndim", ct.c_int32),
                ("dtype", _Type), ("shape", _dims), ("strides", _dims),
                ("byte_offset", ct.c_uint64)]


_Delete = ct.CFUNCTYPE(None, _ptr)


class _Managed(ct.Structure):
    _fields_ = [("tensor", _Tensor), ("context", _ptr), ("deleter", _Delete)]


class _Versioned(ct.Structure):
    _fields_ = [("major", ct.c_uint32), ("minor", ct.c_uint32),
                ("context", _ptr), ("deleter", _Delete), ("flags", ct.c_uint64),
                ("tensor", _Tensor)]


# Use private signatures, leaving other users of ctypes.pythonapi unaffected.
def _api(name, result, *args):
    return ct.PYFUNCTYPE(result, *args)((name, ct.pythonapi))


_new = _api("PyCapsule_New", ct.py_object, _ptr, ct.c_char_p, _Delete)
_valid = _api("PyCapsule_IsValid", ct.c_int, _ptr, ct.c_char_p)
_get = _api("PyCapsule_GetPointer", _ptr, _ptr, ct.c_char_p)
_rename = _api("PyCapsule_SetName", ct.c_int, _ptr, ct.c_char_p)
_NAMES = ((b"dltensor", b"used_dltensor"), (b"dltensor_versioned", b"used_dltensor_versioned"))
_CODES = {dt.int32: (0, 32), dt.int64: (0, 64), dt.uint8: (1, 8), dt.float16: (2, 16),
          dt.float32: (2, 32), dt.bfloat16: (4, 16), dt.bool_: (6, 8)}
_DTYPES = {value: key for key, value in _CODES.items()}
_exports = {}


@_Delete
def _release(address):
    _exports.pop(address, None)


@_Delete
def _discard(capsule):
    # Once consumed, the capsule is renamed and only the consumer releases it.
    for name, _ in _NAMES:
        if _valid(capsule, name):
            _release(_get(capsule, name))
            return


def export(x, stream, max_version, dl_device, copy):
    if stream is not None or dl_device not in (None, (1, 0)):
        raise BufferError("Only CPU DLPack is supported")
    if copy is not None and type(copy) is not bool:
        raise TypeError("copy must be True, False or None")
    if x.requires_grad:
        raise BufferError("Call detach() before DLPack export")
    owner = x._node.owner()
    needs_copy = (owner is None or memoryview(owner.raw).readonly or
                  not x.is_contiguous() or x.storage_offset != 0)
    if copy is False and needs_copy:
        raise BufferError("DLPack export requires contiguous, writable storage at offset zero")
    copied = copy is True or needs_copy
    if copied:
        raw = x._packed()[:]
    else:
        assert owner is not None
        owner.external = True
        raw = owner.raw
    pin = ct.c_ubyte.from_buffer(raw)
    rank = x.ndim
    shape = (_word * rank)(*x.shape)
    steps = (_word * rank)(*strides(x.shape))
    payload = _Tensor(ct.addressof(pin), _Device(1, 0), rank,
                      _Type(*_CODES[x.dtype], 1), shape, steps, 0)
    modern = max_version is not None and max_version >= (1, 0)
    managed = (_Versioned(1, 0, None, _release, 2 if copied else 0, payload)
               if modern else _Managed(payload, None, _release))
    addr = ct.addressof(managed)
    _exports[addr] = (managed, pin, raw)
    try:
        return _new(addr, _NAMES[modern][0], _discard)
    except BaseException:
        _exports.pop(addr, None)
        raise


class _Lease:
    """Own a consumed capsule until the last Python buffer view disappears."""
    def __init__(self, address, deleter):
        self.address, self.deleter = address, deleter

    def __del__(self):
        if self.address and self.deleter:
            self.deleter(self.address)


def from_dlpack(source, *, copy=False):
    """Read a compact CPU tensor. The producer owns borrowed memory."""
    if type(copy) is not bool:
        raise TypeError("copy must be True or False")
    if hasattr(source, "__dlpack__"):
        if tuple(source.__dlpack_device__()) != (1, 0):
            raise BufferError("Expected a CPU DLPack producer")
        if isinstance(source, Tensor):
            capsule = source.__dlpack__(copy=None if copy else False)
        else:
            capsule = source.__dlpack__()
    else:
        capsule = source
    cap = id(capsule)
    modern = bool(_valid(cap, _NAMES[1][0]))
    name, used = _NAMES[modern]
    if not _valid(cap, name):
        raise ValueError("Expected an unused DLPack capsule")
    addr = _get(cap, name)
    managed = (_Versioned if modern else _Managed).from_address(addr)
    if modern and (managed.major != 1 or managed.flags & ~3):
        raise BufferError("Unsupported version or flags in DLPack capsule")
    t = managed.tensor
    if t.device.kind != 1 or t.device.index != 0 or t.ndim < 0 or t.ndim > 32:
        raise BufferError("Expected CPU data of rank 0 to 32")
    dtype = _DTYPES.get((t.dtype.code, t.dtype.bits))
    if dtype is None or t.dtype.lanes != 1:
        raise TypeError("Unsupported DLPack dtype")
    if not t.data or (t.ndim and not t.shape):
        raise BufferError("Missing DLPack data or shape")
    shape = _shape(tuple(t.shape[i] for i in range(t.ndim)))
    if t.strides and any(n > 1 and t.strides[i] != step for i, (n, step) in enumerate(zip(shape, strides(shape)))):
        raise BufferError("Call contiguous() before importing a strided DLPack tensor")
    size = math.prod(shape) * dtype.itemsize
    start = t.data + t.byte_offset
    if start + size > 1 << (8 * ct.sizeof(_ptr)):
        raise BufferError("Invalid DLPack byte offset")
    region = (ct.c_ubyte * size).from_address(start)
    lease = _Lease(None, managed.deleter)
    _rename(cap, used)
    lease.address = addr
    setattr(region, "_lease", lease)
    raw = memoryview(region).cast("B").cast(dtype.typecode)
    if copy:
        from array import array
        values = array(dtype.typecode)
        values.frombytes(raw.cast("B"))
        return _leaf(shape, values, dtype=dtype)
    if modern and managed.flags & 1:
        raw = raw.toreadonly()
    return _wrap(_Node(shape, None, False, dtype=dtype,
                       storage=Storage(raw, dtype, external=True)))
