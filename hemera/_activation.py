"""Private checkpoint buffers. Only FP32 values reach arithmetic and adjoints."""
from array import array
from contextvars import ContextVar
from math import prod

from . import _native
from ._kernels import Op, gpu_op
from .devices import CPU, METAL
from .dtypes import DType, bfloat16, float16, float32
from .tensor import Tensor, _leaf

# Copied to the pipeline workers for one retry. Stored recipes stay unchanged.
_force_fp32 = ContextVar("hemera_full_precision_retry", default=False)


def activation_type(dtype):
    dtype = DType(dtype)
    if dtype not in (float32, float16, bfloat16):
        raise ValueError("Expected float32, float16 or bfloat16 activation storage")
    return dtype


def _convert(device, op, source, dest):
    dtype = dest.dtype if op == Op.PACK16 else source.dtype
    if device != CPU:
        dest.data = gpu_op(device, op, dest.shape, [source.data], (float(dtype == bfloat16),),
                           dest=dest.data, layout=(prod(dest.shape[:-1]), dest.shape[-1]))
        return
    if op == Op.PACK16:
        try:
            values = _native.pack16(source.data._read(), dtype == bfloat16)
        except _native.PrecisionOverflow:
            # Keep worker queues healthy on arithmetic overflow. A quiet NaN
            # reaches the same pre-commit finite checks as on accelerator paths.
            values = array("H", [0x7fc0 if dtype == bfloat16 else 0x7e00]) * prod(dest.shape)
    else:
        values = _native.unpack16(source.data._packed(), dtype == bfloat16)
    if dest.data is None:
        dest.data = _leaf(dest.shape, values, dtype=dest.dtype)
    else:
        dest.data._packed()[:] = values


def _cast(x, dtype):
    x._check_live()
    if x.dtype == dtype:
        return x
    if float32 not in (x.dtype, dtype):
        raise ValueError("Convert activation storage through float32")
    stream = x._stream
    out = stream._new(x.shape, dtype)
    op = Op.EXPAND16 if dtype == float32 else Op.PACK16
    stream._submit("compute", _convert, (stream.device, op, x._slot, out._slot),
                   reads=(x._slot,), write=out._slot)
    return out


def expand(x):
    if x.dtype == float32:
        return x
    from ._reverse import record
    return record(_cast(x, float32), "expand_activation", (x,), ())


def _read_words(slot):
    """Download the actual wire representation, without a detour through FP32."""
    n = prod(slot.shape)
    if isinstance(slot.data, Tensor):
        words = slot.data._packed()[:]
    elif slot.data.device == METAL:
        words = array("H", [0]) * n
        _native.metal_boundary(slot.data._handle(), words, write=False)
    else:
        engine = slot.data._engine
        words = array("H")
        with engine.lock:
            words.frombytes(engine.device.queue.read_buffer(slot.data._live()).tobytes()[:n * 2])
    return _leaf(slot.shape, words, dtype=slot.dtype)


def _write_words(slot, device, words):
    if device == CPU:
        if slot.data is None:
            slot.data = _leaf(slot.shape, words, dtype=slot.dtype)
        else:
            slot.data._packed()[:] = words
    elif device == METAL:
        from .metal import MetalTensor
        handle = slot.data._handle() if slot.data is not None else 0
        new = _native.metal_boundary(handle, words, write=True)
        if slot.data is None:
            slot.data = MetalTensor._owned(new, slot.shape, True)
    else:
        from .webgpu import GPUTensor, _get_engine
        engine = _get_engine(device.backend, device.adapter_index)
        if len(words) % 2:
            words = words + array("H", [0])
        with engine.lock:
            raw = memoryview(words).cast("B")
            if slot.data is None:
                slot.data = GPUTensor._owned(engine, engine.upload(raw), slot.shape, True)
            else:
                engine.device.queue.write_buffer(slot.data._live(), 0, raw)
                engine.device.queue.submit([])


def send(value, dtype):
    """Queue a transfer, packing a backward seed on its producing stream."""
    if dtype == float32:
        return value.cpu_async()
    packed = _cast(value, dtype)
    return packed._stream._submit("download", _read_words, (packed._slot,), reads=(packed._slot,))


def receive(stream, payload, *, requires_grad=False, backward=False):
    if payload.dtype == float32:
        return stream.upload(payload, requires_grad=requires_grad)
    activation_type(payload.dtype)
    out = stream._new(payload.shape, payload.dtype)
    out._tracked = requires_grad
    stream._submit("upload", _write_words, (out._slot, stream.device, payload._packed()[:]), write=out._slot)
    return expand(out) if backward else out
