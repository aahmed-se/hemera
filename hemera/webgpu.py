"""Optional WebGPU matrix backend. NVIDIA selection requires Vulkan."""
from array import array
from contextvars import ContextVar
import ctypes as ct
from functools import lru_cache
from importlib import import_module
import math
import os
from pathlib import Path
import struct
from threading import RLock

from . import _native
from .tensor import Tensor, _as_tensor, _leaf, _shape, get_backend

_index = ContextVar("hemera_gpu_index", default=0)
_lock = RLock()
_NAMES = ("webgpu", "vulkan", "nvidia")
_discovery_error = None


@lru_cache
def _adapters(pid):
    global _discovery_error
    try:
        gpu = import_module("wgpu").gpu
        return tuple(a for a in gpu.enumerate_adapters_sync()
                     if a.info["adapter_type"] in ("DiscreteGPU", "IntegratedGPU"))
    except (ImportError, OSError, RuntimeError) as exc:
        _discovery_error = exc
        return ()


def _matches(info, backend):
    if backend == "webgpu":
        return True
    if info["backend_type"] != "Vulkan":
        return False
    return backend == "vulkan" or (backend == "nvidia" and info["vendor_id"] == 0x10DE)


def _devices(backend):
    if backend not in _NAMES:
        raise ValueError(f"Expected a WebGPU backend, got {backend!r}")
    return tuple(a for a in _adapters(os.getpid()) if _matches(a.info, backend))


def adapters(backend="webgpu"):
    """Return hardware adapter descriptions in the order used by device=."""
    return tuple(dict(a.info) for a in _devices(backend))


def _backends():
    return tuple(name for name in _NAMES if _devices(name))


def _select(name, device):
    devices = _devices(name)
    if type(device) is not int or not 0 <= device < len(devices):
        raise ValueError(f"No {name} adapter at index {device}. Found {len(devices)} devices. "
                         "Install the webgpu extra and check your GPU driver.") from _discovery_error
    return devices[device]


@lru_cache
def _engine(pid, adapter):
    return _Engine(adapter)


def _get_engine(backend, device):
    with _lock:
        return _engine(os.getpid(), _select(backend, device))


class _Engine:
    def __init__(self, adapter):
        self.pid = os.getpid()
        self.device = adapter.request_device_sync()
        self.usage = import_module("wgpu").BufferUsage
        source = Path(__file__).with_name("matmul.wgsl").read_text(encoding="utf-8")
        module = self.device.create_shader_module(code=source)
        self.pipeline = self.device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"})
        self.limit = self.device.limits["max-compute-workgroups-per-dimension"]

    def upload(self, data):
        return self.device.create_buffer_with_data(
            data=data, usage=self.usage.STORAGE | self.usage.COPY_SRC)

    def product(self, plan, left, right, dest=None, alpha=1.0, beta=0.0):
        m, n, _, _, batch = plan[:5]
        count = m * n * batch
        if dest is None:
            dest = self.device.create_buffer(size=count * 4, usage=self.usage.STORAGE | self.usage.COPY_SRC)
        coeffs = struct.pack("ff", alpha, beta)
        if not all(map(math.isfinite, struct.unpack("ff", coeffs))):
            raise ValueError("Expected finite FP32 coefficients")
        header = self.upload(plan[:5].tobytes() + coeffs + plan[6:].tobytes())
        bindings = self.device.create_bind_group(
            layout=self.pipeline.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": buf}}
                     for i, buf in enumerate((header, left, right, dest))])
        tiles = ((m + 15) // 16) * ((n + 15) // 16) * batch
        width = min(tiles, self.limit)
        height = (tiles + width - 1) // width
        if height > self.limit:
            raise ValueError("Product exceeds WebGPU dispatch limits")
        encoder = self.device.create_command_encoder()
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(self.pipeline)
        compute.set_bind_group(0, bindings)
        compute.dispatch_workgroups(width, height, 1)
        compute.end()
        self.device.queue.submit([encoder.finish()])
        return dest


# The Blood layer passes four slices. Keep this callback and all buffers
# pinned for the duration of a single graph. Propagate exceptions after FFI.
_Callback = ct.CFUNCTYPE(ct.c_int32, *([ct.c_void_p, ct.c_size_t] * 4))


def _evaluate(backend, program, residents, buffers):
    engine = _get_engine(backend, _index.get())
    failure = []

    def execute(meta, nmeta, left, nl, right, nr, out, count):
        try:
            plan = array("I", ct.string_at(meta, nmeta * 4))
            half = bool(plan[3] & 4)
            width = 2 if half else 4
            if count != plan[0] * plan[1] * plan[4]:
                raise ValueError("Invalid WebGPU output length")
            with _lock:
                a = engine.upload(ct.memoryview_at(left, nl * width, readonly=True))
                if plan[5]:
                    resident = residents[plan[5] - 1]
                    if resident._engine is not engine or resident._half != half:
                        raise ValueError("Mismatched cached GPU projection")
                    b = resident._live()
                else:
                    b = engine.upload(ct.memoryview_at(right, nr * width, readonly=True))
                result = engine.product(plan, a, b)
                values = engine.device.queue.read_buffer(result)
                if values.nbytes != count * 4:
                    raise ValueError("Invalid WebGPU result length")
                ct.memmove(out, values.tobytes(), values.nbytes)
            return 0
        except BaseException as exc:
            failure.append(exc)
            return 1

    callback = _Callback(execute)
    handles = array("Q", range(1, len(residents) + 1))
    status = _native._call(_native._lib.hm_run_webgpu, ct.cast(callback, ct.c_void_p).value,
                           *_native._slice(program), *_native._slice(handles), *buffers)
    if failure:
        raise failure[0]
    if status:
        raise ValueError(_native._ERRORS.get(status, f"Blood error {status}"))


class GPUTensor[*Dims]:
    """Explicit resident WebGPU buffer for manual, rank-two matrix operations."""
    def __init__(self, engine, buffer, shape, half):
        self._engine, self._buffer, self._shape, self._half = engine, buffer, shape, half

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self):
        return "float16" if self._half else "float32"

    @property
    def nbytes(self):
        return math.prod(self.shape) * (2 if self._half else 4)

    def _live(self):
        if self._buffer is None or self._engine.pid != os.getpid():
            raise RuntimeError("Closed or foreign GPU buffer")
        return self._buffer

    def close(self):
        with _lock:
            self._buffer = None

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *exc):
        self.close()

    def cpu(self) -> Tensor[*Dims]:
        with _lock:
            raw = self._engine.device.queue.read_buffer(self._live()).tobytes()
        values = (array("f", (v for v, in struct.iter_unpack("e", raw[:self.nbytes])))
                  if self._half else array("f", raw))
        return _leaf(self.shape, values)

    def matmul(self, other, *, transpose_left=False, transpose_right=False):
        return _product(self, other, transpose_left, transpose_right, None, 1.0, 0.0)

    __matmul__ = matmul

    def addmm_(self, left, right, *, alpha=1.0, beta=1.0, transpose_left=False, transpose_right=False):
        return _product(left, right, transpose_left, transpose_right, self, alpha, beta)


def _product(a, b, ta, tb, dest, alpha, beta):
    if not isinstance(a, GPUTensor) or not isinstance(b, GPUTensor):
        raise TypeError("Expected WebGPU inputs")
    if (a._engine is not b._engine or a.dtype != b.dtype or len(a.shape) != 2 or len(b.shape) != 2
            or type(ta) is not bool or type(tb) is not bool):
        raise ValueError("Expected matrices on the same device with matching dtypes and boolean flags")
    m, k = a.shape[::-1] if ta else a.shape
    inner, n = b.shape[::-1] if tb else b.shape
    shape = _shape((m, n))
    if k != inner:
        raise ValueError("Matrix inner dimensions must agree")
    if dest is not None and (dest._engine is not a._engine or dest._half or dest.shape != shape or
                             dest is a or dest is b):
        raise ValueError("Expected a separate FP32 output matrix on this device")
    flags = int(ta) | (int(tb) << 1) | (int(a._half) << 2)
    plan = array("I", [m, n, k, flags, 1, 0])
    with _lock:
        result = a._engine.product(plan, a._live(), b._live(), None if dest is None else dest._live(), alpha, beta)
        return dest if dest is not None else GPUTensor(a._engine, result, shape, False)


def _upload(engine, shape, values, half):
    data = _native.pack_half(values) if half else values
    return GPUTensor(engine, engine.upload(memoryview(data).cast("B")), shape, half)


def tensor(data, *, backend="webgpu", device=0, dtype="float32") -> GPUTensor:
    """Upload explicitly. Set backend='nvidia' to require an NVIDIA Vulkan GPU."""
    if dtype not in ("float16", "float32"):
        raise ValueError("Expected float16 or float32")
    x = _as_tensor(data)
    if not x.dtype.is_floating_point:
        raise TypeError("GPU uploads require floating-point values")
    if x.requires_grad:
        raise ValueError("Use detach() before manual GPU execution")
    values = x._read()
    with _lock:
        return _upload(_get_engine(backend, device), x.shape, values, dtype == "float16")


def _weight_buffer(node, half):
    engine = _get_engine(get_backend(), _index.get())
    with _lock:
        obj = node.resident
        if not isinstance(obj, GPUTensor) or obj._engine is not engine or obj._half != half:
            node.resident = _upload(engine, node.shape, node.values, half)
        return node.resident
