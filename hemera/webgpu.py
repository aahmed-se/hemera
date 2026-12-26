"""Optional WebGPU matrix backend. NVIDIA selection requires Vulkan."""
from array import array
from contextlib import contextmanager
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
from .devices import Device, DeviceTensor, _WEBGPU
from .tensor import Tensor, _as_tensor, _leaf, get_backend

_index = ContextVar("hemera_gpu_index", default=0)
_encoding: ContextVar[tuple | None] = ContextVar("hemera_command_encoder", default=None)
_lock = RLock()
_NAMES = _WEBGPU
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


def _placement(adapter):
    for index, current in enumerate(_adapters(os.getpid())):
        if current is adapter:
            return Device("webgpu", index)
    raise RuntimeError("Unknown or foreign WebGPU adapter")


@lru_cache
def _engine(pid, adapter):
    return _Engine(adapter)


def _get_engine(backend, device):
    with _lock:
        return _engine(os.getpid(), _select(backend, device))


class _Engine:
    def __init__(self, adapter):
        self.lock = RLock()
        self.pid = os.getpid()
        self.placement = _placement(adapter)
        self.device = adapter.request_device_sync()
        self.usage = import_module("wgpu").BufferUsage
        source = Path(__file__).with_name("matmul.wgsl").read_text(encoding="utf-8")
        module = self.device.create_shader_module(code=source)
        self.pipeline = self.device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"})
        self.limit = self.device.limits["max-compute-workgroups-per-dimension"]

    def upload(self, data):
        return self.device.create_buffer_with_data(
            data=data, usage=self.usage.STORAGE | self.usage.COPY_SRC | self.usage.COPY_DST)

    def product(self, plan, left, right, dest=None, alpha=1.0, beta=0.0):
        m, n, _, _, batch = plan[:5]
        count = m * n * batch
        if dest is None:
            dest = self.device.create_buffer(size=count * 4, usage=self.usage.STORAGE | self.usage.COPY_SRC |
                                             self.usage.COPY_DST)
        coeffs = struct.pack("ff", alpha, beta)
        if not all(map(math.isfinite, struct.unpack("ff", coeffs))):
            raise ValueError("Expected finite FP32 coefficients")
        header = self.upload(plan[:5].tobytes() + coeffs + plan[6:].tobytes())
        tiles = ((m + 15) // 16) * ((n + 15) // 16) * batch
        width = min(tiles, self.limit)
        height = (tiles + width - 1) // width
        if height > self.limit:
            raise ValueError("Product exceeds WebGPU dispatch limits")
        self.dispatch(self.pipeline, (header, left, right, dest), width, height)
        return dest

    @contextmanager
    def compute_batch(self):
        """Record consecutive compute passes into one queue submission and fence."""
        with self.lock:
            encoder = self.device.create_command_encoder()
            with _encoding.set((self, encoder)):
                yield
            self.device.queue.submit([encoder.finish()])
            pending = self.device.queue.on_submitted_work_done_async()
        pending.sync_wait()

    def dispatch(self, pipeline, buffers, width, height):
        bindings = self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": buf}}
                     for i, buf in enumerate(buffers)])
        active = _encoding.get()
        if active is not None and active[0] is self:
            encoder = active[1]
        else:
            active = None
            encoder = self.device.create_command_encoder()
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(pipeline)
        compute.set_bind_group(0, bindings)
        compute.dispatch_workgroups(width, height, 1)
        compute.end()
        if active is None:
            self.device.queue.submit([encoder.finish()])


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
            with engine.lock:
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


class GPUTensor[*Dims](DeviceTensor[*Dims]):
    """Explicit WebGPU storage bound to one device in the current process."""
    __slots__ = ("_engine", "_buffer", "_shape", "_half")

    def __new__(cls):
        raise TypeError("Create a GPUTensor using hemera.webgpu.tensor")

    @classmethod
    def _owned(cls, engine, buffer, shape, half):
        obj = object.__new__(cls)
        obj._engine, obj._buffer, obj._shape, obj._half = engine, buffer, shape, half
        return obj

    @property
    def device(self) -> Device:
        return self._engine.placement

    @property
    def _owner(self):
        return self._engine

    @property
    def closed(self) -> bool:
        return self._buffer is None or self._engine.pid != os.getpid()

    def _live(self):
        self._check_live()
        return self._buffer

    def close(self):
        with self._engine.lock:
            self._buffer = None

    def cpu(self) -> Tensor[*Dims]:
        with self._engine.lock:
            buffer = self._live()
            raw = self._engine.device.queue.read_buffer(buffer).tobytes()
        values = (array("f", (v for v, in struct.iter_unpack("e", raw[:self.nbytes])))
                  if self._half else array("f", raw))
        return _leaf(self.shape, values)

    def _overwrite(self, values):
        data = _native.pack_half(values) if self._half else values
        with self._engine.lock:
            queue = self._engine.device.queue
            queue.write_buffer(self._live(), 0, memoryview(data).cast("B"))
            queue.submit([])

    def _synchronize(self):
        # Capture the fence under the submission lock but wait outside it.
        with self._engine.lock:
            pending = self._engine.device.queue.on_submitted_work_done_async()
        pending.sync_wait()

    def _dispatch(self, other, shape, flags, dest, alpha, beta):
        plan = _native.resident_plan(self.shape, other.shape, flags)
        with self._engine.lock:
            result = self._engine.product(plan, self._live(), other._live(),
                                          None if dest is None else dest._live(), alpha, beta)
            return dest if dest is not None else GPUTensor._owned(self._engine, result, shape, False)


def _upload(engine, shape, values, half):
    data = _native.pack_half(values) if half else values
    return GPUTensor._owned(engine, engine.upload(memoryview(data).cast("B")), shape, half)


def tensor(data, *, backend="webgpu", device=0, dtype="float32") -> GPUTensor:
    """Upload explicitly. Set backend='nvidia' to require an NVIDIA Vulkan GPU."""
    if dtype not in ("float16", "float32"):
        raise ValueError("Expected float16 or float32")
    x = _as_tensor(data)
    if not x.dtype.is_floating_point:
        raise TypeError("GPU uploads require floating-point values")
    if x.requires_grad:
        raise ValueError("Use detach() before manual GPU execution")
    engine = _get_engine(backend, device)
    values = x._read()
    with engine.lock:
        return _upload(engine, x.shape, values, dtype == "float16")


def _weight_buffer(node, half):
    engine = _get_engine(get_backend(), _index.get())
    with engine.lock:
        obj = node.resident
        if (not isinstance(obj, GPUTensor) or obj._engine is not engine or obj.closed
                or obj._half != half or obj.shape != node.shape):
            node.resident = _upload(engine, node.shape, node.values, half)
        return node.resident
