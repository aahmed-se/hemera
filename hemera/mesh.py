"""One-dimensional tensor parallelism with deterministic host-staged collectives."""

from array import array
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from math import prod

from . import _native, profiler
from .devices import CPU, METAL, Device, DeviceError, DeviceTensor, upload
from .dtypes import float32
from .tensor import Tensor, _leaf, _shape, backend, no_grad


def bounds(size, count, rank):
    if size < count:
        raise ValueError("A partition needs at least one value on each rank")
    return size * rank // count, size * (rank + 1) // count


def _collect[T](pool, fn: Callable[[int], T], ranks) -> list[T]:
    if pool is None:
        return [fn(0)]
    futures = [pool.submit(fn, r) for r in range(ranks)]
    # Let every device finish before returning an error or reusing scratch.
    wait(futures)
    return [f.result() for f in futures]


@dataclass(frozen=True)
class DeviceMesh:
    """An ordered list of distinct GPUs or CPU simulation ranks."""

    devices: tuple[Device, ...]

    def __init__(self, devices):
        if isinstance(devices, str):
            raise TypeError("Pass a sequence of device selectors")
        items = tuple(Device(d).resolve() for d in devices)
        if not items or len(items) > 64:
            raise ValueError("A mesh requires 1 to 64 ranks")
        if METAL in items and not _native.HAS_METAL:
            raise DeviceError("Metal is unavailable")
        gpus = [d for d in items if d != CPU]
        if len(set(gpus)) != len(gpus):
            raise DeviceError("A GPU may appear only once, including adapter aliases")
        if METAL in gpus and len(gpus) > 1:
            from .webgpu import _select

            if any(
                _select(d.backend, d.adapter_index).info["backend_type"] == "Metal" for d in gpus if d != METAL
            ):
                raise DeviceError("Metal and WebGPU Metal can refer to the same hardware")
        object.__setattr__(self, "devices", items)

    @classmethod
    def cpu(cls, ranks: int):
        if type(ranks) is not int or not 1 <= ranks <= 64:
            raise ValueError("Expected 1 to 64 CPU simulation ranks")
        return cls([CPU] * ranks)

    def __len__(self):
        return len(self.devices)

    def shard(self, tensor: Tensor, axis: int = 0):
        return DistributedTensor(self, tensor, axis)

    def all_reduce(self, parts):
        """Sum matching FP32 shards in rank order. Return the host result."""
        values = list(parts)
        if len(values) != len(self):
            raise ValueError("One tensor per mesh rank is required")
        shape = values[0].shape
        out = _native.zeros(prod(shape))
        with profiler.record_function("mesh sum", category="inference", ranks=len(self), elements=len(out)):
            for value, device in zip(values, self.devices, strict=True):
                if value.device != device or value.shape != shape or value.dtype != float32:
                    raise ValueError("Reduction requires matching FP32 shapes and rank placement")
                _native.accumulate(out, (value if device == CPU else value.cpu())._read())
        return _leaf(shape, out)


class DistributedTensor:
    """Inference-only FP32 shards, with explicit gather and sharded linear operations."""

    def __init__(self, mesh, tensor, axis):
        if not isinstance(tensor, Tensor) or tensor.dtype != float32 or tensor.requires_grad:
            raise ValueError("Expected an untracked FP32 tensor")
        if type(axis) is not int or not -tensor.ndim <= axis < tensor.ndim:
            raise ValueError("Invalid shard axis")
        self.mesh, self.shape = mesh, tensor.shape
        self.axis = axis % tensor.ndim
        self.closed = False
        parts = []
        a = self.axis
        rows, size, stride = prod(self.shape[:a]), self.shape[a], prod(self.shape[a + 1 :])
        data = tensor._read()
        for r, device in enumerate(mesh.devices):
            lo, hi = bounds(size, len(mesh), r)
            buf = array("f")
            for j in range(rows):
                buf.extend(data[(j * size + lo) * stride : (j * size + hi) * stride])
            part = _leaf((*self.shape[:a], hi - lo, *self.shape[a + 1 :]), buf)
            parts.append(part if device == CPU else upload(part, device))
        self.shards = tuple(parts)

    def gather(self):
        if self.closed:
            raise RuntimeError("Closed distributed tensor")
        parts = [(s if isinstance(s, Tensor) else s.cpu())._read() for s in self.shards]
        rows = prod(self.shape[: self.axis])
        out = array("f")
        for i in range(rows):
            for part in parts:
                stride = len(part) // rows
                out.extend(part[i * stride : (i + 1) * stride])
        return _leaf(self.shape, out)

    def linear(self, x):
        """Weight layout [out, in]. Split output features or sum input-feature partials."""
        if self.closed:
            raise RuntimeError("Closed distributed tensor")
        if (
            len(self.shape) != 2
            or not isinstance(x, Tensor)
            or x.ndim != 2
            or x.dtype != float32
            or x.requires_grad
            or x.shape[1] != self.shape[1]
        ):
            raise ValueError("Expected a matching untracked FP32 activation matrix")
        shape = _shape((x.shape[0], self.shape[0]))
        split = self.mesh.shard(x, 1) if self.axis == 1 else None

        def run(i):
            w = self.shards[i]
            a = split.shards[i] if split else x
            if isinstance(w, Tensor):
                with no_grad(), backend("reference"):
                    return _leaf((shape[0], w.shape[0]), (a @ w.transpose(0, 1))._read())
            if split is None:
                a = upload(x, w.device)
            assert isinstance(a, DeviceTensor)
            try:
                return a.matmul(w, transpose_right=True)
            finally:
                if split is None:
                    a.close()

        results = []
        try:
            with ThreadPoolExecutor(len(self.mesh)) as pool:
                results = _collect(pool, run, len(self.mesh))
            if split:
                return self.mesh.all_reduce(results)
            parts = [(s if isinstance(s, Tensor) else s.cpu())._read() for s in results]
            data = array("f")
            for row in range(shape[0]):
                for part in parts:
                    n = len(part) // shape[0]
                    data.extend(part[row * n : (row + 1) * n])
            return _leaf(shape, data)
        finally:
            if split:
                split.close()
            for s in results:
                if isinstance(s, DeviceTensor):
                    s.close()

    def close(self):
        if not self.closed:
            for s in self.shards:
                if isinstance(s, DeviceTensor):
                    s.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
