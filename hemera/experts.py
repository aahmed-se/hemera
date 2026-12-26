"""Single-process expert parallelism with a Blood host tape and device streams."""
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from contextvars import copy_context
from dataclasses import dataclass
from math import prod
from threading import Lock
from typing import Self

from . import _native, _reverse, profiler
from .devices import CPU, Device, DeviceError
from .dtypes import bfloat16, float16
from .nn.modules import Module
from .nn.moe import MoE
from .streams import Stream
from .tensor import _leaf, _mixed, _record


@dataclass(frozen=True, slots=True)
class ExpertStats:
    """Cumulative logical transfers for one layer on one worker, in FP32 bytes."""
    layer: int
    worker: int
    device: Device
    experts: tuple[int, ...]
    rows: int = 0
    backward_rows: int = 0
    activation_bytes: int = 0
    weight_bytes: int = 0
    gradient_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _Binding:
    group: ExpertParallel
    layer: int
    width: int
    owners: tuple[int, ...]

    def job(self, params, precision, backward):
        self.group._check()
        if len(params) != 3 * len(self.owners) or any(p.values is None or p.op for p in params):
            raise ValueError("ExpertParallel requires dense leaf weights for each expert")
        if backward and any(p.retired for p in params):
            raise RuntimeError("A parameter changed after the forward pass. Rebuild the loss.")
        return _Job(self, params, precision, backward)


def _devices(devices, *, offline=False):
    if isinstance(devices, str) or len(devices) < 2:
        raise DeviceError("Specify at least two expert devices")
    names = tuple(Device(d) for d in devices)
    targets = names if offline else tuple(d.resolve() for d in names)
    gpu = [d for d in targets if d != CPU]
    if len(gpu) != len(set(gpu)):
        raise DeviceError("Each GPU adapter must have a unique owner")
    if "metal" in gpu and len(gpu) > 1:
        raise DeviceError("Use indexed WebGPU selectors for multiple GPUs to avoid aliasing Metal")
    if not offline and "metal" in gpu and not _native.HAS_METAL:
        raise DeviceError("Metal is unavailable on this device")
    return targets


class ExpertParallel:
    """Place each routed SwiGLU expert on one stream for the lifetime of a context.

    A placement gives the worker index for every expert, repeated in each layer.
    By default experts are assigned round-robin. Use two cpu workers to test
    without GPUs. Evaluate lazy losses and run backward inside the context.
    """
    def __init__(self, model: Module, devices: Sequence[str], *, placement: Sequence[int] | None = None):
        if not isinstance(model, Module):
            raise TypeError("Expected a Hemera module")
        self._layers = tuple(m for m in model.modules() if isinstance(m, MoE))
        if not self._layers:
            raise ValueError("ExpertParallel requires at least one MoE layer")
        self.devices = _devices(devices)
        bindings = []
        self._stats = {}
        for i, layer in enumerate(self._layers):
            n = layer.config.experts
            owners = (tuple(e % len(devices) for e in range(n)) if placement is None else tuple(placement))
            if (len(owners) != n or any(type(w) is not int for w in owners)
                    or set(owners) != set(range(len(devices)))):
                raise ValueError("Assign every expert to a valid worker and use every worker in each layer")
            bindings.append(_Binding(self, i, layer.width, owners))
            for w, device in enumerate(self.devices):
                ids = tuple(e for e, owner in enumerate(owners) if owner == w)
                self._stats[i, w] = ExpertStats(i, w, device, ids)
        self._bindings = tuple(bindings)
        self._lock = Lock()
        self._active = False
        self._used = False

    @property
    def stats(self) -> tuple[ExpertStats, ...]:
        with self._lock:
            return tuple(self._stats.values())

    def _check(self):
        if not self._active:
            raise RuntimeError("Evaluate the graph inside its ExpertParallel context")

    def __enter__(self) -> Self:
        with self._lock:
            if self._used or any(hasattr(layer, "_expert_parallel") for layer in self._layers):
                raise RuntimeError("ExpertParallel already used or MoE layer already placed")
            with ExitStack() as stack:
                self._streams = tuple(stack.enter_context(Stream(d)) for d in self.devices)
                self._pool = stack.enter_context(ThreadPoolExecutor(len(self.devices), thread_name_prefix="expert"))
                self._cache = [{} for _ in self.devices]
                self._resources = stack.pop_all()
            self._used = self._active = True
            for layer, binding in zip(self._layers, self._bindings):
                setattr(layer, "_expert_parallel", binding)
        return self

    def __exit__(self, kind, value, traceback):
        with self._lock:
            self._active = False
            for layer in self._layers:
                delattr(layer, "_expert_parallel")
            self._cache.clear()
            self._resources.__exit__(kind, value, traceback)


class _Job:
    """Saved activations and tentative gradients live for one tape evaluation."""
    def __init__(self, binding, params, precision, backward):
        self.group = binding.group
        self.layer, self.width = binding.layer, binding.width
        self.params = params
        self.precision = (False, float16, bfloat16)[precision]
        self.backward = backward
        self.compiler = None
        self.saved = {}
        self.grads = {}
        self.owners = binding.owners
        self.parts = {}

    def exchange(self, reverse, rows, data):
        if not reverse:
            if len(rows) != len(self.owners) or sum(rows) * self.width != len(data):
                raise ValueError("Invalid expert row counts")
            start = 0
            for e, count in enumerate(rows):
                end = start + count * self.width
                if count:
                    self.parts.setdefault(self.owners[e], []).append((e, start, end))
                start = end
        result = _native.zeros(len(data))
        # Enqueue every active shard before waiting. Drain peers even on failure.
        pending = []
        try:
            for worker, parts in self.parts.items():
                pending.append(self.group._pool.submit(copy_context().run, self._shard,
                                                       worker, parts, reverse, data, result))
        finally:
            wait(pending)
        for future in pending:
            stats = future.result()
            self.group._stats[self.layer, stats.worker] = stats
        return result

    def _shard(self, worker, parts, reverse, data, result):
        group = self.group
        stream, cache = group._streams[worker], group._cache[worker]
        stats = group._stats[self.layer, worker]
        rows = sum(end - start for _, start, end in parts) // self.width
        traffic = rows * self.width * 8
        uploaded = downloaded = 0
        direction = "backward" if reverse else "forward"
        with profiler.record_function("expert " + direction, category="experts", layer=self.layer,
                                      worker=worker, device=str(stream.device), rows=rows, activation_bytes=traffic), \
                _record.set(self.backward), _mixed.set(self.precision):
            reads = []
            for e, start, end in parts:
                host = _leaf(((end - start) // self.width, self.width), data[start:end])
                if reverse:
                    x, y, weights = self.saved.pop(e)
                    try:
                        y.backward(stream.upload(host))
                        reads.append((e, start, end, x.grad.cpu_async(), [w.grad.cpu_async() for w in weights]))
                    finally:
                        for w in weights:
                            w.zero_grad()
                else:
                    key = self.layer, e
                    params = self.params[3 * e:3 * e + 3]
                    if key not in cache or cache[key][0] != params:
                        cache[key] = params, tuple(stream.parameter(_leaf(p.shape, p.values)) for p in params)
                        uploaded += sum(len(p.values) * 4 for p in params)
                    weights = cache[key][1]
                    x = stream.upload(host, requires_grad=self.backward)
                    gate = x.matmul(weights[0], transpose_right=True)
                    up = x.matmul(weights[1], transpose_right=True)
                    y = _reverse.swiglu(gate, up, self.compiler).matmul(weights[2], transpose_right=True)
                    if self.backward:
                        self.saved[e] = x, y, weights
                    reads.append((e, start, end, y.cpu_async(), ()))
            for e, start, end, output, gradients in reads:
                result[start:end] = output.wait()._read()
                for j, event in enumerate(gradients):
                    grad = event.wait()._read()
                    self.grads[3 * e + j] = grad
                    downloaded += len(grad) * 4
        return ExpertStats(self.layer, worker, stats.device, stats.experts,
                           stats.rows + (0 if reverse else rows), stats.backward_rows + (rows if reverse else 0),
                           stats.activation_bytes + traffic, stats.weight_bytes + uploaded,
                           stats.gradient_bytes + downloaded)

    def commit(self, only):
        # Match grouped backward for idle experts, including optimizer decay.
        for i, param in enumerate(self.params):
            if not param.track or (only is not None and param not in only):
                continue
            grad = self.grads.get(i)
            if param.grad is None:
                param.grad = _native.zeros(prod(param.shape)) if grad is None else grad
            elif grad is not None:
                _native.accumulate(param.grad, grad)
