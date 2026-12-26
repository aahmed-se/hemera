"""Bounded asynchronous execution for explicit buffers, with one owner per stream."""
from array import array
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import os
from threading import Condition, Lock
from typing import Self, cast
from weakref import finalize

from . import _native, _reverse, profiler
from time import perf_counter_ns
from ._kernels import Op
from .devices import CPU, METAL, Device, DeviceError, DeviceTensor, _BufferTensor, require_same_device, upload
from .dtypes import DType, float16, float32, int32, int64, uint8, encode
from .tensor import Tensor, _backend, _leaf, _mixed, _record, _shape, no_grad
from .quantization import QuantizedWeight, _layout


class Event[T]:
    """A process-local completion. Cancelling an await leaves the submitted work intact."""
    __slots__ = ("_future", "_pid")

    def __init__(self, future: Future[T]):
        self._future = future
        self._pid = os.getpid()

    def _check(self):
        if self._pid != os.getpid():
            raise RuntimeError("Cannot use an event from another process")

    def done(self) -> bool:
        self._check()
        return self._future.done()

    def wait(self, timeout: float | None = None) -> T:
        self._check()
        return self._future.result(timeout)

    def __await__(self):
        import asyncio
        self._check()
        return asyncio.shield(asyncio.wrap_future(self._future)).__await__()


@dataclass(frozen=True, slots=True)
class StreamStats:
    submitted: int
    completed: int
    peak_pending: int
    reuses: int
    pooled_bytes: int
    downloads: int = 0
    uploads: int = 0
    upload_bytes: int = 0
    download_bytes: int = 0
    webgpu_submissions: int = 0
    live_bytes: int = 0
    peak_live_bytes: int = 0
    submission_ns: int = 0
    capacity_wait_ns: int = 0
    transfer_ns: int = 0
    fence_ns: int = 0
    compute_ns: int = 0

    def timing_since(self, earlier):
        """Host timing deltas for a stream created with timing=True."""
        return {key: getattr(self,key)-getattr(earlier,key) for key in
                ("submission_ns", "capacity_wait_ns", "transfer_ns", "fence_ns", "compute_ns")}


@dataclass(eq=False, slots=True)
class _Slot:
    shape: tuple[int, ...]
    dtype: DType
    nbytes: int
    data: Tensor | DeviceTensor | None = None
    writer: Future | None = None
    readers: set[Future] = field(default_factory=set)
    uses: int = 0
    closed: bool = False
    max_id: int = -1
    valid_tokens: int = 0


def _snapshot(x: Tensor):
    if not isinstance(x, Tensor) or x.requires_grad or not x.dtype.is_floating_point:
        raise DeviceError("Expected an untracked floating-point CPU tensor. Detach tracked values first")
    # Pin a logical snapshot, including views of mutable external storage.
    return x._read()[:]


def _copy(slot, device, values):
    if device == CPU:
        data = encode(values, slot.dtype)
        if slot.data is None:
            slot.data = _leaf(slot.shape, data, dtype=slot.dtype)
        else:
            slot.data._packed()[:] = data
    elif slot.dtype == int32:
        # Both GPU transports copy bytes through their four-byte buffer ABI.
        # Keep the integer bit patterns intact, including the -100 sentinel.
        raw = array("f")
        raw.frombytes(memoryview(values).cast("B"))
        if slot.data is None:
            slot.data = upload(_leaf(slot.shape, raw), device)
        else:
            slot.data._overwrite(raw)
    elif slot.data is None:
        slot.data = upload(_leaf(slot.shape, values), device, dtype=slot.dtype)
    else:
        slot.data._overwrite(values)


def _multiply(left, right, dest, flags, alpha, beta):
    a, b = left.data, right.data
    ta, tb = bool(flags & 1), bool(flags & 2)
    if isinstance(a, Tensor):
        product = (a.mT if ta else a) @ (b.mT if tb else b)
        if alpha != 1:
            product = product * alpha
        if beta:
            product = product + dest.data * beta
        if dest.data is None:
            dest.data = product
        else:
            dest.data._packed()[:] = product._read()
    elif dest.data is None:
        dest.data = a.matmul(b, transpose_left=ta, transpose_right=tb)
    else:
        dest.data.addmm_(a, b, transpose_left=ta, transpose_right=tb, alpha=alpha, beta=beta)


def _download(slot) -> Tensor:
    if isinstance(slot.data, Tensor):
        if slot.dtype == int32:
            return _leaf(slot.shape, slot.data._packed()[:], dtype=int32)
        return _leaf(slot.shape, slot.data._read()[:])
    if slot.dtype == int32:
        ids = array("i")
        ids.frombytes(memoryview(slot.data.cpu()._packed()).cast("B"))
        return _leaf(slot.shape, ids, dtype=int32)
    return slot.data.cpu()


class StreamTensor[*Dims](_BufferTensor[*Dims]):
    """A stream-owned buffer. Enqueue operations directly without waiting for its producer."""
    __slots__ = ("_shape", "_half", "_stream", "_slot", "_release", "__weakref__",
                 "_node", "_tracked", "_grad", "_version", "_shard_group")
    _stream: Stream
    _node: _reverse.Node | None
    _tracked: bool
    _grad: StreamTensor[*Dims] | None
    _version: int
    _shard_group: object | None

    def __new__(cls):
        raise TypeError("Use Stream.upload() to create a stream tensor")

    @classmethod
    def _owned(cls, stream, slot):
        obj = object.__new__(cls)
        obj._shape, obj._half = slot.shape, slot.dtype == float16
        obj._stream, obj._slot = stream, slot
        obj._node = obj._grad = obj._shard_group = None
        obj._tracked, obj._version = False, 0
        obj._release = finalize(obj, stream._release, slot)
        return obj

    @property
    def device(self) -> Device:
        return self._stream.device

    @property
    def dtype(self) -> DType:
        return self._slot.dtype

    @property
    def _owner(self):
        return self._stream

    @property
    def closed(self) -> bool:
        return self._slot.closed or self._stream.closed

    @property
    def event(self) -> Event[None]:
        """Completion of the last write submitted so far."""
        self._stream._check_pid()
        return Event(self._slot.writer)

    def wait(self, timeout: float | None = None) -> Self:
        self._check_live()
        self.event.wait(timeout)
        return self

    def close(self) -> None:
        self._release()
        self._grad = self._node = None

    @property
    def requires_grad(self) -> bool:
        return self._tracked

    @property
    def is_leaf(self) -> bool:
        return self._node is None

    @property
    def grad(self) -> StreamTensor[*Dims] | None:
        return self._grad

    def zero_grad(self) -> None:
        self._grad = None

    def backward(self, gradient=None) -> None:
        """Queue the reverse pass and accumulate FP32 gradients on tracked leaves."""
        _reverse.backward(self, gradient)

    def _adopt(self, value):
        # The old slot stays leased by all queued reads, including the update.
        # The replacement is a private, untracked temporary owned by the optimizer.
        value._release.detach()
        self._release()
        self._slot = value._slot
        self._release = finalize(self, self._stream._release, self._slot)
        self._version += 1

    def __add__(self, other):
        return _reverse.linear(self, other)

    def __sub__(self, other):
        return _reverse.linear(self, other, 1., -1.)

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return _reverse.scale(self, other)
        require_same_device(self, other)
        if self.shape != other.shape:
            raise ValueError("Stream multiplication expects equal shapes")
        return _reverse.apply(self._stream, Op.MUL, self.shape, (self, other))

    __rmul__ = __mul__

    def square(self):
        return self * self

    def sigmoid(self):
        return _reverse.apply(self._stream, Op.SIGMOID, self.shape, (self,))

    def silu(self):
        return self * self.sigmoid()

    def gather_rows(self, indices):
        """Look up a resident FP32 embedding table using integer stream IDs."""
        return _reverse.embedding(self, indices)

    def exp(self):
        return _reverse.apply(self._stream, Op.EXP, self.shape, (self,))

    def log_softmax(self, dim=-1):
        if not self.ndim or dim not in (-1, self.ndim - 1):
            raise ValueError("log_softmax supports only the final axis")
        return _reverse.apply(self._stream, Op.LOGSM, self.shape, (self,))

    def softmax(self, dim=-1):
        return self.log_softmax(dim).exp()

    def sum(self):
        return _reverse.apply(self._stream, Op.ROW_SUM, (), (self,), layout=(1, self.numel()))

    def mean(self):
        return self.sum() * (1.0 / self.numel())

    def copy_(self, x: Tensor[*Dims]) -> Self:
        """Queue an upload after all prior uses of this allocation."""
        self._check_live()
        if self.dtype == int32:
            raise DeviceError("Token buffers are immutable. Submit a fresh batch with stream.tokens()")
        if self.requires_grad and (not self.is_leaf or _record.get()):
            raise RuntimeError("Use no_grad() to replace a stream parameter")
        if not isinstance(x, Tensor) or x.shape != self.shape:
            raise ValueError(f"Expected a host tensor of shape {self.shape}")
        self._stream._submit("upload", _copy, (self._slot, self.device, _snapshot(x)), write=self._slot)
        self._version += 1
        return self

    def cpu_async(self) -> Event[Tensor[*Dims]]:
        self._check_live()
        return self._stream._submit("download", _download, (self._slot,), reads=(self._slot,))

    def cpu(self) -> Tensor[*Dims]:
        return self.cpu_async().wait()

    def matmul(self, other, *, transpose_left=False, transpose_right=False) -> StreamTensor:
        return cast(StreamTensor, super().matmul(other, transpose_left=transpose_left,
                                                 transpose_right=transpose_right))

    __matmul__ = matmul

    def _dispatch(self, other, shape, flags, dest, alpha, beta):
        alpha, beta = float(alpha), float(beta)
        if not all(math.isfinite(x) and abs(x) <= 3.40282347e38 for x in (alpha, beta)):
            raise ValueError("Expected finite FP32 coefficients")
        fresh = dest is None
        if not fresh and (dest.requires_grad or (_record.get() and (self.requires_grad or other.requires_grad))):
            raise RuntimeError("Use matmul for tracked products. addmm_ needs an untracked destination")
        if _record.get() and (self.requires_grad or other.requires_grad):
            if min(self.ndim, other.ndim) > 2 and self.shape[:-2] != other.shape[:-2]:
                raise ValueError("Tracked matmul needs identical batch axes or a shared 2D matrix")
        if fresh and _mixed.get() and self.dtype == float32:
            # Record the rounded versions, so the backward products reuse
            # exactly the operands of the forward while keeping FP32 adjoints.
            bf = _mixed.get() == "bfloat16"
            with _mixed.set(False):
                a = _reverse.apply(self._stream, _reverse.Op.ROUND16, self.shape, (self,), (bf,))
                b = a if self is other else _reverse.apply(self._stream, _reverse.Op.ROUND16,
                                                           other.shape, (other,), (bf,))
                return a._dispatch(b, shape, flags, None, alpha, beta)
        if fresh:
            dest = self._stream._new(shape, float32)
        self._stream._submit("compute", _multiply, (self._slot, other._slot, dest._slot, flags, alpha, beta),
                             reads=(self._slot, other._slot), write=dest._slot)
        if fresh:
            return _reverse.record(dest, "matmul", (self, other), (bool(flags & 1), bool(flags & 2)))
        dest._version += 1
        return dest


class PackedProjection:
    """Immutable row-block matrix on one stream, with an input derivative only."""

    __slots__ = ("_shape", "_kind", "_block", "_codes", "_scales")

    def __init__(self, stream, weight: QuantizedWeight):
        if not isinstance(weight, QuantizedWeight):
            raise TypeError("Expected a packed QuantizedWeight")
        self._shape = weight.shape
        self._kind = _layout(weight.format, weight.block_size)
        self._block = weight.block_size
        # Transport raw bytes in four-byte words. Row boundaries are never
        # padded. Preserve every bit pattern, including FP32 NaN payloads.
        raw = array("i")
        raw.frombytes(weight.codes + bytes(-len(weight.codes) % 4))
        self._codes = stream._new((len(raw),), int32)
        slot = self._codes._slot
        stream._submit("upload", _copy, (slot, stream.device, raw), write=slot)
        self._scales = stream.upload(_leaf((len(weight.scales),), array("f", weight.scales)))

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def nbytes(self) -> int:
        return self._codes.nbytes + self._scales.nbytes

    def linear[*Batch](self, x: StreamTensor[*Batch, int]) -> StreamTensor[*Batch, int]:
        if not isinstance(x, StreamTensor) or not x.ndim or x.shape[-1] != self.shape[1]:
            raise ValueError(f"Expected a stream activation with final dimension {self.shape[1]}")
        shape = _shape((*x.shape[:-1], self.shape[0]))
        return _reverse.apply(x._stream, Op.PACKED, shape, (x, self._codes, self._scales),
                              (self.shape[1], self._kind, self._block))


class Stream:
    """Host submission with independent upload, compute and download workers."""
    def __init__(self, device: str, *, max_pending: int = 32, pool_bytes: int = 64 << 20,
                 webgpu_batch_size: int = 1, live_budget_bytes: int | None = None,
                 timing: bool = False):
        if live_budget_bytes is not None and (type(live_budget_bytes) is not int or live_budget_bytes < 1):
            raise ValueError("Expected a positive per-stream byte budget")
        self.live_budget_bytes = live_budget_bytes
        self._timing = timing
        self._submission_ns = self._capacity_wait_ns = self._transfer_ns = self._fence_ns = self._compute_ns = 0
        if type(webgpu_batch_size) is not int or webgpu_batch_size < 1:
            raise ValueError("Expected a positive WebGPU command batch size")
        self._batch_size = webgpu_batch_size
        self._pending_group = None
        self._webgpu_submissions = 0
        if type(max_pending) is not int or max_pending < 1 or type(pool_bytes) is not int or pool_bytes < 0:
            raise ValueError("Expected a positive max_pending and a nonnegative pool_bytes")
        self._device = Device(device).resolve()
        if self.device == METAL and not _native.HAS_METAL:
            raise DeviceError("Metal is unavailable on this device")
        self._pid = os.getpid()
        self._cv = Condition()
        self._close_lock = Lock()
        self._closed = False
        self._failure = None
        self._workers = {kind: ThreadPoolExecutor(1, thread_name_prefix=f"hemera-{kind}")
                         for kind in ("upload", "compute", "download")}
        self._slots = set()
        self._live_bytes = self._peak_live_bytes = 0
        self._pool = {}
        self._capacity, self._budget = max_pending, pool_bytes
        self._uploads = self._upload_bytes = self._download_bytes = 0
        self._submitted = self._completed = self._peak = self._reuses = self._pooled = self._downloads = 0

    @property
    def device(self) -> Device:
        return self._device

    @property
    def closed(self) -> bool:
        return self._closed or self._pid != os.getpid()

    @property
    def stats(self) -> StreamStats:
        self._check_pid()
        with self._cv:
            return StreamStats(self._submitted, self._completed, self._peak, self._reuses,
                               self._pooled, self._downloads, self._uploads,
                               self._upload_bytes, self._download_bytes, self._webgpu_submissions,
                               self._live_bytes, self._peak_live_bytes, self._submission_ns,
                               self._capacity_wait_ns, self._transfer_ns, self._fence_ns, self._compute_ns)

    def reset_peak_memory_stats(self) -> None:
        """Start a new measurement at the live stream payload, including queued uses."""
        self._check_pid()
        with self._cv:
            self._check()
            self._peak_live_bytes = self._live_bytes

    def _check_pid(self):
        if self._pid != os.getpid():
            raise RuntimeError("Cannot use a stream from another process")

    def _check(self):
        if self.closed:
            raise RuntimeError("Closed or foreign stream")
        if self._failure is not None:
            raise self._failure

    def __enter__(self) -> Self:
        self._check()
        return self

    def __exit__(self, kind, value, traceback):
        try:
            self.close()
        except BaseException:
            if kind is None:
                raise

    def parameter[*Dims](self, x: Tensor[*Dims]) -> StreamTensor[*Dims]:
        """Create a trainable FP32 leaf from an untracked CPU snapshot."""
        return self.upload(x, dtype=float32, requires_grad=True)

    def packed(self, weight: QuantizedWeight) -> PackedProjection:
        """Upload the packed codes and scales of a frozen projection once."""
        return PackedProjection(self, weight)

    def tokens[*Dims](self, ids: Tensor[*Dims]) -> StreamTensor[*Dims]:
        """Snapshot integer token IDs and validate bounds before device submission."""
        self._check()
        if not isinstance(ids, Tensor) or ids.dtype not in (int32, int64, uint8) or ids.requires_grad:
            raise DeviceError("Expected untracked int32, int64 or uint8 host token IDs")
        values = ids._packed()[:]
        largest = max(values)
        if largest >= 1 << 24 or any(t < 0 and t != -100 for t in values):
            raise ValueError("Expected token IDs in [0, 2**24) or the ignore label -100")
        result = self._new(ids.shape, int32)
        slot = result._slot
        slot.max_id = largest
        slot.valid_tokens = len(values) - values.count(-100)
        self._submit("upload", _copy, (slot, self.device, array("i", values)), write=slot)
        return cast(StreamTensor[*Dims], result)

    def upload[*Dims](self, x: Tensor[*Dims], *, dtype: DType | str | None = None,
                      requires_grad: bool = False) -> StreamTensor[*Dims]:
        self._check()
        if not isinstance(x, Tensor):
            raise TypeError("Expected a host tensor")
        precision = x.dtype if dtype is None else DType(dtype)
        if requires_grad is False and (precision == int32 or (dtype is None and precision in (int64, uint8))):
            return self.tokens(x)
        if precision not in (float16, float32):
            raise DeviceError("Expected FP16 or FP32 data, or integer IDs for stream.tokens()")
        if type(requires_grad) is not bool or (requires_grad and precision != float32):
            raise DeviceError("Stream gradients require FP32 storage and a boolean requires_grad flag")
        values = _snapshot(x)
        result = self._new(x.shape, precision)
        result._tracked = requires_grad
        self._submit("upload", _copy, (result._slot, self.device, values), write=result._slot)
        return cast(StreamTensor[*Dims], result)

    def _new(self, shape, dtype):
        with self._cv:
            self._check()
            size = math.prod(shape) * dtype.itemsize
            if self.device.backend == "webgpu":
                size += (-size) % 4
            if self.live_budget_bytes is not None and self._live_bytes + size > self.live_budget_bytes:
                raise MemoryError(f"Stream {self.device} would exceed its {self.live_budget_bytes}-byte live budget")
            slot = _Slot(shape, dtype, size)
            self._slots.add(slot)
            self._live_bytes += size
            self._peak_live_bytes = max(self._peak_live_bytes, self._live_bytes)
            return StreamTensor._owned(self, slot)

    def _release(self, slot):
        if self._pid == os.getpid():
            with self._cv:
                slot.closed = True
                self._retire(slot)

    def _retire(self, slot):
        if not slot.closed or slot.uses or slot not in self._slots:
            return
        self._slots.remove(slot)
        self._live_bytes -= slot.nbytes
        data, slot.data = slot.data, None
        if data is None:
            return
        if not self._closed and self._failure is None and self._pooled + slot.nbytes <= self._budget:
            self._pool.setdefault((slot.shape, slot.dtype), []).append(data)
            self._pooled += slot.nbytes
        elif isinstance(data, DeviceTensor):
            data.close()

    def _submit(self, lane, work, args, *, reads=(), write=None):
        self._check_pid()
        with self._cv:
            start = perf_counter_ns() if self._timing else 0
            self._cv.wait_for(lambda: self.closed or self._failure is not None or
                              self._submitted - self._completed < self._capacity)
            self._check()
            submit = perf_counter_ns() if self._timing else 0
            used = set(reads)
            if write is not None:
                used.add(write)
            if any(s.closed for s in used):
                raise RuntimeError("Buffer closed during submission")
            # Every edge points to an earlier submission. FIFO workers cannot
            # block on a later command in their own lane.
            deps = {s.writer for s in used if s.writer is not None}
            if write is not None:
                deps.update(write.readers)
            ticket = Future()
            trace = profiler._instant()
            record = None
            if trace:
                label = args[1].name.lower() if len(args) > 1 and isinstance(args[1], Op) else work.__name__.lstrip("_")
                fields = dict(device=str(self.device), lane=lane, dependencies=len(deps),
                              bytes_written=write.nbytes if write else 0, queue_depth=self._submitted-self._completed)
                if write and trace.shapes:
                    fields["shape"] = write.shape
                if lane == "download":
                    fields["bytes_read"] = args[0].nbytes
                record = (trace, label, fields, perf_counter_ns())
            job = ticket, deps, used, write, work, args, record
            if lane == "compute" and self.device.backend == "webgpu":
                if self._batch_size > 1:
                    self._enqueue_group(job)
                else:
                    self._workers[lane].submit(self._execute, *job)
                    self._webgpu_submissions += 1
            else:
                # A transfer can read a result or replace a buffer. Seal the
                # previous compute group so every external dependency of a
                # group is strictly older than its first command.
                self._pending_group = None
                self._workers[lane].submit(self._execute, *job)
            for s in used:
                s.uses += 1
                if s is write:
                    s.writer = ticket
                else:
                    s.readers.add(ticket)
            self._submitted += 1
            if lane == "download":
                self._downloads += 1
                self._download_bytes += args[0].nbytes
            elif lane == "upload":
                assert write is not None
                self._uploads += 1
                self._upload_bytes += write.nbytes
            self._peak = max(self._peak, self._submitted - self._completed)
            if self._timing:
                self._capacity_wait_ns += submit - start
                self._submission_ns += perf_counter_ns() - submit
            return Event(ticket)

    def _checkout(self, write):
        with self._cv:
            if write is not None and write.data is None:
                key = (write.shape, write.dtype)
                if cached := self._pool.get(key):
                    write.data = cached.pop()
                    if not cached:
                        del self._pool[key]
                    self._reuses += 1
                    self._pooled -= write.nbytes

    def _enqueue_group(self, job):
        """Append only while the worker has not started recording this command buffer."""
        ticket = job[0]
        group = self._pending_group
        if group is None or len(group[0]) >= self._batch_size:
            group = self._pending_group = ([], set())
            self._workers["compute"].submit(self._execute_group, group)
            self._webgpu_submissions += 1
        group[0].append(job)
        group[1].add(ticket)

    def _execute_group(self, group):
        with self._cv:
            if self._pending_group is group:
                self._pending_group = None
        jobs, internal = group
        error = None
        started = perf_counter_ns()
        try:
            from .webgpu import _get_engine
            # Resolve all outside dependencies and pool leases before acquiring
            # the engine lock. Passes within the encoder are ordered by WebGPU.
            for _, deps, _, write, *_ in jobs:
                for dependency in deps - internal:
                    dependency.result()
                self._checkout(write)
            engine = _get_engine(self.device.backend, self.device.adapter_index)
            encoding = perf_counter_ns() if self._timing else 0
            with _backend.set("reference"), _mixed.set(False), no_grad(), engine.compute_batch():
                for _, _, _, _, work, args, record in jobs:
                    queued = perf_counter_ns() if record else 0
                    work(*args)
                    if record:
                        trace, label, fields, submitted = record
                        fields.update(lane="encode", queue_us=(queued-submitted)/1000)
                        trace._complete(label, "stream", queued, perf_counter_ns(), fields)
                fence = perf_counter_ns() if self._timing else 0
            if self._timing:
                end = perf_counter_ns()
                with self._cv:
                    self._compute_ns += fence - encoding
                    self._fence_ns += end - fence
        except BaseException as exc:
            error = exc
        # Mark all outputs complete only after the shared device fence.
        capture = next((job[-1] for job in jobs if job[-1]), None)
        if capture:
            fields = dict(device=str(self.device), lane="compute", commands=len(jobs))
            if error is not None:
                fields["error"] = type(error).__name__
            capture[0]._complete("WebGPU batch", "stream", started, perf_counter_ns(), fields)
        for ticket, _, used, *_ in jobs:
            self._finish(ticket, used, None, error)

    def _execute(self, ticket, deps, used, write, work, args, record=None):
        error = result = None
        started = ready = perf_counter_ns() if record else 0
        try:
            for dependency in deps:
                dependency.result()
            if record:
                ready = perf_counter_ns()
            self._checkout(write)
            with _backend.set("reference"), _mixed.set(False), no_grad():
                begin = perf_counter_ns() if self._timing else 0
                result = work(*args)
                fence = perf_counter_ns() if self._timing else 0
                if write is not None and isinstance(write.data, DeviceTensor):
                    write.data._synchronize()
                if self._timing:
                    end = perf_counter_ns()
                    with self._cv:
                        if work is _copy or work is _download:
                            self._transfer_ns += fence - begin
                        else:
                            self._compute_ns += fence - begin
                        self._fence_ns += end - fence
        except BaseException as exc:
            error = exc
        if record:
            trace, label, fields, submitted = record
            fields.update(queue_us=(started-submitted)/1000, dependency_us=(ready-started)/1000)
            if error is not None:
                fields["error"] = type(error).__name__
            trace._complete(label, "stream", ready, perf_counter_ns(), fields)
        self._finish(ticket, used, result, error)

    def _finish(self, ticket, used, result, error):
        with self._cv:
            if error is not None and self._failure is None:
                self._failure = error
            for s in used:
                s.uses -= 1
                s.readers.discard(ticket)
                try:
                    self._retire(s)
                except BaseException as exc:
                    # Signal every dependent even if the driver rejects a release.
                    if error is None:
                        error = exc
                    if self._failure is None:
                        self._failure = exc
            self._completed += 1
            if error is None:
                ticket.set_result(result)
            else:
                ticket.set_exception(error)
            self._cv.notify_all()

    def synchronize(self) -> None:
        """Drain outstanding work and report the first command failure."""
        self._check_pid()
        with self._cv:
            self._cv.wait_for(lambda: self._completed == self._submitted)
            if self._failure is not None:
                raise self._failure

    def close(self) -> None:
        self._check_pid()
        # A second caller must not return while the first is draining work.
        with self._close_lock:
            self._shutdown()

    def _shutdown(self):
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._cv.notify_all()
        try:
            self.synchronize()
        finally:
            for worker in self._workers.values():
                worker.shutdown()
            with self._cv:
                for slot in tuple(self._slots):
                    slot.closed = True
                    self._retire(slot)
                self._pool.clear()
                self._pooled = 0
