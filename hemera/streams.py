"""Bounded asynchronous execution for explicit buffers, with one owner per stream."""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import os
from threading import Condition, Lock
from typing import Self, cast
from weakref import finalize

from . import _native
from .devices import CPU, METAL, Device, DeviceError, DeviceTensor, _BufferTensor, upload
from .dtypes import DType, float16, float32, encode
from .tensor import Tensor, _backend, _leaf, _mixed, no_grad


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
        return _leaf(slot.shape, slot.data._read()[:])
    return slot.data.cpu()


class StreamTensor[*Dims](_BufferTensor[*Dims]):
    """A stream-owned buffer. Enqueue operations directly without waiting for its producer."""
    __slots__ = ("_shape", "_half", "_stream", "_slot", "_release", "__weakref__")

    def __new__(cls):
        raise TypeError("Use Stream.upload() to create a stream tensor")

    @classmethod
    def _owned(cls, stream, slot):
        obj = object.__new__(cls)
        obj._shape, obj._half = slot.shape, slot.dtype == float16
        obj._stream, obj._slot = stream, slot
        obj._release = finalize(obj, stream._release, slot)
        return obj

    @property
    def device(self) -> Device:
        return self._stream.device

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

    def copy_(self, x: Tensor[*Dims]) -> Self:
        """Queue an upload after all prior uses of this allocation."""
        self._check_live()
        if not isinstance(x, Tensor) or x.shape != self.shape:
            raise ValueError(f"Expected a host tensor of shape {self.shape}")
        self._stream._submit("upload", _copy, (self._slot, self.device, _snapshot(x)), write=self._slot)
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
        if dest is None:
            dest = self._stream._new(shape, float32)
        self._stream._submit("compute", _multiply, (self._slot, other._slot, dest._slot, flags, alpha, beta),
                             reads=(self._slot, other._slot), write=dest._slot)
        return dest


class Stream:
    """Host submission with independent upload, compute and download workers."""
    def __init__(self, device: str, *, max_pending: int = 32, pool_bytes: int = 64 << 20):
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
        self._pool = {}
        self._capacity, self._budget = max_pending, pool_bytes
        self._submitted = self._completed = self._peak = self._reuses = self._pooled = 0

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
            return StreamStats(self._submitted, self._completed, self._peak, self._reuses, self._pooled)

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

    def upload[*Dims](self, x: Tensor[*Dims], *, dtype: DType | str | None = None) -> StreamTensor[*Dims]:
        self._check()
        if not isinstance(x, Tensor):
            raise TypeError("Expected a host tensor")
        precision = x.dtype if dtype is None else DType(dtype)
        if precision not in (float16, float32):
            raise DeviceError("Stream storage requires float16 or float32")
        values = _snapshot(x)
        result = self._new(x.shape, precision)
        self._submit("upload", _copy, (result._slot, self.device, values), write=result._slot)
        return cast(StreamTensor[*Dims], result)

    def _new(self, shape, dtype):
        with self._cv:
            self._check()
            size = math.prod(shape) * dtype.itemsize
            if self.device.backend == "webgpu":
                size += (-size) % 4
            slot = _Slot(shape, dtype, size)
            self._slots.add(slot)
            return StreamTensor._owned(self, slot)

    def _release(self, slot):
        if self._pid == os.getpid():
            with self._cv:
                slot.closed = True
                self._retire(slot)

    def _retire(self, slot):
        if not slot.closed or slot.uses:
            return
        self._slots.discard(slot)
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
            self._cv.wait_for(lambda: self.closed or self._failure is not None or
                              self._submitted - self._completed < self._capacity)
            self._check()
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
            self._workers[lane].submit(self._execute, ticket, deps, used, write, work, args)
            for s in used:
                s.uses += 1
                if s is write:
                    s.writer = ticket
                else:
                    s.readers.add(ticket)
            self._submitted += 1
            self._peak = max(self._peak, self._submitted - self._completed)
            return Event(ticket)

    def _execute(self, ticket, deps, used, write, work, args):
        error = result = None
        try:
            for dependency in deps:
                dependency.result()
            with self._cv:
                if write is not None and write.data is None:
                    key = (write.shape, write.dtype)
                    if cached := self._pool.get(key):
                        write.data = cached.pop()
                        if not cached:
                            del self._pool[key]
                        self._reuses += 1
                        self._pooled -= write.nbytes
            with _backend.set("reference"), _mixed.set(False), no_grad():
                result = work(*args)
                if write is not None and isinstance(write.data, DeviceTensor):
                    write.data._synchronize()
        except BaseException as exc:
            error = exc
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
