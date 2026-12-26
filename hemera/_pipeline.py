"""One forward / one backward per stage, using the existing stream queues."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import dataclass
from queue import Queue
from time import perf_counter_ns

from . import _reverse, nn, profiler
from ._activation import expand, receive, send
from .streams import StreamTensor
from .tensor import _record, _shape, no_grad


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Detached mean loss and host-side measurements for one accumulation window."""

    loss: StreamTensor[()]
    microbatches: int
    peak_saved: tuple[int, ...]
    busy_ns: tuple[int, ...]
    elapsed_ns: int
    overlap_ns: int
    peak_concurrency: int
    stage_wait_ns: tuple[int, ...]
    payload_wait_ns: tuple[int, ...]
    drain_ns: tuple[int, ...]

    def summary(self) -> dict:
        return dict(
            schedule="1f1b",
            microbatches=self.microbatches,
            peak_saved=self.peak_saved,
            busy_ns=self.busy_ns,
            elapsed_ns=self.elapsed_ns,
            overlap_ns=self.overlap_ns,
            peak_concurrency=self.peak_concurrency,
            stage_wait_ns=self.stage_wait_ns,
            payload_wait_ns=self.payload_wait_ns,
            drain_ns=self.drain_ns,
            slowest_stage=max(range(len(self.busy_ns)), key=self.busy_ns.__getitem__),
        )


def _schedule(rank, stages, count, tied, window_size=None):
    # A tied head adds one logical stage on rank zero. Run it before
    # the next forward so the last rank can start its backward pass.
    warmup = min(count, stages - 1 - rank + int(tied))
    if window_size is not None:
        warmup = min(warmup, window_size - 1)
    for i in range(warmup):
        yield "forward", i
    for i in range(count):
        if tied and rank == 0:
            yield "head", i
        if i + warmup < count:
            yield "forward", i + warmup
        yield "backward", i


def _overlap(stages):
    # Integrate the union of intervals with two or more host workers busy.
    # Touching intervals do not overlap, even at the same clock tick.
    events = []
    for stage in stages:
        for start, end in stage.spans:
            events.extend(((start, 1), (end, -1)))
    active = peak = overlap = last = 0
    for now, delta in sorted(events):
        if active >= 2:
            overlap += now - last
        active += delta
        peak = max(peak, active)
        last = now
    return overlap, peak


class _Stage:
    def __init__(self, model, rank, batches, valid, activations, gradients):
        self.model = model
        self.dtype = model._storage_dtype()
        self.rank = rank
        self.group = model._stage_groups[rank]
        self.stream = self.group[0]
        self.size = len(model._stage_groups)
        self.weights = model._frozen or model._weights
        self.batches = batches
        self.valid = valid
        self.tied = model.config.tie_embeddings
        self.activations = activations
        self.gradients = gradients
        self.saved = {}
        self.peak_saved = 0
        self.spans = []
        self.stage_wait_ns = self.payload_wait_ns = self.drain_ns = 0
        self.forward_bytes = self.backward_bytes = 0
        self.loss = None
        # Keep all new contributions private until every stage has succeeded.
        self.partial = {}
        self.grads = {
            p: p.grad for p in model.parameters() if p._stream in self.group and p.grad is not None
        }

    def _send(self, value, i, *, backward=False):
        size = value.numel() * self.dtype.itemsize
        dst = (self.rank + (-1 if backward else 1)) % self.size
        with profiler.record_function(
            "stage gradient" if backward else "stage activation",
            category="stream",
            source_rank=self.rank,
            destination_rank=dst,
            payload_bytes=size,
            storage_dtype=str(self.dtype),
            microbatch=i,
        ):
            # The stream leases this buffer until its download finishes.
            # Continue scheduling this stage while the receiver waits.
            payload = send(value, self.dtype)
        if backward:
            self.backward_bytes += size
            self.gradients[dst].put((i, payload))
        else:
            self.forward_bytes += size
            self.activations[dst].put((i, payload))

    def _objective(self, x, i):
        targets = self.batches[i][1]
        hidden = nn.rms_norm(expand(x), self.weights["norm.weight"])
        loss = self.model._loss_from_hidden(hidden, targets)
        scaled = loss * (targets._slot.valid_tokens / self.valid)
        # Retain only a detached scalar, never the accumulated forward graphs.
        with no_grad():
            self.loss = scaled * 1.0 if self.loss is None else self.loss + scaled
        return scaled

    def _forward(self, i, payload):
        if self.rank == 0:
            boundary = None
            x = self.model._embed(self.batches[i][0])
        else:
            boundary = x = receive(self.stream, payload, requires_grad=True)
        out = self.model._stage_blocks(self.rank, x)
        if self.rank == self.size - 1 and not self.tied:
            out = self._objective(out, i)
        else:
            self._send(out, i)
        self.saved[i] = boundary, out
        self.peak_saved = max(self.peak_saved, len(self.saved))

    def _head(self, i, payload):
        boundary = receive(self.stream, payload, requires_grad=True)
        _reverse.backward(self._objective(boundary, i), None, into=self.partial)
        self._send(self.partial.pop(boundary), i, backward=True)

    def _backward(self, i, payload):
        boundary, out = self.saved.pop(i)
        seed = receive(self.stream, payload, backward=True) if payload is not None else None
        _reverse.backward(out, seed, into=self.partial)
        if boundary is not None:
            self._send(self.partial.pop(boundary), i, backward=True)
        # The tied embedding's projection and gather contributions are now
        # combined in the same order as a single sequential backward.
        with no_grad():
            for p, grad in self.partial.items():
                self.grads[p] = self.grads[p] + grad if p in self.grads else grad
            self.partial.clear()

    def run(self, window_size):
        for action, i in _schedule(self.rank, self.size, len(self.batches), self.tied, window_size):
            incoming = None
            if action == "head" or (action == "forward" and self.rank):
                incoming = self.activations[self.rank]
            elif action == "backward" and (self.tied or self.rank < self.size - 1):
                incoming = self.gradients[self.rank]
            payload = None
            if incoming is not None:
                waiting = perf_counter_ns()
                index, ready = incoming.get()
                received = perf_counter_ns()
                self.stage_wait_ns += received - waiting
                if index != i:
                    raise RuntimeError("Out-of-order pipeline transfer")
                payload = ready.wait()
                self.payload_wait_ns += perf_counter_ns() - received
                del ready
            start = perf_counter_ns()
            with profiler.record_function(
                "pipeline " + action,
                category="pipeline",
                stage=self.rank,
                microbatch=i,
                device=str(self.stream.device),
            ):
                if action == "forward":
                    self._forward(i, payload)
                elif action == "head":
                    self._head(i, payload)
                else:
                    self._backward(i, payload)
            self.spans.append((start, perf_counter_ns()))
        start = perf_counter_ns()
        for stream in self.group:
            stream.synchronize()
        self.drain_ns = perf_counter_ns() - start


def pipeline_backward(model, microbatches, window_size=None):
    if window_size is not None and (type(window_size) is not int or window_size < 2):
        raise ValueError("Pipeline window must be at least two")
    if not _record.get():
        raise RuntimeError("Pipeline training requires gradient recording")
    batches = tuple(microbatches)
    if not batches:
        raise ValueError("Expected at least one microbatch")
    valid = 0
    for ids, targets in batches:
        model._validate_batch(ids, targets)
        parts = getattr(model, "parts", ())
        hidden = max((p.hidden[1] - p.hidden[0] for p in parts), default=model.config.hidden)
        for width in (model.config.width, hidden):
            _shape((*ids.shape, width))
        valid += targets._slot.valid_tokens
    versions = {p: p._version for p in model.parameters()}
    for p in versions:
        p._check_live()
        if p.grad is not None:
            p.grad._check_live()
    if model.checkpoint_blocks:
        model._buffers(0)  # Populate the shared read-only index before launching workers.
    size = len(model._stage_groups)
    activations = [Queue() for _ in range(size)]
    gradients = [Queue() for _ in range(size)]
    stages = [_Stage(model, r, batches, valid, activations, gradients) for r in range(size)]
    start = perf_counter_ns()
    with ThreadPoolExecutor(size, thread_name_prefix="hemera-stage") as pool:
        try:
            workers = [pool.submit(copy_context().run, stage.run, window_size) for stage in stages]
            for worker in as_completed(workers):
                worker.result()
        except BaseException:
            # Wake senders and receivers before joining the other workers.
            for channel in activations + gradients:
                channel.shutdown(immediate=True)
            raise
    elapsed = perf_counter_ns() - start
    for p, version in versions.items():
        p._check_live()
        if p._version != version:
            raise RuntimeError("A parameter changed during pipeline execution")
    overlap, peak = _overlap(stages)
    for stage in stages:
        for p, grad in stage.grads.items():
            p._grad = grad
        model.forward_bytes += stage.forward_bytes
        model.backward_bytes += stage.backward_bytes
    return PipelineResult(
        stages[model._output_rank].loss,
        len(batches),
        tuple(stage.peak_saved for stage in stages),
        tuple(sum(b - a for a, b in stage.spans) for stage in stages),
        elapsed,
        overlap,
        peak,
        tuple(stage.stage_wait_ns for stage in stages),
        tuple(stage.payload_wait_ns for stage in stages),
        tuple(stage.drain_ns for stage in stages),
    )
