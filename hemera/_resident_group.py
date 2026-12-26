"""Synchronous resident replicas on Hemera's connected process groups."""

import hashlib
import math
from time import perf_counter

from . import _native, optim
from .distributed import ProcessGroup, _CHUNK, _configuration
from .tensor import _leaf, no_grad


def _batches(params):
    # A large matrix travels alone. Pack small parameters up to one wire chunk.
    batch, size = [], 0
    for p in params:
        if batch and size + p.numel() > _CHUNK:
            yield batch
            batch, size = [], 0
        batch.append(p)
        size += p.numel()
    if batch:
        yield batch


def _buffers(params, *, gradients, receive_only=False):
    """Scatter each reduced bucket before staging the next one."""
    with no_grad():
        for batch in _batches(params):
            items = [p.grad if gradients else p for p in batch]
            if any(t is None for t in items):
                raise ValueError("Every resident parameter must receive a gradient")
            if receive_only:
                data = _native.zeros(sum(t.numel() for t in items))
            elif len(items) == 1:
                data = items[0].cpu()._read()
            else:
                data = _native.zeros(0)
                for event in [t.cpu_async() for t in items]:
                    data.extend(event.wait()._read())
            yield data
            if gradients or receive_only:
                offset = 0
                for t in items:
                    end = offset + t.numel()
                    values = data if len(items) == 1 else data[offset:end]
                    t.copy_(_leaf(t.shape, values))
                    offset = end


class ResidentGroup:
    """A replica is a local decoder, potentially split over several streams."""

    def __init__(self, trainer, group: ProcessGroup):
        if not isinstance(group, ProcessGroup) or group.world_size < 2:
            raise ValueError("Expected a group of at least two resident replicas")
        model = trainer.model
        if model.adapter_metadata() is not None:
            raise ValueError("Resident data parallelism requires a dense decoder")
        if trainer.accumulation_steps < group.world_size * (2 if trainer.pipeline else 1):
            raise ValueError("Each replica needs at least one microbatch, or two for pipeline training")
        self.group = group
        self.params = tuple(model.parameters())
        self.size = sum(p.nbytes for p in self.params)
        self.layout = [(n, p.shape, p._stream.device.backend) for n, p in model.named_parameters()]
        group.barrier(tag="resident replica configuration", layout=[
            model.config.to_dict(), trainer._options, _configuration(model, trainer.optimizer),
            trainer.pipeline, trainer.window_size, model.loss_chunk_size, model.checkpoint_blocks,
            getattr(model, "layer_counts", None), self.layout,
        ])
        group._exchange("broadcast", self.layout, _buffers(
            self.params, gradients=False, receive_only=bool(group.rank)), 1.)
        model.zero_grad()
        for stream in trainer.streams:
            stream.synchronize()

    def reduce(self, loss, local, step, digest, attempt, retries):
        """Vote before exchanging anything nonfinite. Never clip local means."""
        start = perf_counter()
        ready = math.isfinite(loss) and all(p.grad is not None for p in self.params)
        if ready:
            try:
                optim._clip_stream(self.params, math.inf)
            except FloatingPointError:
                ready = False
        states = self.group.all_gather(
            [local, loss if ready else None], tag="resident valid targets",
            layout=[step, digest, attempt, retries],
        )
        if any(value is None for _, value in states):
            raise FloatingPointError("Nonfinite loss or invalid gradients on a resident replica")
        counts = [n for n, _ in states]
        total = sum(counts)
        mean = math.fsum(n * value for n, value in states) / total
        self.group._exchange("resident gradients", self.layout,
                             _buffers(self.params, gradients=True), float(local))
        return mean, total, dict(
            replicas=self.group.world_size, transport=self.group.transport, valid_tokens=counts,
            gradient_bytes=2 * self.size * (self.group.world_size - 1),
            reduction_seconds=perf_counter() - start,
        )

    def verify(self, trainer, tag):
        # Compare actual values before publishing and after loading. The
        # checkpoint remains portable across data and pipeline partitions.
        digest = hashlib.sha256()
        for p in self.params:
            digest.update(p.cpu()._packed())
            if trainer.step_index:
                first, second, step = trainer.optimizer.moments[p]
                digest.update(first.cpu()._packed())
                digest.update(second.cpu()._packed())
                digest.update(step.to_bytes(8, "big"))
        self.group.barrier(tag=tag, layout=[
            trainer.step_index, trainer.tokens, trainer.order_hash, digest.hexdigest(),
            _configuration(trainer.model, trainer.optimizer),
        ])
