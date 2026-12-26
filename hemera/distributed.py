"""Synchronous data parallelism over connected, trusted byte streams."""
from array import array
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing
import socket
import struct
import sys

from . import _native
from .profiler import _collective, _send, _receive_into
from .tensor import _leaf, _Node

_HEADER = struct.Struct("!Q32sd")
_CHUNK = 65536  # FP32 values per rank
_SIZE = struct.Struct("!I")
_MAX_METADATA = 1 << 20


def _receive(stream, dest):
    view = memoryview(dest).cast("B")
    while view:
        n = _receive_into(stream, view)
        if not n:
            raise ConnectionError("Another Hemera worker disconnected")
        view = view[n:]


def _packet(stream, limit):
    size = bytearray(_SIZE.size)
    _receive(stream, size)
    n, = _SIZE.unpack(size)
    if n > limit:
        raise ValueError("Oversized collective metadata")
    data = bytearray(n)
    _receive(stream, data)
    return data


def _buckets(buffers):
    """Combine small gradients into one exchange without packing an entire large model."""
    pending = []
    total = 0
    for buf in buffers:
        if pending and total + len(buf) > _CHUNK:
            yield from _packed(pending, total)
            pending, total = [], 0
        if len(buf) >= _CHUNK:
            yield buf
        else:
            pending.append(buf)
            total += len(buf)
    if pending:
        yield from _packed(pending, total)


def _packed(parts, size):
    if len(parts) == 1:
        yield parts[0]
        return
    buf = _native.zeros(size)
    view = memoryview(buf)
    offset = 0
    for part in parts:
        view[offset:offset + len(part)] = memoryview(part)
        offset += len(part)
    yield buf
    offset = 0
    for part in parts:
        memoryview(part)[:] = view[offset:offset + len(part)]
        offset += len(part)


class ProcessGroup:
    """A rank-zero coordinator with one ordered socket per peer.

    Use run() for local workers. For externally launched processes, supply
    connected, trusted sockets. Rank zero supplies ranks 1..N-1 in order.
    Each other rank supplies its connection to zero. The group owns the sockets.
    """
    def __init__(self, rank: int, world_size: int, streams, *, timeout=60.0):
        self.rank = rank
        self.world_size = world_size
        self._streams = tuple(streams)
        self._seq = 0
        self._closed = False
        if (type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size or
                len(self._streams) != (1 if rank else world_size - 1) or
                not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Invalid process group layout or timeout")
        for stream in self._streams:
            stream.settimeout(timeout)

    def __enter__(self):
        return self

    @property
    def transport(self) -> str:
        """Describe the connected streams. IP sockets do not identify the physical link."""
        if self.world_size == 1:
            return "single process"
        transports = {getattr(stream, "transport", None) for stream in self._streams}
        if len(transports) == 1 and None not in transports:
            return str(next(iter(transports)))
        families = {getattr(stream, "family", None) for stream in self._streams}
        if families <= {socket.AF_INET, socket.AF_INET6}:
            return "TCP"
        if hasattr(socket, "AF_UNIX") and families == {socket.AF_UNIX}:
            return "Unix domain sockets"
        return "connected byte streams"

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._closed = True
        for stream in self._streams:
            stream.close()

    def _begin(self, op, layout, weight):
        if self._closed:
            raise RuntimeError("Process group is closed")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Expected a finite nonnegative sample weight")
        signature = json.dumps([self.world_size, sys.byteorder, op, layout], sort_keys=True,
                               allow_nan=False).encode()
        digest = hashlib.sha256(signature).digest()
        self._seq += 1
        if self.rank:
            stream, = self._streams
            _send(stream, _HEADER.pack(self._seq, digest, weight))
            _receive(stream, bytearray(1))
            return []
        weights = [weight]
        for stream in self._streams:
            header = bytearray(_HEADER.size)
            _receive(stream, header)
            seq, other, value = _HEADER.unpack(header)
            if (seq, other) != (self._seq, digest):
                raise ValueError("Ranks disagree on operation, order or named parameter shapes")
            weights.append(value)
        if not all(math.isfinite(w) and w >= 0 for w in weights) or not 0 < sum(weights) < math.inf:
            raise ValueError("Expected positive total sample weight")
        for stream in self._streams:
            _send(stream, b"1")
        return weights

    @_collective
    def barrier(self, *, tag="barrier", layout=()):
        """Wait for all ranks and check that their operation and layout agree."""
        try:
            self._begin(("barrier", tag), layout, 1.)
        except BaseException:
            self.close()
            raise

    @_collective
    def all_gather(self, value, *, tag="metadata", layout=()):
        """Gather small JSON training metadata in rank order, preserving integer counts."""
        try:
            data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            if len(data) > _MAX_METADATA:
                raise ValueError("Oversized collective metadata")
            self._begin(("gather", tag), layout, 1.)
            if self.rank:
                stream, = self._streams
                _send(stream, _SIZE.pack(len(data)) + data)
                return json.loads(_packet(stream, (_MAX_METADATA + 2) * self.world_size))
            parts = [data, *(_packet(s, _MAX_METADATA) for s in self._streams)]
            payload = b"[" + b",".join(parts) + b"]"
            for stream in self._streams:
                _send(stream, _SIZE.pack(len(payload)) + payload)
            return json.loads(payload)
        except BaseException:
            self.close()
            raise

    @_collective
    def _exchange(self, op, layout, buffers, weight):
        try:
            weights = self._begin(op, layout, weight)
            if self.world_size == 1:
                return
            for buf in buffers:
                for start in range(0, len(buf), _CHUNK):
                    chunk = memoryview(buf)[start:start + _CHUNK]
                    if self.rank:
                        stream, = self._streams
                        if op != "broadcast":
                            _send(stream, chunk)
                        _receive(stream, chunk)
                        continue
                    if op != "broadcast":
                        width = len(chunk)
                        values = _native.zeros(width * self.world_size)
                        memoryview(values)[:width] = chunk
                        for rank, stream in enumerate(self._streams, 1):
                            _receive(stream, memoryview(values)[rank * width:(rank + 1) * width])
                        out = _native.zeros(width)
                        _native.weighted_mean(values, weights, out)
                        chunk[:] = memoryview(out)
                    for stream in self._streams:
                        _send(stream, chunk)
        except BaseException:
            self.close()
            raise

    def broadcast_parameters(self, model):
        """Start every replica from rank zero's weights before building a graph."""
        params = list(model.named_parameters())
        layout = [(name, p.shape, p.dtype) for name, p in params]
        buffers = [p._read() if not self.rank else _native.zeros(p.numel()) for _, p in params]
        self._exchange("broadcast", layout, buffers, 1.0)
        if self.rank:
            model.load_state_dict({name: _leaf(p.shape, buf).to(p.dtype) for (name, p), buf in zip(params, buffers)})
        model.zero_grad()

    def average_gradients(self, model, *, weight=1.0, allow_unused=False):
        """Average local means. Missing contributions can count as zero on uneven batches."""
        params = list(model.named_parameters())
        if allow_unused:
            present = [p._node.grad is not None for _, p in params]
            masks = self.all_gather(present, tag="gradient presence",
                                    layout=[(n, p.shape, p.dtype) for n, p in params])
            for i, (_, p) in enumerate(params):
                if not present[i] and any(mask[i] for mask in masks):
                    p._node.grad = _native.zeros(p.numel())
        layout = [(name, p.shape, p.dtype, p._node.grad is not None) for name, p in params]
        grads = [p._node.grad for _, p in params if p._node.grad is not None]
        self._exchange("gradient buckets", layout, _buckets(grads), float(weight))

    @_collective
    def _share_updates(self, assignments):
        """Relay each updated tensor from its owner, keeping old graph leaves immutable."""
        try:
            self._begin("optimizer updates", [(name, p.shape, owner, p._node.grad is not None)
                                               for name, p, owner in assignments], 1.)
            for _, p, owner in assignments:
                if p._node.grad is None:
                    continue
                values = p._read() if owner == self.rank else _native.zeros(p.numel())
                for start in range(0, len(values), _CHUNK):
                    chunk = memoryview(values)[start:start + _CHUNK]
                    if not self.rank:
                        if owner:
                            _receive(self._streams[owner - 1], chunk)
                        for i, stream in enumerate(self._streams, 1):
                            if i != owner:
                                _send(stream, chunk)
                    elif self.rank == owner:
                        _send(self._streams[0], chunk)
                    else:
                        _receive(self._streams[0], chunk)
                if owner != self.rank:
                    old = p._node
                    p._node = _Node(p.shape, values, True)
                    p._node.grad = old.grad
                    old.retired = True
        except BaseException:
            self.close()
            raise

    def mean(self, value, *, weight=1.0):
        buf = array("f", [value])
        self._exchange("scalar", [], [buf], float(weight))
        return buf[0]


def _groups(optimizer):
    from .optim import MuonWithAdamW
    return (optimizer.muon, optimizer.adamw) if isinstance(optimizer, MuonWithAdamW) else (optimizer,)


def _configuration(model, optimizer):
    from .checkpoint import _optimizer_record
    record: dict = dict(_optimizer_record(model, optimizer, store=lambda _: None))
    for group in (record, record.get("muon", {}), record.get("adamw", {})):
        group.pop("slots", None)
    return record


def _partition(items, world_size):
    # Whole matrices keep Muon's orthogonalization local to one rank.
    loads, work = [0] * world_size, [0] * world_size
    owners = {}
    for name, size, slots in sorted(items, key=lambda x: (-x[1] * x[2], -x[1], x[0])):
        owner = min(range(world_size), key=lambda i: (loads[i], work[i], i))
        owners[name] = owner
        loads[owner] += size * slots
        work[owner] += size
    return owners, tuple(loads)


def _rank_plan(estimate, rank, world_size, biggest, loads):
    slots = loads[rank] if loads else estimate.optimizer_bytes
    bucket = min(estimate.parameter_bytes, 4 * _CHUNK)
    reduction = bucket if rank else bucket * (world_size + 2)
    return replace(estimate, optimizer_bytes=slots,
                   scratch_bytes=estimate.scratch_bytes + max(reduction, biggest if loads else 0))


def plan(config, *, devices, optimizer="adamw", shard_optimizer=False, **options):
    """Estimate one update per rank for a stock decoder without allocating the model."""
    from .nn import DecoderConfig
    from .planning import _hidden_projections, plan as single_plan
    if (not isinstance(config, DecoderConfig) or not isinstance(devices, (list, tuple)) or
            not devices or type(shard_optimizer) is not bool or
            optimizer not in ("adam", "adamw", "muon", "sgd")):
        raise ValueError("Expected decoder config, device list and built-in optimizer name")
    estimates = [single_plan(config, device=d, optimizer=optimizer, **options) for d in devices]
    cfg = config
    slots = 0 if optimizer == "sgd" else 2
    shapes = [(1 if cfg.tie_embeddings else 2, cfg.width * cfg.vocab_size, slots),
              (2 * cfg.layers + 1, cfg.width, slots)]
    if cfg.moe:
        shapes.append((cfg.layers, cfg.width * cfg.moe.experts, slots))
    for count, m, n in _hidden_projections(cfg):
        shapes.append((count, m * n, 1 if optimizer == "muon" else slots))
    biggest = max(n for _, n, _ in shapes) * 4
    loads = ()
    if shard_optimizer:
        items = [(i, size * 4, s) for i, (size, s) in enumerate(
            (n, slots) for count, n, slots in shapes for _ in range(count))]
        _, loads = _partition(items, len(devices))
        if sum(loads) != estimates[0].optimizer_bytes:
            raise ValueError("Inconsistent optimizer memory estimate")
    return tuple(_rank_plan(e, r, len(devices), biggest, loads) for r, e in enumerate(estimates))


class ShardedOptimizer:
    """One owner per parameter. Call step after global gradient averaging and clipping."""

    def __init__(self, model, optimizer, group: ProcessGroup):
        from .optim import Adam, AdamW, Muon, MuonWithAdamW, SGD
        if not isinstance(group, ProcessGroup) or type(optimizer) not in (Adam, AdamW, SGD, Muon, MuonWithAdamW):
            raise TypeError("Expected a process group and a built-in host optimizer")
        named = {p: n for n, p in model.named_parameters()}
        if any(g._resident for g in _groups(optimizer)) or any(
                p not in named or p.dtype != "float32" for p in optimizer.params):
            raise ValueError("Sharding requires FP32 host parameters from this model")
        self.model, self.optimizer, self.group = model, optimizer, group
        self.params = optimizer.params
        items = []
        for g in _groups(optimizer):
            slots = 2 if isinstance(g, Adam) else int(not isinstance(g, SGD) or g.momentum != 0.)
            for p in g.params:
                items.append((named[p], p.nbytes, slots))
        owners, self.state_bytes_by_rank = _partition(items, group.world_size)
        self.assignments = tuple((named[p], p, owners[named[p]]) for p in self.params)
        self._owned = frozenset(p for _, p, owner in self.assignments if owner == group.rank)
        self._validate_local(optimizer)
        group.barrier(tag="optimizer partitions", layout=[
            _configuration(model, optimizer), [(n, p.shape, r) for n, p, r in self.assignments]])

    @property
    def lr(self):
        return self.optimizer.lr

    @lr.setter
    def lr(self, value):
        self.optimizer.lr = value

    @property
    def local_state_bytes(self):
        """Actual FP32 slot capacity allocated so far, excluding Python metadata."""
        from .optim import Adam
        return sum((2 if isinstance(g, Adam) else 1) * p.nbytes for g in _groups(self.optimizer)
                   for p in (g.moments if isinstance(g, Adam) else g.velocity))

    def _validate_local(self, optimizer):
        from .optim import Adam
        optimizer._validate()
        for g in _groups(optimizer):
            slots = g.moments if isinstance(g, Adam) else g.velocity
            if not self._owned.issuperset(slots):
                raise ValueError("Found optimizer slots outside this rank's partition")

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self):
        self._validate_local(self.optimizer)
        self.group.barrier(tag="optimizer step", layout=_configuration(self.model, self.optimizer))
        for g in _groups(self.optimizer):
            g._step_host(self._owned)
        self.group._share_updates(self.assignments)


def connect(rank: int, world_size: int, *, master_addr: str, master_port: int, transport: str,
            local_addr: str | None = None, job_id: int = 0, timeout: float = 60.) -> ProcessGroup:
    """Join an externally launched group on a trusted IPv4 fabric. The job ID is a mix-up check.

    Rank zero listens at master_addr. Workers can bind a source address to select a route.
    There is no automatic fallback, encryption or authentication.
    """
    from ._rendezvous import connect as join
    return join(rank, world_size, master_addr=master_addr, master_port=master_port, transport=transport,
                local_addr=local_addr, job_id=job_id, timeout=timeout)


def _worker_entry(fn, args, rank, size, stream, timeout):
    with ProcessGroup(rank, size, [stream], timeout=timeout) as group:
        fn(group, *args)


def run(fn, *args, world_size=1, timeout=60.0):
    """Run fn(group, *args) on local replicas and return rank zero's result.

    Call under an if __name__ == "__main__" guard with a module-level fn.
    A worker failure closes its connection so peers do not wait indefinitely.
    """
    if type(world_size) is not int or world_size < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive world size and timeout")
    ctx = multiprocessing.get_context("spawn")
    workers, streams = [], []
    try:
        for rank in range(1, world_size):
            parent, child = socket.socketpair()
            streams.append(parent)
            with child:
                p = ctx.Process(target=_worker_entry, args=(fn, args, rank, world_size, child, timeout))
                p.start()
                workers.append(p)
        with ProcessGroup(0, world_size, streams, timeout=timeout) as group:
            result = fn(group, *args)
        for p in workers:
            p.join(timeout)
            if p.exitcode != 0:
                raise RuntimeError(f"Worker {p.pid} failed or timed out")
        return result
    finally:
        for stream in streams:
            stream.close()
        for p in workers:
            if p.is_alive():
                p.terminate()
            p.join(2)
            if p.is_alive():
                p.kill()
                p.join()
            p.close()
