"""Synchronous data parallelism over connected, trusted byte streams."""
from array import array
import hashlib
import json
import math
import multiprocessing
import socket
import struct
import sys

from . import _native
from .tensor import _leaf

_HEADER = struct.Struct("!Q32sd")
_CHUNK = 65536  # FP32 values per rank


def _receive(stream, dest):
    view = memoryview(dest).cast("B")
    while view:
        n = stream.recv_into(view)
        if not n:
            raise ConnectionError("Another Hemera worker disconnected")
        view = view[n:]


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
        signature = json.dumps([self.world_size, sys.byteorder, op, layout]).encode()
        digest = hashlib.sha256(signature).digest()
        self._seq += 1
        if self.rank:
            stream, = self._streams
            stream.sendall(_HEADER.pack(self._seq, digest, weight))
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
            stream.sendall(b"1")
        return weights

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
                            stream.sendall(chunk)
                        _receive(stream, chunk)
                        continue
                    if op != "broadcast":
                        width = len(chunk)
                        values = _native.zeros(width * self.world_size)
                        values[:width] = buf[start:start + width]
                        for rank, stream in enumerate(self._streams, 1):
                            _receive(stream, memoryview(values)[rank * width:(rank + 1) * width])
                        out = _native.zeros(width)
                        _native.weighted_mean(values, weights, out)
                        chunk[:] = memoryview(out)
                    for stream in self._streams:
                        stream.sendall(chunk)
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

    def average_gradients(self, model, *, weight=1.0):
        """Average local mean gradients, optionally weighted by valid token counts."""
        params = list(model.named_parameters())
        layout = [(name, p.shape, p.dtype, p._node.grad is not None) for name, p in params]
        grads = [p._node.grad for _, p in params if p._node.grad is not None]
        self._exchange("gradients", layout, grads, float(weight))

    def mean(self, value, *, weight=1.0):
        buf = array("f", [value])
        self._exchange("scalar", [], [buf], float(weight))
        return buf[0]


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
