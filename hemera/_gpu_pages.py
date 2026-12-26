"""Persistent device decoding. The enclosing PagedKVCache owns all lifetimes."""
from array import array
from collections import OrderedDict
import math
import os
from typing import Any, NamedTuple
from weakref import finalize

from . import _native, profiler
from .devices import METAL, upload
from .tensor import _LIMIT, _leaf, _shape


class Projection(NamedTuple):
    weight: Any
    scale: Any | None
    kind: int
    block: int
    rows: int
    cols: int

    def handles(self):
        return (self.weight._handle(), self.scale._handle() if self.scale is not None else 0, self.kind, self.block)


class Block(NamedTuple):
    attention_norm: Any
    q: Projection
    k: Projection
    v: Projection
    out: Projection
    ffn_norm: Any
    gate: Projection
    up: Projection
    down: Projection
    keys: Any
    values: Any
    gains: tuple[Any, ...] = ()


def _bits(ids):
    return array("f", array("I", ids).tobytes())


def _release(handles, pid):
    if pid == os.getpid():
        for handle in reversed(handles):
            _native.metal_release(handle)


class _MetalPlan:
    """One MPSGraph, one set of bindings and one batched KV blit per tick."""
    def __init__(self, net, n, old, batch, greedy):
        self.old = old
        self.buffers = []

        def empty(rows, cols=1, half=False) -> Any:
            shape = _shape((rows, cols))
            value = upload(_leaf(shape, _native.zeros(rows*cols)), METAL, dtype="float16" if half else "float32")
            self.buffers.append(value)
            return value

        self.tokens = empty(n)
        self.pos = empty(n)
        self.last = empty(batch)
        self.mask = empty(n, old+n)
        self.history = empty(old) if old else None
        self.output = empty(batch, 1 if greedy else net.config.vocab_size)
        h = array("Q", [net.embedding._handle(), self.tokens._handle(), self.pos._handle(), self.last._handle(),
                        self.mask._handle(), self.history._handle() if self.history is not None else 0, net.norm._handle(), self.output._handle()])
        self.store = array("Q")
        for layer in net.layers:
            h.append(layer.attention_norm._handle())
            for proj in (layer.q, layer.k, layer.v, layer.out):
                h.extend(proj.handles())
            h.append(layer.ffn_norm._handle())
            for proj in (layer.gate, layer.up, layer.down):
                h.extend(proj.handles())
            for pool in (layer.keys, layer.values):
                scratch = empty(n, net.kv, net.half)
                h.extend((pool._handle(), scratch._handle()))
                self.store.extend((scratch._handle(), pool._handle()))
        layout = net.layout[:8] + array("Q", [net.capacity, n, old, batch, net.half, greedy])
        self.handles = _native.decode_graph(layout, h)
        self.release = finalize(self, _release, self.handles, os.getpid())
        self.stride = net.kv * (2 if net.half else 4)

    def close(self):
        self.release()
        for buf in self.buffers:
            buf.close()

    def run(self, plan, positions, writes, ends, history, visible):
        if plan.copies:
            runs = array("Q", (i for run in plan.copies for i in run))
            _native.decode_fork(self.store[1::2], runs, self.stride)
        self.tokens._overwrite(_bits(plan.tokens))
        self.pos._overwrite(array("f", positions))
        self.last._overwrite(_bits(range(len(positions)) if plan.all_rows else ends))
        if self.history is not None:
            self.history._overwrite(_bits(history + [history[0]]*(self.old-len(history))))
        # Each query sees its own causal path through the union of live rows.
        width = self.old + len(positions)
        mask = array("f", [-3.4028234e38]) * (len(positions)*width)
        for r, indices in enumerate(visible):
            offset = r * width
            for i in indices:
                mask[offset + (i if i >= 0 else self.old-1-i)] = 0.
        self.mask._overwrite(mask)
        _native.decode_run(self.handles)
        result = self.output.cpu()
        _native.decode_store(self.store, array("Q", writes), self.stride)
        return result, 2 + bool(plan.copies)


_MAX_MASK_ENTRIES = 1 << 20


class GPUDecoder:
    """One immutable weight snapshot and a bounded LRU of shape-specific plans."""
    min_history = 0

    def _init_plans(self, partitions=1):
        self.partition_count = partitions
        self.reductions = 0
        self.input_bytes = self.output_bytes = self.id_bytes = 0
        self.builds = self.hits = self.submissions = 0
        self.plans = OrderedDict()
        self._owned = []

    def __init__(self, cfg, device, layout, weights, codes, half):
        self.config = cfg
        self.device = device.resolve()
        self.layout = layout
        self.half = half
        self._init_plans()
        d = cfg.width
        kv = self.kv = cfg.kv_heads * (d // cfg.heads)
        hidden = cfg.hidden
        self.capacity = layout[8]*layout[9]
        offset, byte, desc = 0, 0, 11

        def put(shape, data, compact=False):
            value = upload(_leaf(_shape(shape), data), self.device, dtype="float16" if compact else "float32")
            self._owned.append(value)
            return value

        def take(*shape):
            nonlocal offset
            n = math.prod(_shape(shape))
            value = put(shape, weights[offset:offset+n])
            offset += n
            return value

        def project(rows, cols):
            nonlocal byte, desc
            kind, block, rank = layout[desc:desc+3]
            desc += 3
            if rank or kind > 2:
                raise ValueError("GPU projections require dense, INT4 or INT8 weights without adapters")
            if not kind:
                return Projection(take(rows, cols), None, 0, 0, rows, cols)
            n = rows*cols if kind == 1 else (rows*cols+1)//2
            data = array("f", codes[byte:byte+n] + bytes(-n % 4))
            byte += n
            packed = put((len(data),), data)
            scales = take(rows, (cols+block-1)//block)
            return Projection(packed, scales, kind, block, rows, cols)

        def empty():
            return put((self.capacity, kv), _native.zeros(self.capacity*kv), half)

        self.embedding = take(cfg.vocab_size, d)
        self.layers = [Block(take(d), project(d,d), project(kv,d), project(kv,d), project(d,d),
                             take(d), project(hidden,d), project(hidden,d), project(d,hidden), empty(), empty())
                       for _ in range(cfg.layers)]
        self.norm = take(d)
        if (offset, byte, desc) != (len(weights), len(codes), len(layout)):
            raise ValueError("Unexpected decoder snapshot length")

    def close(self):
        for plan in self.plans.values():
            plan.close()
        self.plans.clear()
        for buffer in self._owned:
            buffer.close()

    def forward(self, plan, greedy):
        self.embedding._check_live()
        limit = min(_MAX_MASK_ENTRIES, _LIMIT // self.config.heads)
        rows = array("f")
        for tile, keep in plan.split(limit):
            result = self._run(tile, greedy, emit=keep or self.device == METAL)
            if keep:
                assert result is not None
                if tile is plan:
                    return result
                rows.extend(result._read())
        return _leaf((plan.output_rows, 1 if greedy else self.config.vocab_size), rows)

    def _run(self, plan, greedy, *, emit=True):
        compact = self.device != METAL and len(plan.spans) == 1
        positions, writes, ends, history, visible = plan.indices(compact=compact)
        history_rows = plan.spans[0].start if compact else len(history)
        n, batch = len(positions), plan.output_rows
        # A growing history reuses the same plan until the next bucket.
        requested = max(self.min_history, history_rows)
        old = min(self.capacity, 1 << (requested-1).bit_length()) if requested else 0
        if self.device == METAL:
            if n * (old+n) * self.config.heads > _LIMIT:
                old = len(history)
            _shape((n, old+n, self.config.heads))
            shape = (n, old, batch, greedy)
            inbound = 4*(n*2 + old + batch + n*(old+n))
        else:
            shape = (n, old, batch, greedy, compact, emit)
            metadata = len(history) if compact else old + n*((old+n+31)//32)
            inbound = 4*(4 + 3*n + batch + metadata)
        executable = self.plans.pop(shape, None)
        if executable is None:
            if len(self.plans) >= 8:
                self.plans.popitem(last=False)[1].close()
            if self.device == METAL:
                executable = _MetalPlan(self, *shape)
            else:
                from ._web_decode import WebPlan
                executable = WebPlan(self, n, old, batch, greedy, compact, emit)
            self.builds += 1
        else:
            self.hits += 1
        self.plans[shape] = executable
        self.input_bytes += inbound
        out = batch * (1 if greedy else self.config.vocab_size) * 4 if emit else 0
        reductions = 2 * len(self.layers) * (self.partition_count - 1)
        with profiler.record_function("resident decoder", category="inference", device=str(self.device),
                                      partitions=self.partition_count, device_reductions=reductions,
                                      kv_only=not emit, attention_splits=getattr(executable, "splits", 1),
                                      input_bytes=inbound, output_bytes=out, greedy=greedy,
                                      history_rows=history_rows, projections=n) as span:
            result, submits = executable.run(plan, positions, writes, ends, history, visible)
            self.submissions += submits
            self.reductions += reductions
            if span is not None:
                span.update(submissions=submits)
            if not emit:
                return None
            assert result is not None
            if greedy:
                self.id_bytes += out
            else:
                self.output_bytes += out
            if (not all(map(math.isfinite, result._read())) or
                    (greedy and any(t < 0 or t >= self.config.vocab_size for t in result._read()))):
                raise ValueError("Nonfinite generation logits")
            return result
