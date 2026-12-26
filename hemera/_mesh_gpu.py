"""Single-rank resident execution and rank-local branches for staged reductions."""

from array import array
import os
from typing import Any
from types import SimpleNamespace
from weakref import finalize

from . import _native
from .devices import METAL, upload
from ._gpu_pages import Block, GPUDecoder, Projection, _bits, _release
from ._web_decode import WebPlan
from .tensor import _leaf, _shape


class ResidentWebDecoder(GPUDecoder):
    """Borrow immutable rank weights and a private cache's KV pools.

    Model width may differ from heads * head_dim. Keep the attention
    geometry separate from the residual width for models such as Qwen3.
    """

    min_history = 32

    def __init__(self, state):
        rank = state.rank
        cfg, p = rank.spec, rank.part
        self.device = rank.device
        self.layout = state.layout
        self.capacity = state.capacity
        self.half = state.half
        self.kv = p.kv
        self.eps = cfg.eps
        self.model_width = cfg.width
        self.config = SimpleNamespace(
            width=p.width, hidden=p.hidden, heads=p.heads, kv_heads=p.kv_heads,
            vocab_size=cfg.vocab_size, rope_base=cfg.rope_base,
        )
        self.vocab = rank.vocab
        first = self.vocab[0][2]
        self.embedding = first.weight if isinstance(first, Projection) else first
        self.norm = rank.final
        self.layers = []
        for (attn, ffn), norms, (keys, values) in zip(rank.layers, rank.norms, state.pool, strict=True):
            q, k, v, out = attn.projections
            gate, up, down = ffn.projections
            self.layers.append(
                Block(norms[0], q, k, v, out, norms[1], gate, up, down, keys, values, tuple(attn.gains))
            )
        self._init_plans()  # Rank and cache lifetimes cover all borrowed buffers.


class MeshWebPlan(WebPlan):
    def __init__(self, state, layout, stage, layer, old):
        p = state.rank.part
        cfg = state.rank.spec
        self.engine = stage.projections[0].weight._engine
        self.old = old
        self.capacity = state.capacity
        self.steps, self.buffers = [], []
        self.stride = p.kv * (2 if state.half else 4)
        self.n = layout[9]
        self.ffn = stage.ffn
        keys, values = state.pool[layer]
        self.pools = [] if stage.ffn else [keys._live(), values._live()]
        # Attention width is local, residual width is global.
        config = SimpleNamespace(
            width=p.width,
            hidden=p.hidden,
            heads=p.heads,
            kv_heads=p.kv_heads,
            vocab_size=cfg.vocab_size,
            rope_base=cfg.rope_base,
        )
        net = SimpleNamespace(
            config=config,
            kv=p.kv,
            half=state.half,
            capacity=self.capacity,
            model_width=cfg.width,
            eps=cfg.eps,
            keys=keys,
            values=values,
            layout=layout,
        )
        with self.engine.lock:
            self._build(net, self.n, old, 0, False, stage)

    def execute(self, x, plan, indices):
        with self.engine.lock:
            self.engine.device.queue.write_buffer(self.source, 0, memoryview(x).cast("B"))
            if self.ffn:
                result, submits = self._dispatch(plan, array("I", [self.n, 0, 0, self.capacity]))
            else:
                result, submits = super().run(plan, *indices)
            return result._read(), submits, self.header.size


class MeshMetalPlan:
    def __init__(self, state, layout, stage, layer, old):
        self.ffn = stage.ffn
        self.old = old
        self.buffers = []
        n = layout[9]
        d = state.rank.spec.width
        kv = state.rank.part.kv
        self.stride = kv * (2 if state.half else 4)

        def buf(rows, cols=1, half=False) -> Any:
            value = upload(
                _leaf(_shape((rows, cols)), _native.zeros(rows * cols)),
                METAL,
                dtype="float16" if half else "float32",
            )
            self.buffers.append(value)
            return value

        self.source, self.output = buf(n, d), buf(n, d)
        h = array("Q", [self.source._handle(), self.output._handle()])
        self.store = array("Q")
        if not stage.ffn:
            self.pos = buf(n)
            self.history = buf(old) if old else None
            self.mask = buf(n, n + old)
            h.extend(
                (
                    self.pos._handle(),
                    self.history._handle() if self.history is not None else 0,
                    self.mask._handle(),
                )
            )
            for pool in state.pool[layer]:
                scratch = buf(n, kv, state.half)
                h.extend((pool._handle(), scratch._handle()))
                self.store.extend((scratch._handle(), pool._handle()))
            h.extend([w._handle() for w in stage.gains] or [0, 0])
        for proj in stage.projections:
            h.extend(proj.handles())
        self.handles = _native.mesh_graph(layout + array("Q", [old, state.half]), h, state.rank.spec.eps)
        self.release = finalize(self, _release, self.handles, os.getpid())
        self.original = self._inputs(stage, state.pool[layer])
        self.current = self.original

    def _inputs(self, stage, pools):
        values = array("Q")
        for proj in stage.projections:
            values.append(proj.weight._handle())
            if proj.scale is not None:
                values.append(proj.scale._handle())
        values.extend(gain._handle() for gain in stage.gains)
        if not self.ffn and self.old:
            values.extend(p._handle() for p in pools)
        return values

    def bind(self, stage, pools):
        # Scratch outputs belong to this plan. Only feeds and the destination
        # of the subsequent KV blit change between same-shaped layers.
        target = self._inputs(stage, pools)
        if target != self.current:
            # A failed rebind can leave a subset of feeds changed. Force a
            # complete refresh on retry, even if it requests the prior layer.
            self.current = array("Q")
            _native.mesh_rebind(self.handles, self.original, target)
            self.current = target
        if not self.ffn:
            self.store[1::2] = array("Q", (p._handle() for p in pools))

    def close(self):
        self.release()
        for b in self.buffers:
            b.close()

    def execute(self, x, plan, indices):
        positions, writes, _, history, visible = indices
        self.source._overwrite(x)
        sent = 0
        if not self.ffn:
            if plan.copies:
                runs = array("Q", (i for run in plan.copies for i in run))
                _native.decode_fork(self.store[1::2], runs, self.stride)
            self.pos._overwrite(array("f", positions))
            if self.history is not None:
                self.history._overwrite(_bits(history + [history[0]] * (self.old - len(history))))
            width = self.old + len(positions)
            mask = array("f", [-3.4028234e38]) * (len(positions) * width)
            for row, path in enumerate(visible):
                for i in path:
                    mask[row * width + (i if i >= 0 else self.old - 1 - i)] = 0.0
            self.mask._overwrite(mask)
            sent = 4 * (len(mask) + len(positions) + self.old)
        _native.decode_run(self.handles[:4])
        data = self.output.cpu()._read()
        if not self.ffn:
            _native.decode_store(self.store, array("Q", writes), self.stride)
        return data, 1 if self.ffn else 2 + bool(plan.copies), sent
