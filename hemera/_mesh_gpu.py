"""Rank-local decoder branches with one explicit partial-result transfer per branch."""

from array import array
import os
from typing import Any
from types import SimpleNamespace
from weakref import finalize

from . import _native
from .devices import METAL, upload
from ._gpu_pages import _bits, _release
from ._web_decode import WebPlan
from .tensor import _leaf, _shape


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
        _native.decode_run(self.handles)
        data = self.output.cpu()._read()
        if not self.ffn:
            _native.decode_store(self.store, array("Q", writes), self.stride)
        return data, 1 if self.ffn else 2 + bool(plan.copies), sent
