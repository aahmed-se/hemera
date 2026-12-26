"""Packed GGML projections shared by decoder stages, embeddings and output heads."""

from array import array
import os
from typing import Any
from weakref import finalize

from . import _native
from .devices import METAL, upload
from ._gpu_pages import Projection, _bits, _release
from .tensor import _leaf, _shape


def packed_projection(put, packed, rows, codes):
    """Keep the little-endian payload intact. Only the final word gets padded."""
    _native.gguf_validate(packed.kind, packed.skip, packed.cols, rows, codes)
    words = array("f", codes + bytes(-len(codes) % 4))
    weight = put((len(words),), words)
    return Projection(weight, None, 100 + packed.kind, packed.skip, rows, packed.cols)


class VocabPlan:
    """A cache-local embedding gather or transposed product with a shared immutable weight."""

    def __init__(self, proj, n, gather):
        self.gather = gather
        self.rows = proj.rows
        self.n = n
        self.device = proj.weight.device
        self.buffers = []
        self.release = None
        self.step = None

        def buffer(cols) -> Any:
            shape = _shape((n, cols))
            obj = upload(_leaf(shape, _native.zeros(n * cols)), self.device)
            self.buffers.append(obj)
            return obj

        try:
            self.source = buffer(1 if gather else proj.cols)
            self.output = buffer(proj.cols if gather else proj.rows)
            if self.device == METAL:
                layout = array("Q", [n, proj.rows, proj.cols, gather])
                h = array("Q", [self.source._handle(), self.output._handle(), *proj.handles()])
                self.handles = _native.gguf_graph(layout, h)
                self.original = self.current = array("Q", [proj.weight._handle()])
                self.release = finalize(self, _release, self.handles, os.getpid())
            else:
                from ._web_gguf import packed_step

                self.engine = proj.weight._engine
                with self.engine.lock:
                    self.step = packed_step(
                        self.engine, proj, n, self.source._live(), self.output._live(), gather
                    )
        except BaseException:
            self.close()
            raise

    def bind(self, proj):
        target = array("Q", [proj.weight._handle()])
        if target != self.current:
            # A failed rebind can leave a subset of feeds changed. Force a
            # complete refresh on retry, even if it requests the prior layer.
            self.current = array("Q")
            _native.mesh_rebind(self.handles, self.original, target)
            self.current = target

    def execute(self, values):
        if self.gather:
            if len(values) != self.n or any(type(i) is not int or not 0 <= i < self.rows for i in values):
                raise ValueError("Invalid GGUF embedding index")
            values = _bits(values)
        elif len(values) != self.source.numel():
            raise ValueError("Invalid GGUF input length")
        if self.step is None:
            self.source._overwrite(values)
            _native.decode_run(self.handles[:4])
            return self.output.cpu()._read()
        with self.engine.lock:
            dev = self.engine.device
            dev.queue.write_buffer(self.source._live(), 0, memoryview(values).cast("B"))
            enc = dev.create_command_encoder()
            compute = enc.begin_compute_pass()
            pipe, group, width, height = self.step
            compute.set_pipeline(pipe)
            compute.set_bind_group(0, group)
            compute.dispatch_workgroups(width, height, 1)
            compute.end()
            dev.queue.submit([enc.finish()])
            return self.output.cpu()._read()

    def close(self):
        if self.release is not None:
            self.release()
        self.step = None
        for obj in self.buffers:
            obj.close()
        self.buffers.clear()
