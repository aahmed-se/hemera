"""FP32 stream operations. Only dimensions and scalar coefficients travel with a dispatch."""
from array import array
from enum import IntEnum
from functools import lru_cache
from math import prod, sqrt
import struct

from . import _native
from .devices import CPU, METAL
from .tensor import _leaf, ones


class Op(IntEnum):
    # Shared with native/backends/graph.blood
    LINEAR = 1
    MUL = 2
    SCALE = 3
    SIGMOID = 4
    EXP = 5
    LOGSM = 6
    ROW_SUM = 7
    FILL = 8
    EXPAND = 9
    ADAM = 10
    REPEAT = 11
    COL_SUM = 12


def _reference(op, rows, cols, x, p):
    match op:
        case Op.LINEAR:
            return x[0] * p[0] + x[1] * p[1]
        case Op.MUL:
            return x[0] * x[1]
        case Op.SCALE:
            return x[0] * p[0]
        case Op.SIGMOID:
            return x[0].sigmoid()
        case Op.EXP:
            return x[0].exp()
        case Op.LOGSM:
            return x[0].log_softmax()
        case Op.ROW_SUM | Op.COL_SUM:
            return x[0].reshape(rows, cols).sum(1 if op == Op.ROW_SUM else 0)
        case Op.FILL:
            return ones(rows, cols) * p[0]
        case Op.EXPAND | Op.REPEAT:
            shape = (rows, 1) if op == Op.EXPAND else (1, cols)
            return ones(rows, cols) * x[0].reshape(shape)
        case Op.ADAM:
            w, m, v = (t._read() for t in x)
            return _leaf(x[0].shape, array("f", (p[0]*a - p[1]*b/(sqrt(p[2]*c) + p[3])
                                                  for a, b, c in zip(w, m, v, strict=True))))
    raise ValueError("Unknown stream operation")


def dispatch(device, op, rows, cols, inputs, params, out):
    """Worker entry point. All involved slots are leased until the stream fence."""
    data = [s.data for s in inputs]
    if device == CPU:
        result = _reference(op, rows, cols, data, params)._read()
        if out.data is None:
            out.data = _leaf(out.shape, result)
        else:
            out.data._packed()[:] = result
    elif device == METAL:
        from .metal import MetalTensor
        handle = _native.metal_graph(op, rows, cols, [t._handle() for t in data], params,
                                     out.data._handle() if out.data is not None else 0)
        if out.data is None:
            out.data = MetalTensor._owned(handle, out.shape, False)
    else:
        from .webgpu import _get_engine, _lock, GPUTensor
        engine = _get_engine(device.backend, device.adapter_index)
        with _lock:
            buf = (out.data._live() if out.data is not None else
                   engine.device.create_buffer(size=prod(out.shape) * 4, usage=engine.usage.STORAGE |
                                               engine.usage.COPY_SRC | engine.usage.COPY_DST))
            _webgpu(engine, op, rows, cols, [t._live() for t in data], params, buf)
            if out.data is None:
                out.data = GPUTensor._owned(engine, buf, out.shape, False)


# Generate one WebGPU program per operation. No shape, step number, or user
# value is spliced into source. Different batches share the same pipeline.
def _body(op):
    expressions = {
        Op.LINEAR: "p.a * x[i] + p.b * y[i]",
        Op.MUL: "x[i] * y[i]",
        Op.SCALE: "x[i] * p.a",
        Op.SIGMOID: "1.0 / (1.0 + exp(-x[i]))",
        Op.EXP: "exp(x[i])",
        Op.FILL: "p.a",
        Op.EXPAND: "x[i / p.cols]",
        Op.REPEAT: "x[i % p.cols]",
        Op.ADAM: "p.a * x[i] - p.b * y[i] / (sqrt(p.c * z[i]) + p.d)",
    }
    if op in expressions:
        return f"dst[i] = {expressions[op]};"
    if op == Op.LOGSM:
        return """
        let offset = i * p.cols;
        var top = x[offset];
        for (var j=1u; j<p.cols; j++) { top = max(top, x[offset+j]); }
        var total = 0.0;
        for (var j=0u; j<p.cols; j++) { total += exp(x[offset+j] - top); }
        let norm = log(total);
        for (var j=0u; j<p.cols; j++) { dst[offset+j] = (x[offset+j] - top) - norm; }
        """
    limit, index = ("cols", "i*p.cols+j") if op == Op.ROW_SUM else ("rows", "j*p.cols+i")
    return f"""
        var total = 0.0;
        for (var j=0u; j<p.{limit}; j++) {{ total += x[{index}]; }}
        dst[i] = total;
    """


@lru_cache(maxsize=64)
def _pipeline(engine, op, count):
    buffers = [f"@group(0) @binding({i+1}) var<storage,read> {name}: array<f32>;"
               for i, name in enumerate("xyz"[:count])]
    source = f"""
    struct Params {{ rows:u32, cols:u32, n:u32, width:u32, a:f32, b:f32, c:f32, d:f32 }}
    @group(0) @binding(0) var<storage,read> p: Params;
    {' '.join(buffers)}
    @group(0) @binding({count+1}) var<storage,read_write> dst: array<f32>;
    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) pos: vec3<u32>) {{
        let i = pos.y * p.width + pos.x;
        if (i >= p.n) {{ return; }}
        {_body(op)}
    }}
    """
    module = engine.device.create_shader_module(code=source)
    return engine.device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})


def _webgpu(engine, op, rows, cols, buffers, params, dst):
    pipeline = _pipeline(engine, op, len(buffers))
    count = rows if op in (Op.ROW_SUM, Op.LOGSM) else cols if op == Op.COL_SUM else rows * cols
    groups = (count + 63) // 64
    width = min(groups, engine.limit)
    header = engine.upload(struct.pack("4I4f", rows, cols, count, width * 64, *params, *([0.] * (4-len(params)))))
    engine.dispatch(pipeline, (header, *buffers, dst), width, (groups + width - 1) // width)
