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
    RMS = 13
    RMS_BACK = 14
    ROPE = 15
    GATHER = 16
    SCATTER = 17
    NLL = 18
    NLL_BACK = 19
    MUON = 20   # Metal computes the whole direction as one graph.
    UNIT = 21   # CPU and WebGPU use existing stream products after normalization.
    CAUSAL = 22
    ROUND16 = 23
    SWIGLU = 24
    SWIGLU_GATE = 25
    SWIGLU_UP = 26
    PAGED_ROPE = 27
    PAGED_ATTENTION = 28
    PACKED = 29
    PACKED_DX = 30
    ROWS = 31
    TOKEN_ROWS = 32
    JOIN = 33
    PACK16 = 34
    EXPAND16 = 35
    ROW_PEAK = 36
    ROW_EXP = 37
    ROW_MUL = 38
    RECIPROCAL = 39
    CAUSAL_TILE = 40
    VOCAB_TARGET = 41
    VOCAB_GRAD = 42


def _reference(op, rows, cols, x, p):
    match op:
        case Op.ROWS | Op.TOKEN_ROWS:
            start = int(p[1]) * cols
            return _leaf((rows, cols), x[0]._read()[start:start + rows * cols], dtype=x[0].dtype)
        case Op.JOIN:
            return _leaf((rows, cols), x[0]._read() + x[1]._read())
        case Op.PACKED | Op.PACKED_DX:
            source, kind, block = map(int, p)
            data = _native.packed_product(rows, cols, source, kind, block, op == Op.PACKED_DX,
                                          x[0]._read(), x[1]._packed(), x[2]._read())
            return _leaf((rows, cols), data)
        case Op.SWIGLU | Op.SWIGLU_GATE | Op.SWIGLU_UP:
            return _leaf(x[0].shape, _native.stream_swiglu(*(t._read() for t in x)))
        case Op.ROW_PEAK:
            data, old = (t._read() for t in x)
            peaks = array("f", (max(old[i], max(data[i*cols:(i+1)*cols])) for i in range(rows)))
            return _leaf((rows, 1), peaks)
        case Op.ROW_EXP | Op.ROW_MUL:
            a = x[0].reshape(rows, cols)
            y = (a - x[1]).exp() if op == Op.ROW_EXP else a * x[1]
            return y.reshape(x[0].shape)
        case Op.RECIPROCAL:
            return 1.0 / x[0]
        case Op.VOCAB_TARGET:
            data, ids = x[0]._read(), x[1]._read()
            return _leaf((rows, 1), array("f", (data[i*cols+j] if j >= 0 else 0.
                                                 for i, j in enumerate(ids))))
        case Op.VOCAB_GRAD:
            logits, targets, peak, inverse = x
            probs = ((logits - peak).exp() * inverse)._read()
            for i, target in enumerate(targets._read()):
                if target >= 0:
                    probs[i*cols+target] -= 1.
            return _leaf((rows, cols), probs)
        case Op.CAUSAL_TILE:
            offset, period = int(p[0]), int(p[1])
            data = (x[0] * p[2])._read()
            blocked = array("f", [float("-inf")]) * cols
            for i in range(rows):
                valid = min(cols, offset + i % period + 1)
                data[i*cols+valid:(i+1)*cols] = blocked[:cols-valid]
            return _leaf(x[0].shape, data)
        case Op.CAUSAL:
            data = x[0]._read()[:]
            for i in range(rows):
                for j in range(int(p[0]) + i + 1, cols):
                    data[i * cols + j] = float("-inf")
            return _leaf(x[0].shape, data)
        case Op.ROUND16:
            try:
                return x[0].to("bfloat16" if p[0] else "float16").to("float32")
            except _native.PrecisionOverflow:
                # Match GPU arithmetic. The trainer checks the objective and
                # gradients before committing, and can retry in FP32.
                return _leaf(x[0].shape, array("f", [float("nan")]) * x[0].numel())
        case Op.UNIT:
            data = x[0]._read()
            denom = max(sqrt(_native.norm2(data)), p[0])
            return _leaf(x[0].shape, array("f", (v / denom for v in data)))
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
        case Op.RMS | Op.RMS_BACK:
            inv = (x[0].square().mean(-1, keepdim=True) + p[0]).rsqrt()
            unit = x[0] * inv
            if op == Op.RMS:
                return unit
            return (x[1] - unit * (unit * x[1]).mean(-1, keepdim=True)) * inv
        case Op.ROPE:
            from .nn import rotary_embedding
            base = min(int(p[1]), 2**64-1)
            # Grouped attention folds several heads into the row dimension.
            lanes = x[0].reshape(rows // int(p[0]), int(p[0]), cols)
            if p[2] == 1:
                return rotary_embedding(lanes, base)
            # Reflect odd lanes on both sides to apply the transpose rotation.
            sign = _leaf((cols,), array("f", [1., -1.]) * (cols // 2))
            return rotary_embedding(lanes * sign, base) * sign
        case Op.GATHER:
            return x[0].reshape(int(p[0]), cols).gather_rows(x[1])
        case Op.SCATTER:
            out = array("f", [0.]) * (int(p[0]) * cols)
            values = x[0]._read()
            for row, token in enumerate(x[1]._read()):
                for j in range(cols):
                    out[token * cols + j] += values[row * cols + j]
            return _leaf((int(p[0]), cols), out)
        case Op.NLL | Op.NLL_BACK:
            logits, ids = x[0], x[1]._read()
            if op == Op.NLL:
                logp = logits.log_softmax()._read()
                return _leaf((rows,), array("f", (0. if t == -100 else -logp[i*cols+t]
                                                  for i, t in enumerate(ids))))
            probs, seed = logits.softmax()._read(), x[2]._read()
            for i, token in enumerate(ids):
                for j in range(cols):
                    k = i * cols + j
                    probs[k] = 0. if token == -100 else (probs[k] - (j == token)) * seed[i]
            return _leaf(logits.shape, probs)
    raise ValueError("Unknown stream operation")


def dispatch(device, op, rows, cols, inputs, params, out):
    """Worker entry point. All involved slots are leased until the stream fence."""
    data = [s.data for s in inputs]
    if device == CPU:
        result = _reference(op, rows, cols, data, params)._read()
        if out.data is None:
            out.data = _leaf(out.shape, result, dtype=out.dtype)
        else:
            out.data._packed()[:] = result
    else:
        out.data = gpu_op(device, op, out.shape, data, params, dest=out.data, layout=(rows, cols))


def gpu_op(device, op, shape, data=(), params=(), *, dest=None, layout=None):
    """Dispatch on private buffers owned by a stream worker or a locked decoder."""
    rows, cols = layout or shape
    if device == METAL:
        from .metal import MetalTensor
        handle = _native.metal_graph(op, rows, cols, [t._handle() for t in data], params,
                                     dest._handle() if dest is not None else 0)
        return dest if dest is not None else MetalTensor._owned(handle, shape, op == Op.PACK16)

    from .webgpu import _get_engine, GPUTensor
    engine = _get_engine(device.backend, device.adapter_index)
    with engine.lock:
        size = ((prod(shape) + 1) // 2 if op == Op.PACK16 else prod(shape)) * 4
        buf = (dest._live() if dest is not None else
               engine.device.create_buffer(size=size, usage=engine.usage.STORAGE |
                                           engine.usage.COPY_SRC | engine.usage.COPY_DST))
        _webgpu(engine, op, rows, cols, [t._live() for t in data], params, buf)
        return dest if dest is not None else GPUTensor._owned(engine, buf, shape, op == Op.PACK16)


# Generate one WebGPU program per operation. No shape, step number, or user
# value is spliced into source. Different batches share the same pipeline.
def _body(op):
    expressions = {
        Op.LINEAR: "p.a * x[i] + p.b * y[i]",
        Op.MUL: "x[i] * y[i]",
        Op.SCALE: "x[i] * p.a",
        Op.SIGMOID: "1.0 / (1.0 + exp(-x[i]))",
        Op.EXP: "exp(x[i])",
        Op.ROW_EXP: "exp(x[i] - y[i / p.cols])",
        Op.ROW_MUL: "x[i] * y[i / p.cols]",
        Op.RECIPROCAL: "1.0 / x[i]",
        Op.FILL: "p.a",
        Op.EXPAND: "x[i / p.cols]",
        Op.REPEAT: "x[i % p.cols]",
        Op.ADAM: "p.a * x[i] - p.b * y[i] / (sqrt(p.c * z[i]) + p.d)",
    }
    if op in (Op.SWIGLU, Op.SWIGLU_UP):
        return "let s = 1.0 / (1.0 + exp(-x[i])); dst[i] = (x[i] * s) * y[i];"
    if op == Op.SWIGLU_GATE:
        return """
        let s = 1.0 / (1.0 + exp(-x[i]));
        let dy = z[i] * y[i];
        dst[i] = dy * s + (dy * x[i]) * (s - s * s);
        """
    if op in expressions:
        return f"dst[i] = {expressions[op]};"
    if op == Op.ROW_PEAK:
        return """
        var peak = y[i];
        for (var j=0u; j<p.cols; j++) { peak = max(peak, x[i*p.cols+j]); }
        dst[i] = peak;
        """
    if op == Op.VOCAB_TARGET:
        return """
        if (y[i] < 0) { dst[i] = 0.0; return; }
        dst[i] = x[i*p.cols+u32(y[i])];
        """
    if op == Op.VOCAB_GRAD:
        return """
        let r = i / p.cols;
        let prob = exp(x[i] - z[r]) * w[r];
        dst[i] = prob - select(0.0, 1.0, i32(i % p.cols) == y[r]);
        """
    if op == Op.CAUSAL_TILE:
        return """
        let last = u32(p.a) + (i / p.cols) % u32(p.b);
        dst[i] = select(-3.40282346e38, x[i] * p.c, i % p.cols <= last);
        """
    if op == Op.CAUSAL:
        return "dst[i] = select(-3.40282346e38, x[i], i % p.cols <= u32(p.a) + i / p.cols);"
    if op == Op.PACK16:
        # One invocation owns both lanes. Missing high lanes are zero padded.
        return """
        let j = 2u * i;
        var pair = vec2<f32>(x[j], 0.0);
        if (j + 1u < p.rows * p.cols) { pair.y = x[j + 1u]; }
        if (p.a == 0.0) {
            dst[i] = pack2x16float(pair);
        } else {
            let bits = bitcast<vec2<u32>>(pair);
            let hi = bits >> vec2<u32>(16u);
            let rounded = (bits + vec2<u32>(32767u) + (hi & vec2<u32>(1u))) >> vec2<u32>(16u);
            let words = select(rounded, hi | vec2<u32>(0x40u),
                               (bits & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u));
            dst[i] = words.x | (words.y << 16u);
        }
        """
    if op == Op.EXPAND16:
        return """
        let word = x[i / 2u];
        if (p.a == 0.0) {
            dst[i] = unpack2x16float(word)[i % 2u];
        } else {
            dst[i] = bitcast<f32>((word >> (16u * (i % 2u))) << 16u);
        }
        """
    if op == Op.ROUND16:
        return """
        if (p.a == 0.0) {
            dst[i] = unpack2x16float(pack2x16float(vec2<f32>(x[i], 0.0))).x;
        } else {
            let bits = bitcast<u32>(x[i]);
            let rounded = bits + 32767u + ((bits >> 16u) & 1u);
            dst[i] = select(bitcast<f32>(rounded & 0xffff0000u), x[i],
                            (bits & 0x7f800000u) == 0x7f800000u);
        }
        """
    if op in (Op.ROWS, Op.TOKEN_ROWS):
        return "dst[i] = x[u32(p.b) * p.cols + i];"
    if op == Op.JOIN:
        return """
        let split = u32(p.a) * p.cols;
        if (i < split) { dst[i] = x[i]; } else { dst[i] = y[i - split]; }
        """
    if op == Op.GATHER:
        return "dst[i] = x[u32(y[i / p.cols]) * p.cols + i % p.cols];"
    if op == Op.SCATTER:
        # Each invocation owns one feature column, including all repeated IDs.
        return """
        for (var t=0u; t<u32(p.a); t++) { dst[t*p.cols+i] = 0.0; }
        for (var r=0u; r<p.rows; r++) { dst[u32(y[r])*p.cols+i] += x[r*p.cols+i]; }
        """
    if op == Op.PAGED_ROPE:
        return """
        let j = i % u32(p.a);
        let angle = y[i / p.cols] / pow(p.b, f32(j - j%2u) / p.a);
        let sign = select(-1.0, 1.0, j%2u == 1u);
        dst[i] = x[i] * cos(angle) + sign * x[i ^ 1u] * sin(angle);
        """
    if op == Op.ROPE:
        return """
        let j = i % p.cols;
        let step_index = (i / p.cols) % u32(p.a);
        let angle = f32(step_index) / pow(p.b, f32(j - j%2u) / f32(p.cols));
        let sign = select(-p.c, p.c, j%2u == 1u);
        dst[i] = x[i] * cos(angle) + sign * x[i ^ 1u] * sin(angle);
        """
    if op in (Op.RMS, Op.RMS_BACK):
        body = """
        let offset = i * p.cols;
        var sum2 = 0.0;
        for (var j=0u; j<p.cols; j++) { sum2 += x[offset+j] * x[offset+j]; }
        let inv = inverseSqrt(sum2 / f32(p.cols) + p.a);
        """
        if op == Op.RMS:
            return body + "for (var j=0u; j<p.cols; j++) { dst[offset+j] = x[offset+j] * inv; }"
        return body + """
        var dot_sum = 0.0;
        for (var j=0u; j<p.cols; j++) { dot_sum += (x[offset+j] * inv) * y[offset+j]; }
        let mean = dot_sum / f32(p.cols);
        for (var j=0u; j<p.cols; j++) {
            dst[offset+j] = (y[offset+j] - (x[offset+j] * inv) * mean) * inv;
        }
        """
    if op in (Op.LOGSM, Op.NLL, Op.NLL_BACK):
        body = "let offset = i * p.cols;"
        if op == Op.NLL:
            body += "if (y[i] < 0) { dst[i] = 0.0; return; }"
        if op == Op.NLL_BACK:
            body += "if (y[i] < 0) { for (var j=0u; j<p.cols; j++) { dst[offset+j]=0.0; } return; }"
        body += """
        var top = x[offset];
        for (var j=1u; j<p.cols; j++) { top = max(top, x[offset+j]); }
        var total = 0.0;
        for (var j=0u; j<p.cols; j++) { total += exp(x[offset+j] - top); }
        """
        if op == Op.NLL:
            return body + "dst[i] = log(total) - (x[offset+u32(y[i])] - top);"
        if op == Op.NLL_BACK:
            return body + """
            for (var j=0u; j<p.cols; j++) {
                let prob = exp(x[offset+j] - top) / total;
                dst[offset+j] = (prob - select(0.0, 1.0, j == u32(y[i]))) * z[i];
            }
            """
        return body + """
        let norm = log(total);
        for (var j=0u; j<p.cols; j++) { dst[offset+j] = (x[offset+j] - top) - norm; }
        """
    limit, index = ("cols", "i*p.cols+j") if op == Op.ROW_SUM else ("rows", "j*p.cols+i")
    return f"""
        var total = 0.0;
        for (var j=0u; j<p.{limit}; j++) {{ total += x[{index}]; }}
        dst[i] = total;
    """


# One workgroup owns a matrix. Reduce the maximum first to avoid squaring
# unscaled gradients, then divide by the clamped Frobenius norm on device.
_UNIT = """
var<workgroup> scratch: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane: u32) {
    var peak = p.a;
    for (var i=lane; i<p.n; i+=256u) { peak = max(peak, abs(x[i])); }
    scratch[lane] = peak;
    workgroupBarrier();
    for (var step=128u; step>0u; step/=2u) {
        if (lane < step) { scratch[lane] = max(scratch[lane], scratch[lane+step]); }
        workgroupBarrier();
    }
    let scale = scratch[0];
    workgroupBarrier();
    var total = 0.0;
    for (var i=lane; i<p.n; i+=256u) {
        let v = x[i] / scale;
        total += v*v;
    }
    scratch[lane] = total;
    workgroupBarrier();
    for (var step=128u; step>0u; step/=2u) {
        if (lane < step) { scratch[lane] += scratch[lane+step]; }
        workgroupBarrier();
    }
    let denom = max(sqrt(scratch[0]), p.a / scale);
    for (var i=lane; i<p.n; i+=256u) { dst[i] = (x[i] / scale) / denom; }
}
"""


# One workgroup per query head. Page addresses come from the per-tick
# metadata. Online softmax keeps only the running maximum, mass and vector.
_PAGED = """
var<workgroup> partial: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.y * (p.width / 64u) + group.x;
    let d = u32(p.a);
    let heads = p.cols / d;
    let row = i / heads;
    if (row >= p.rows) { return; }
    let base = i * d;
    let kv = (i % heads) / u32(p.b) * d;
    let block = u32(p.c);
    let last = w[2u * row];
    let table = w[2u * row + 1u];
    var peak = -3.40282346e38;
    var total = 0.0;
    for (var j=lane; j<d; j+=64u) { dst[base+j] = 0.0; }
    for (var t=0u; t<=last; t++) {
        let physical = w[table+t/block] * block + t%block;
        let src = physical * u32(p.d) + kv;
        var dot = 0.0;
        for (var j=lane; j<d; j+=64u) { dot += x[base+j] * y[src+j]; }
        partial[lane] = dot;
        workgroupBarrier();
        for (var step=32u; step>0u; step/=2u) {
            if (lane < step) { partial[lane] += partial[lane+step]; }
            workgroupBarrier();
        }
        let score = partial[0] * inverseSqrt(p.a);
        workgroupBarrier();
        let new_peak = max(peak, score);
        let old = exp(peak-new_peak);
        let add = exp(score-new_peak);
        for (var j=lane; j<d; j+=64u) { dst[base+j] = old*dst[base+j] + add*z[src+j]; }
        total = old*total + add;
        peak = new_peak;
    }
    for (var j=lane; j<d; j+=64u) { dst[base+j] /= total; }
}
"""


@lru_cache(maxsize=64)
def _pipeline(engine, op, count):
    def element(name):
        if (op == Op.PACK16 and name == "dst") or (op == Op.EXPAND16 and name == "x"):
            return "u32"
        if op == Op.TOKEN_ROWS:
            return "i32"
        if (name == "w" and op != Op.VOCAB_GRAD) or (name == "y" and op in (Op.PACKED, Op.PACKED_DX)):
            return "u32"
        return "i32" if name == "y" and op in (Op.GATHER, Op.SCATTER, Op.NLL, Op.NLL_BACK, Op.VOCAB_TARGET, Op.VOCAB_GRAD) else "f32"

    buffers = [f"@group(0) @binding({i+1}) var<storage,read> {name}: array<{element(name)}>;"
               for i, name in enumerate("xyzw"[:count])]
    source = f"""
    struct Params {{ rows:u32, cols:u32, n:u32, width:u32, a:f32, b:f32, c:f32, d:f32 }}
    @group(0) @binding(0) var<storage,read> p: Params;
    {' '.join(buffers)}
    @group(0) @binding({count+1}) var<storage,read_write> dst: array<{element("dst")}>;
    """
    if op in (Op.PACKED, Op.PACKED_DX):
        from ._web_packed import projection
        source += projection(op == Op.PACKED_DX)
    else:
        source += _UNIT if op == Op.UNIT else _PAGED if op == Op.PAGED_ATTENTION else f"""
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
    if op in (Op.VOCAB_TARGET, Op.ROW_PEAK, Op.ROW_SUM, Op.LOGSM, Op.RMS, Op.RMS_BACK, Op.NLL, Op.NLL_BACK):
        count = rows
    elif op in (Op.COL_SUM, Op.SCATTER):
        count = cols
    else:
        count = rows * cols
    if op == Op.PACK16:
        count = (count + 1) // 2
    groups = 1 if op == Op.UNIT else (count + 63) // 64
    if op == Op.PAGED_ATTENTION:
        groups = rows * (cols // int(params[0]))
    elif op in (Op.PACKED, Op.PACKED_DX):
        groups = ((rows + 15) // 16) * ((cols + 15) // 16)
    width = min(groups, engine.limit)
    header = engine.upload(struct.pack("4I4f", rows, cols, count, width * 64, *params, *([0.] * (4-len(params)))))
    engine.dispatch(pipeline, (header, *buffers, dst), width, (groups + width - 1) // width)
