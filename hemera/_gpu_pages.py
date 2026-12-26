"""Dense FP32 decoder on private persistent Metal or WebGPU buffers."""
from array import array
import math
from typing import NamedTuple

from . import _native, profiler
from ._kernels import Op, gpu_op
from .devices import METAL, DeviceTensor, upload
from .tensor import _LIMIT, _leaf, _shape


class _Block(NamedTuple):
    attention_norm: DeviceTensor
    q: DeviceTensor
    k: DeviceTensor
    v: DeviceTensor
    out: DeviceTensor
    ffn_norm: DeviceTensor
    gate: DeviceTensor
    up: DeviceTensor
    down: DeviceTensor
    keys: DeviceTensor
    values: DeviceTensor


def _copy_rows(src, dst, rows):
    """Append only the newly computed rows. Unused pool cells stay inaccessible."""
    cols = src.shape[1]
    if src.device == METAL:
        _native.metal_copy_rows(src._handle(), dst._handle(), cols, rows)
        return
    engine = src._engine
    with engine.lock:
        encoder = engine.device.create_command_encoder()
        i = 0
        while i < len(rows):
            j = i + 1
            while j < len(rows) and rows[j] == rows[j-1] + 1:
                j += 1
            encoder.copy_buffer_to_buffer(src._live(), i * cols * 4, dst._live(),
                                          rows[i] * cols * 4, (j-i) * cols * 4)
            i = j
        engine.device.queue.submit([encoder.finish()])


def _indices(values, device):
    # GPU transport uses four-byte cells. Preserve the unsigned index bits.
    raw = array("f")
    raw.frombytes(array("I", values).tobytes())
    return upload(_leaf(_shape((len(raw),)), raw), device)


def _gather(table, indices):
    rows, cols = table.shape
    return gpu_op(table.device, Op.GATHER, _shape((indices.numel(), cols)), (table, indices), (rows,))


def _norm(x, weight):
    unit = gpu_op(x.device, Op.RMS, x.shape, (x,), (1e-6,))
    scale = gpu_op(x.device, Op.REPEAT, x.shape, (weight,))
    return gpu_op(x.device, Op.MUL, x.shape, (unit, scale))


def _project(x, weight):
    return x.matmul(weight, transpose_right=True)


def _residual(x, branch):
    return gpu_op(x.device, Op.LINEAR, x.shape, (x, branch), (1., 1.))


class _Plan:
    """Build one address plan per ragged tick and reuse it across all layers."""
    def __init__(self, device, cfg, layout, state, segments, tokens):
        block, pages, slots = layout[8:11]
        counts = segments[1::2]
        head = cfg.width // cfg.heads
        self.rope = (head, cfg.rope_base)
        self.params = (head, cfg.heads // cfg.kv_heads, block, cfg.kv_heads * head)
        self.writes = array("Q")
        self.tiles = []
        index_bytes = 0
        positions, last = array("f"), []
        table = array("I")
        metadata = array("I")
        tables = {slot: [0] * ((state[slot]+block-1)//block) for slot in segments[::2]}
        for page in range(pages):
            owner = state[slots+page]-1
            if owner in tables:
                tables[owner][state[slots+pages+page]] = page
        for (slot, mapping), count in zip(tables.items(), counts, strict=True):
            end = state[slot]
            offset = len(positions)
            start = end-count
            for t in range(start, end):
                self.writes.append(mapping[t//block]*block + t%block)
                positions.append(t)
                if device != METAL:
                    metadata.extend((t, 2*len(tokens) + len(table)))
            last.append(len(positions)-1)
            if device == METAL:
                # Bound the temporary attention score tile on long prefills.
                tile = min(64, _LIMIT // (cfg.heads * end))
                if not tile:
                    raise ValueError("Metal attention history exceeds the per-tensor limit")
                # Reuse one physical row map per slot, even for a long prefill.
                ki = _indices((mapping[t//block]*block + t%block for t in range(end)), device)
                index_bytes += ki.nbytes
                for i in range(0, count, tile):
                    rows = min(tile, count-i)
                    qi = _indices(range(offset+i, offset+i+rows), device)
                    index_bytes += qi.nbytes
                    self.tiles.append((qi, ki, len(tokens), pages*block, end, cfg.heads, cfg.kv_heads, start+i+rows))
            else:
                table.extend(mapping)
        self.ids = _indices(tokens, device)
        self.last = _indices(last, device)
        self.positions = upload(_leaf((len(tokens), 1), positions), device)
        self.metadata = None if device == METAL else _indices(metadata + table, device)
        self.input_bytes = self.ids.nbytes + self.last.nbytes + self.positions.nbytes + (
            self.metadata.nbytes if self.metadata is not None else index_bytes)

    def rotate(self, x):
        return gpu_op(x.device, Op.PAGED_ROPE, x.shape, (x, self.positions), self.rope)

    def attention(self, q, layer):
        inputs = (q, layer.keys, layer.values)
        if self.metadata is not None:
            return gpu_op(q.device, Op.PAGED_ATTENTION, q.shape, (*inputs, self.metadata), self.params)
        dest = None
        start = 0
        for qi, ki, *params in self.tiles:
            shape = (qi.numel(), q.shape[1])
            result = gpu_op(q.device, Op.PAGED_ATTENTION, shape, (*inputs, qi, ki), params)
            if shape == q.shape:
                return result
            if dest is None:
                dest = gpu_op(q.device, Op.FILL, q.shape, params=(0.,))
            _copy_rows(result, dest, array("Q", range(start, start+shape[0])))
            start += shape[0]
        return dest


class GPUDecoder:
    """The enclosing PagedKVCache serializes append, release and close."""
    def __init__(self, cfg, device, layout, weights):
        self.config = cfg
        self.device = device.resolve()
        self.layout = layout
        self.weight_bytes = len(weights) * 4
        self.input_bytes = self.output_bytes = 0
        self._owned = []
        d = cfg.width
        kv = cfg.kv_heads * (d // cfg.heads)
        hidden = cfg.hidden
        pool = (layout[8]*layout[9], kv)
        offset = 0

        def take(*shape):
            nonlocal offset
            n = math.prod(_shape(shape))
            value = upload(_leaf(shape, weights[offset:offset+n]), self.device)
            offset += n
            self._owned.append(value)
            return value

        def empty():
            value = gpu_op(self.device, Op.FILL, pool, params=(0.,))
            self._owned.append(value)
            return value

        self.embedding = take(cfg.vocab_size, d)
        self.layers = [_Block(take(d), take(d, d), take(kv, d), take(kv, d), take(d, d),
                              take(d), take(hidden, d), take(hidden, d), take(d, hidden), empty(), empty())
                       for _ in range(cfg.layers)]
        self.norm = take(d)
        if offset != len(weights):
            raise ValueError("Unexpected decoder snapshot length")

    def close(self):
        for buffer in self._owned:
            buffer.close()

    def forward(self, state, segments, tokens):
        plan = _Plan(self.device, self.config, self.layout, state, segments, tokens)
        self.input_bytes += plan.input_bytes
        with profiler.record_function("resident decoder", category="inference", device=str(self.device),
                                      input_bytes=plan.input_bytes, output_bytes=plan.last.numel() *
                                      self.config.vocab_size * 4):
            x = _gather(self.embedding, plan.ids)
            for layer in self.layers:
                h = _norm(x, layer.attention_norm)
                q = plan.rotate(_project(h, layer.q))
                _copy_rows(plan.rotate(_project(h, layer.k)), layer.keys, plan.writes)
                _copy_rows(_project(h, layer.v), layer.values, plan.writes)
                mixed = plan.attention(q, layer)
                x = _residual(x, _project(mixed, layer.out))
                y = _norm(x, layer.ffn_norm)
                gate, up = _project(y, layer.gate), _project(y, layer.up)
                hidden = gpu_op(self.device, Op.SWIGLU, gate.shape, (gate, up))
                x = _residual(x, _project(hidden, layer.down))
            last = _norm(_gather(x, plan.last), self.norm)
            result = _project(last, self.embedding).cpu()
            self.output_bytes += result.numel() * 4
            if not all(map(math.isfinite, result._read())):
                raise ValueError("Nonfinite generation logits")
            return result
