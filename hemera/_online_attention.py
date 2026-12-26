"""Two-axis online attention for FP32 stream matrices and packed grouped heads."""

from math import sqrt

from ._reverse import Op, apply, fill, join_rows
from .dtypes import int32
from .tensor import _LIMIT, tensor


def gather_panel(x, ids, shape, width):
    """Map rows of width features, which can be a single head in a wider projection."""
    return apply(x._stream, Op.GATHER, shape, (x, ids), (x.numel() // width,), layout=(ids.numel(), width))


class _Panels:
    """Split packed [batch*kv, groups*time, width] or plain [time, width] matrices."""

    def __init__(self, stream, length, step, heads):
        self.length, self.heads = length, heads
        self.spans = [(start, min(step, length - start)) for start in range(0, length, step)]
        self.indices = []
        self.undo = None
        if heads > 1 and len(self.spans) > 1:
            # Reuse the same integer maps for Q, O, dO and dQ (or K, V, dK and dV).
            inverse = [0] * (heads * length)
            for start, size in self.spans:
                rows = [h * length + t for h in range(heads) for t in range(start, start + size)]
                for i, pos in enumerate(rows):
                    inverse[pos] = heads * start + i
                self.indices.append(stream.tokens(tensor(rows, dtype=int32)))
            self.undo = stream.tokens(tensor(inverse, dtype=int32))

    def take(self, x, i):
        if len(self.spans) == 1:
            return x
        start, size = self.spans[i]
        width = x.shape[-1]
        shape = (*x.shape[:-2], x.shape[-2] // self.length * size, width)
        if self.indices:
            return gather_panel(x, self.indices[i], shape, width)
        return apply(x._stream, Op.ROWS, shape, (x,), (self.length, start))

    def merge(self, parts, shape):
        joined = join_rows(parts, shape)
        return joined if self.undo is None else gather_panel(joined, self.undo, shape, shape[-1])


def _reduce(x, op=Op.ROW_SUM, *extra):
    rows = x.numel() // x.shape[-1]
    return apply(x._stream, op, (rows, 1), (x, *extra), layout=(rows, x.shape[-1]))


def _rows(x, factor, op=Op.ROW_MUL):
    return apply(x._stream, op, x.shape, (x, factor))


def _accumulate(total, a, b, *, transpose=False):
    if total is None:
        return a.matmul(b, transpose_left=transpose)
    return total.addmm_(a, b, transpose_left=transpose)


class OnlineAttention:
    """Carry the peak, mass and weighted value across key panels in FP32."""

    def __init__(self, stream, queries, keys, causal, tile_rows=32, heads=1, kv_heads=1):
        self.causal = causal
        # Keep a diagonal panel's first key visible to every query in it.
        # A key boundary is always a query boundary, even for odd tile_rows.
        capacity = _LIMIT // heads
        rows = min(tile_rows, 64, (queries + 1) // 2, max(1, capacity // min(keys, 128)))
        cols = min(128, capacity // rows)
        if causal and keys > cols:
            cols = cols // rows * rows
        if queries == 1 and keys > 1:
            cols = min(cols, (keys + 1) // 2)
        self.q = _Panels(stream, queries, rows, heads)
        self.kv = _Panels(stream, keys, cols, kv_heads)

    def _scores(self, q, k, i, j):
        start, size = self.q.spans[i]
        first, count = self.kv.spans[j]
        scores = q.matmul(k, transpose_right=True)
        scale = 1.0 / sqrt(q.shape[-1])
        if self.causal and first + count > start + 1:
            return apply(q._stream, Op.CAUSAL_TILE, scores.shape, (scores,), (start - first, size, scale))
        return scores * scale

    def _visible(self, i):
        start, size = self.q.spans[i]
        if not self.causal:
            return range(len(self.kv.spans))
        width = self.kv.spans[0][1]
        return range(min(len(self.kv.spans), (start + size + width - 1) // width))

    def _panels(self, k, v):
        return [(self.kv.take(k, j), self.kv.take(v, j)) for j in range(len(self.kv.spans))]

    def forward(self, q, k, v):
        panels = self._panels(k, v)
        outputs, stats = [], []
        for i, (_, size) in enumerate(self.q.spans):
            query = self.q.take(q, i)
            peak = fill(q._stream, (self.q.heads * size, 1), -3.40282346e38)
            mass = numerator = None
            for j in self._visible(i):
                key, value = panels[j]
                scores = self._scores(query, key, i, j)
                new_peak = _reduce(scores, Op.ROW_PEAK, peak)
                weights = _rows(scores, new_peak, Op.ROW_EXP)
                del scores
                if j:
                    factor = (peak - new_peak).exp()
                    mass = mass * factor + _reduce(weights)
                    numerator = _rows(numerator, factor)
                else:
                    mass = _reduce(weights)
                numerator = _accumulate(numerator, weights, value)
                peak = new_peak
                del weights
            inv = apply(q._stream, Op.RECIPROCAL, peak.shape, (mass,))
            outputs.append(_rows(numerator, inv))
            stats.append((peak, inv))
        return self.q.merge(outputs, (*q.shape[:-1], v.shape[-1])), stats

    def reverse(self, q, k, v, output, grad, stats, needs):
        # dS = P * (dO @ V.T - rowsum(O * dO)). Recover P from QK and
        # the two saved scalars per row. No second reduction across keys.
        want_q, want_k, want_v = needs
        panels = self._panels(k, v)
        dq, dk, dv = [], [None] * len(panels), [None] * len(panels)
        for i, (peak, inv) in enumerate(stats):
            query, g = self.q.take(q, i), self.q.take(grad, i)
            dot = _reduce(self.q.take(output, i) * g) if want_q or want_k else None
            delta = None
            for j in self._visible(i):
                key, value = panels[j]
                scores = self._scores(query, key, i, j)
                probs = _rows(_rows(scores, peak, Op.ROW_EXP), inv)
                del scores
                if want_v:
                    dv[j] = _accumulate(dv[j], probs, g, transpose=True)
                if dot is not None:
                    dp = g.matmul(value, transpose_right=True)
                    ds = probs * (dp - apply(q._stream, Op.EXPAND, probs.shape, (dot,))) * (1. / sqrt(q.shape[-1]))
                    del dp
                    if want_q:
                        delta = _accumulate(delta, ds, key)
                    if want_k:
                        dk[j] = _accumulate(dk[j], ds, query, transpose=True)
                    del ds
                del probs
            if want_q:
                dq.append(delta)
        # Rectangular causal attention can leave entire trailing KV panels unused.
        for j, (key, value) in enumerate(panels):
            if want_k and dk[j] is None:
                dk[j] = fill(k._stream, key.shape, 0.)
            if want_v and dv[j] is None:
                dv[j] = fill(v._stream, value.shape, 0.)
        return (self.q.merge(dq, q.shape) if want_q else None,
                self.kv.merge(dk, k.shape) if want_k else None,
                self.kv.merge(dv, v.shape) if want_v else None)
