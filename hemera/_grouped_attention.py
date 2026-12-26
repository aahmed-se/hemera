"""Batched causal attention on training streams with shared key and value heads."""

from math import sqrt
from ._kernels import Op
from ._reverse import apply, fill, record
from .dtypes import int32
from .tensor import _LIMIT, _mixed, _shape, no_grad, tensor


def _map(x, indices, shape, width):
    """Gather feature rows, keeping the underlying stream allocation private."""
    rows = x.numel() // width
    return apply(x._stream, Op.GATHER, shape, (x, indices), (rows,), layout=(indices.numel(), width))


def _sum(total, term):
    return term if total is None else total + term


class GroupedAttention:
    """One set of position maps shared by all layers and updates of a given shape.

    Fold query heads within each KV group into the matrix row dimension.
    K and V stay compact. The transposed products in reverse naturally sum
    contributions from all query heads using the same KV head.
    """

    def __init__(self, stream, config, batch, time, tile_rows):
        h, kv = config.heads, config.kv_heads
        d = config.width // h
        groups = h // kv
        self.batch, self.time = batch, time
        self.width, self.heads = d, h
        self.base = config.rope_base
        self.queries = _shape((batch * kv, groups * time, d))
        self.keys = _shape((batch * kv, time, d))
        self.output = (batch, time, h * d)
        self.kv_output = (batch, time, kv * d)
        limit = min(tile_rows, time, _LIMIT // (batch * h * time))
        if limit < 1:
            raise ValueError("One attention row exceeds the tensor capacity")

        def ids(values):
            return stream.tokens(tensor(list(values), dtype=int32))

        def permutations(count):
            # [batch, time, head, lane] <-> [batch, head, time, lane]
            pack = ids(
                (b * time + t) * count + j for b in range(batch) for j in range(count) for t in range(time)
            )
            merge = ids(
                (b * count + j) * time + t for b in range(batch) for t in range(time) for j in range(count)
            )
            return pack, merge

        self.pack_q, self.merge_q = permutations(h)
        self.pack_k, self.merge_k = (self.pack_q, self.merge_q) if h == kv else permutations(kv)
        self.tiles = []
        for start in range(0, time, limit):
            size = min(time - start, limit)
            indices = None
            if size != time:
                indices = ids(j * time + t for j in range(batch * h) for t in range(start, start + size))
            self.tiles.append((start, size, indices))

    def _rotate(self, x, sign):
        return apply(x._stream, Op.ROPE, x.shape, (x,), (self.time, self.base, sign))

    def _pack(self, q, k, v):
        return (
            self._rotate(_map(q, self.pack_q, self.queries, self.width), 1),
            self._rotate(_map(k, self.pack_k, self.keys, self.width), 1),
            _map(v, self.pack_k, self.keys, self.width),
        )

    def _slice(self, x, indices, size):
        if indices is None:
            return x
        return _map(x, indices, (x.shape[0], x.shape[1] // self.time * size, self.width), self.width)

    def _place(self, x, indices):
        if indices is None:
            return x
        return apply(
            x._stream,
            Op.SCATTER,
            self.queries,
            (x, indices),
            (self.batch * self.heads * self.time,),
            layout=(indices.numel(), self.width),
        )

    def _tiles(self, q, k):
        stream = q._stream
        for start, size, indices in self.tiles:
            query = self._slice(q, indices, size)
            scores = query.matmul(k, transpose_right=True) * (1.0 / sqrt(self.width))
            # Generate the causal mask locally, then broadcast the same
            # query positions across examples and heads. Never upload a mask.
            zeros = fill(stream, (size, self.time), 0.0)
            mask = apply(stream, Op.CAUSAL, zeros.shape, (zeros,), (start,))
            mask = apply(
                stream, Op.REPEAT, scores.shape, (mask,), layout=(self.batch * self.heads, size * self.time)
            )
            yield query, (scores + mask).softmax(), indices, size

    def __call__(self, query, key, value):
        out = None
        with no_grad(), _mixed.set(False):
            q, k, v = self._pack(query, key, value)
            for _, probs, indices, _ in self._tiles(q, k):
                out = _sum(out, self._place(probs @ v, indices))
            merged = _map(out, self.merge_q, self.output, self.width)
        return record(merged, "grouped_attention", (query, key, value), (self,))

    def gradients(self, query, key, value, grad):
        # Replay one tile at a time. The tape retains the original projections
        # and the plan, never a sequence-length squared probability tensor.
        q, k, v = self._pack(query, key, value)
        g = _map(grad, self.pack_q, self.queries, self.width)
        dq = dk = dv = None
        for qt, probs, indices, size in self._tiles(q, k):
            gt = self._slice(g, indices, size)
            if value.requires_grad:
                dv = _sum(dv, probs.matmul(gt, transpose_left=True))
            if not (query.requires_grad or key.requires_grad):
                continue
            dp = gt.matmul(v, transpose_right=True)
            rows = self.batch * self.heads * size
            dot = apply(q._stream, Op.ROW_SUM, (rows, 1), (dp * probs,), layout=(rows, self.time))
            ds = probs * (dp - apply(q._stream, Op.EXPAND, probs.shape, (dot,))) * (1.0 / sqrt(self.width))
            if query.requires_grad:
                dq = _sum(dq, self._place(ds @ k, indices))
            if key.requires_grad:
                dk = _sum(dk, ds.matmul(qt, transpose_left=True))
        if dq is not None:
            yield query, _map(self._rotate(dq, -1), self.merge_q, self.output, self.width)
        if dk is not None:
            yield key, _map(self._rotate(dk, -1), self.merge_k, self.kv_output, self.width)
        if dv is not None:
            yield value, _map(dv, self.merge_k, self.kv_output, self.width)
