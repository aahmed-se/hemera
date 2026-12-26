"""Batched causal attention on training streams with shared key and value heads."""

from math import sqrt
from ._kernels import Op
from ._online_attention import OnlineAttention, gather_panel
from ._reverse import apply, fill, record
from .dtypes import int32
from .tensor import _LIMIT, _mixed, _shape, no_grad, tensor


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
        self.online = None
        self.tiles = []
        if config.attention == "online":
            self.online = OnlineAttention(stream, time, time, True, tile_rows, batch * h, batch * kv)
            return
        limit = min(tile_rows, time, _LIMIT // (batch * h * time))
        if limit < 1:
            raise ValueError("One attention row exceeds the tensor capacity")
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
            self._rotate(gather_panel(q, self.pack_q, self.queries, self.width), 1),
            self._rotate(gather_panel(k, self.pack_k, self.keys, self.width), 1),
            gather_panel(v, self.pack_k, self.keys, self.width),
        )

    def _slice(self, x, indices, size):
        if indices is None:
            return x
        return gather_panel(x, indices, (x.shape[0], x.shape[1] // self.time * size, self.width), self.width)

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
        out = stats = None
        with no_grad(), _mixed.set(False):
            q, k, v = self._pack(query, key, value)
            if self.online is not None:
                out, stats = self.online.forward(q, k, v)
            else:
                for _, probs, indices, _ in self._tiles(q, k):
                    out = _sum(out, self._place(probs @ v, indices))
            merged = gather_panel(out, self.merge_q, self.output, self.width)
        return record(merged, "grouped_attention", (query, key, value), (self, stats))

    def gradients(self, query, key, value, output, grad, stats):
        # Repack the original projections and replay one probability tile
        # at a time. Online row statistics belong to this particular forward.
        q, k, v = self._pack(query, key, value)
        g = gather_panel(grad, self.pack_q, self.queries, self.width)
        if self.online is not None:
            saved = gather_panel(output, self.pack_q, self.queries, self.width)
            needs = (query.requires_grad, key.requires_grad, value.requires_grad)
            dq, dk, dv = self.online.reverse(q, k, v, saved, g, stats, needs)
        else:
            dq, dk, dv = self._tiled_gradients(q, k, v, g, query, key, value)
        if dq is not None:
            yield query, gather_panel(self._rotate(dq, -1), self.merge_q, self.output, self.width)
        if dk is not None:
            yield key, gather_panel(self._rotate(dk, -1), self.merge_k, self.kv_output, self.width)
        if dv is not None:
            yield value, gather_panel(dv, self.merge_k, self.kv_output, self.width)

    def _tiled_gradients(self, q, k, v, g, query, key, value):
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
        return dq, dk, dv
