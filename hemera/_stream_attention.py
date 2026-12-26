"""Bound resident score storage by splitting queries and replaying their softmax."""
import math

from ._kernels import Op
from ._online_attention import OnlineAttention
from ._reverse import apply, record
from .devices import require_same_device
from .dtypes import float32, int32
from .tensor import _LIMIT, _mixed, _shape, no_grad, tensor


def _tiles(q, k, causal):
    rows = min(32, _LIMIT // k.shape[0])
    for start in range(0, q.shape[0], rows):
        end = min(start + rows, q.shape[0])
        indices = None
        tile = q
        if end - start != q.shape[0]:
            indices = q._stream.tokens(tensor(list(range(start, end)), dtype=int32))
            tile = q.gather_rows(indices)
        scores = tile.matmul(k, transpose_right=True) * (1. / math.sqrt(q.shape[1]))
        if causal:
            scores = apply(q._stream, Op.CAUSAL, scores.shape, (scores,), (start,))
        yield indices, tile, scores.softmax()


def _place(part, indices, rows):
    if indices is None:
        return part
    return apply(part._stream, Op.SCATTER, (rows, part.shape[1]), (part, indices), (rows,),
                 layout=part.shape)


def _add(total, delta):
    return delta if total is None else total + delta


def attention(q, k, v, causal, implementation):
    from .streams import StreamTensor
    if any(not isinstance(x, StreamTensor) or x.ndim != 2 or x.dtype != float32 for x in (q, k, v)):
        raise ValueError("Resident attention expects three FP32 [time, features] matrices")
    require_same_device(q, k, v)
    if q.shape[1] != k.shape[1] or k.shape[0] != v.shape[0]:
        raise ValueError("Attention requires matching Q/K widths and K/V lengths")
    _shape((q.shape[0], v.shape[1]))
    if implementation == "online":
        plan = OnlineAttention(q._stream, q.shape[0], k.shape[0], causal)
        with no_grad(), _mixed.set(False):
            output, stats = plan.forward(q, k, v)
        return record(output, "online_attention", (q, k, v), (plan, stats))
    # No full mask or score tensor survives the forward. The node retains
    # the original Q/K/V and their versions, and recomputes each probability tile.
    output = None
    with no_grad(), _mixed.set(False):
        for indices, _, probs in _tiles(q, k, causal):
            output = _add(output, _place(probs @ v, indices, q.shape[0]))
    assert output is not None
    return record(output, "attention", (q, k, v), (bool(causal),))


def gradients(output, grad):
    q, k, v = output._node.parents
    if output._node.op == "online_attention":
        plan, stats = output._node.params
        needs = (q.requires_grad, k.requires_grad, v.requires_grad)
        grads = plan.reverse(q, k, v, output, grad, stats, needs)
        for parent, value in zip((q, k, v), grads, strict=True):
            if value is not None:
                yield parent, value
        return
    causal, = output._node.params
    dq = dk = dv = None
    for indices, query, probs in _tiles(q, k, causal):
        g = grad if indices is None else grad.gather_rows(indices)
        if v.requires_grad:
            dv = _add(dv, probs.matmul(g, transpose_left=True))
        if q.requires_grad or k.requires_grad:
            dp = g.matmul(v, transpose_right=True)
            dot = apply(q._stream, Op.ROW_SUM, (probs.shape[0], 1), (dp * probs,), layout=probs.shape)
            ds = probs * (dp - apply(q._stream, Op.EXPAND, probs.shape, (dot,))) * (1. / math.sqrt(q.shape[1]))
            if q.requires_grad:
                dq = _add(dq, _place(ds @ k, indices, q.shape[0]))
            if k.requires_grad:
                dk = _add(dk, ds.matmul(query, transpose_left=True))
    for parent, value in ((q, dq), (k, dk), (v, dv)):
        if value is not None:
            yield parent, value
