"""Vocabulary-parallel cross entropy with token-sized host reductions and local replay."""

from array import array
import math

from ._reverse import Op, apply, fill, join_rows, record
from ._tensor_layout import join_features
from .dtypes import int32
from .tensor import _leaf, _mixed, _shape, no_grad


def gather_logits(parts, size):
    """Only an explicit full-output call assembles logits on the first stream."""
    shape = _shape((*parts[0].shape[:-1], size))
    pending = [t.cpu_async() for t in parts]
    result = join_features([e.wait() for e in pending], shape)
    return record(parts[0]._stream.upload(result), "gather_logits", tuple(parts), ())


def split_logits(parts, grad):
    data = grad.cpu()._read()
    first = 0
    for part in parts:
        size = part.shape[-1]
        values = array("f")
        for row in range(first, len(data), grad.shape[-1]):
            values.extend(data[row:row+size])
        yield part, part._stream.upload(_leaf(part.shape, values))
        first += size


def _rows(x, first, count):
    width = x.shape[-1]
    return apply(x._stream, Op.ROWS, (count, width), (x,), (x.numel() // width, first))


def _local(x, weight, first, ids, span):
    s = x._stream
    count = len(ids)
    a, b = span
    local = array("i", (j-a if a <= j < b else -100 for j in ids))
    labels = s.tokens(_leaf((count,), local, dtype=int32))
    scores = _rows(x, first, count).matmul(weight, transpose_right=True)
    shape = (count, 1)
    low = fill(s, shape, -3.40282346e38)
    peak = apply(s, Op.ROW_PEAK, shape, (scores, low), layout=scores.shape)
    mass = apply(s, Op.ROW_SUM, shape, (apply(s, Op.ROW_EXP, scores.shape, (scores, peak)),),
                 layout=scores.shape)
    picked = apply(s, Op.VOCAB_TARGET, shape, (scores, labels), layout=scores.shape)
    # Queue all ranks before waiting for any host statistic.
    return labels, (peak.cpu_async(), mass.cpu_async(), picked.cpu_async())


def _combine(pending, ids):
    # Each rank has its own maximum. Rescale the masses before summing.
    # Host arithmetic uses Python floats, saved row statistics use FP32.
    stats = [tuple(e.wait()._read() for e in events) for _, events in pending]
    peaks, inverse = array("f"), array("f")
    loss = 0.
    for i, token in enumerate(ids):
        peak = max(p[i] for p, _, _ in stats)
        if token == -100:
            peaks.append(peak)
            inverse.append(0.)
            continue
        mass = sum(m[i] * math.exp(p[i] - peak) for p, m, _ in stats)
        target = sum(t[i] for _, _, t in stats)
        loss += (peak - target) + math.log(mass)
        peaks.append(peak)
        inverse.append(1. / mass)
    return loss, peaks, inverse


def vocab_loss(inputs, weights, targets, spans, tile):
    if precision := _mixed.get():
        bf = precision == "bfloat16"
        inputs = [apply(x._stream, Op.ROUND16, x.shape, (x,), (bf,)) for x in inputs]
        weights = [apply(w._stream, Op.ROUND16, w.shape, (w,), (bf,)) for w in weights]
    data = targets.cpu()._read()
    saved = []
    total = 0.
    with no_grad(), _mixed.set(False):
        for first in range(0, len(data), tile):
            ids = data[first:first+tile]
            pending = [_local(x, w, first, ids, span)
                       for x, w, span in zip(inputs, weights, spans, strict=True)]
            loss, peak, inverse = _combine(pending, ids)
            total += loss
            saved.append((first, [labels for labels, _ in pending], peak, inverse))
        result = targets._stream.upload(_leaf((), array("f", [total / targets._slot.valid_tokens])))
    return record(result, "vocab_loss", (*inputs, *weights, targets), (saved,))


def gradients(parents, saved, gradient):
    ranks = (len(parents) - 1) // 2
    inputs, weights = parents[:ranks], parents[ranks:-1]
    seed = gradient.cpu().item() / parents[-1]._slot.valid_tokens
    pieces = [[] for _ in inputs]
    dw = []
    for first, labels, peaks, inverse in saved:
        count = len(peaks)
        for i, (x, w, ids) in enumerate(zip(inputs, weights, labels, strict=True)):
            s = x._stream
            panel = _rows(x, first, count)
            scores = panel.matmul(w, transpose_right=True)
            maximum = s.upload(_leaf((count, 1), peaks))
            inv = s.upload(_leaf((count, 1), inverse))
            delta = apply(s, Op.VOCAB_GRAD, scores.shape, (scores, ids, maximum, inv)) * seed
            pieces[i].append(delta @ w)
            if first == 0:
                dw.append(delta.matmul(panel, transpose_left=True))
            else:
                dw[i].addmm_(delta, panel, transpose_left=True)
            del scores, delta
        # Limit outstanding vocabulary scratch to a single chunk per stream.
        if first + count < parents[-1].numel():
            for item in dw:
                item.wait()
    for x, chunks in zip(inputs, pieces, strict=True):
        if x.requires_grad:
            # One chunk still needs its original batch/time axes.
            if len(chunks) == 1:
                yield x, apply(x._stream, Op.ROWS, x.shape, (chunks[0],), (chunks[0].shape[0], 0))
            else:
                yield x, join_rows(chunks, x.shape)
    yield from zip(weights, dw, strict=True)
