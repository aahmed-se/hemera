"""Token-wise output projection and cross entropy with bounded logits storage."""

from ._reverse import Op, apply, record, scale
from .tensor import _mixed, no_grad


def _chunks(hidden, targets, limit):
    rows, width = targets.numel(), hidden.shape[-1]
    for first in range(0, rows, limit):
        size = min(rows - first, limit)
        x = apply(hidden._stream, Op.ROWS, (size, width), (hidden,), (rows, first))
        ids = apply(hidden._stream, Op.TOKEN_ROWS, (size,), (targets,), (rows, first), layout=(size, 1))
        yield x, ids, first + size == rows


def chunked_loss(hidden, head, targets, limit):
    # Match StreamTensor.matmul's autocast rule. Round each operand once,
    # and let the normal ROUND16 adjoint pass through the FP32 gradient.
    stream = hidden._stream
    if precision := _mixed.get():
        bf = precision == "bfloat16"
        hidden = apply(stream, Op.ROUND16, hidden.shape, (hidden,), (bf,))
        head = apply(stream, Op.ROUND16, head.shape, (head,), (bf,))
    with no_grad(), _mixed.set(False):
        total = None
        for x, ids, last in _chunks(hidden, targets, limit):
            logits = x.matmul(head, transpose_right=True)
            part = apply(stream, Op.NLL, ids.shape, (logits, ids), layout=logits.shape).sum()
            total = part if total is None else total + part
            del logits
            # A long async queue could keep several vocabulary-sized buffers
            # leased. Fence their last use without downloading tensor values.
            if not last:
                part.wait()
        # Normalise globally. A chunk is allowed to contain only ignored labels.
        result = scale(total, 1.0 / targets._slot.valid_tokens)
    return record(result, "chunked_loss", (hidden, head, targets), (limit,))


def _merge(parts, shape):
    # Join adjacent gradients in a balanced tree, avoiding repeated full-size
    # scatter buffers. The final join restores the original batch/time axes.
    while len(parts) > 1:
        joined = []
        for i in range(0, len(parts) - 1, 2):
            a, b = parts[i], parts[i + 1]
            layout = (a.shape[0] + b.shape[0], a.shape[1])
            joined.append(
                apply(
                    a._stream,
                    Op.JOIN,
                    shape if len(parts) == 2 else layout,
                    (a, b),
                    (a.shape[0],),
                    layout=layout,
                )
            )
        if len(parts) % 2:
            joined.append(parts[-1])
        parts = joined
    return parts[0]


def gradients(hidden, head, targets, gradient, limit):
    # The caller runs reverse operations untracked in FP32. Recreate one
    # logit chunk, use it for both products, then release it before the next.
    stream = hidden._stream
    seed = scale(gradient, 1.0 / targets._slot.valid_tokens)
    parts = []
    dw = None
    for x, ids, last in _chunks(hidden, targets, limit):
        logits = x.matmul(head, transpose_right=True)
        delta = apply(stream, Op.EXPAND, ids.shape, (seed,), layout=(1, ids.numel()))
        grad = apply(stream, Op.NLL_BACK, logits.shape, (logits, ids, delta))
        del logits
        if hidden.requires_grad:
            parts.append(grad @ head)
        if head.requires_grad:
            if dw is None:
                dw = grad.matmul(x, transpose_left=True)
            else:
                dw.addmm_(grad, x, transpose_left=True)
        del grad
        if not last:
            (dw if dw is not None else parts[-1]).wait()
    if parts:
        yield hidden, _merge(parts, hidden.shape)
    if dw is not None:
        yield head, dw
