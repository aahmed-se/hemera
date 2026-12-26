"""Reverse mode for explicitly placed buffers. The tape holds metadata and handles only."""
from ctypes import c_float
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from . import profiler
from ._activation import _cast, expand
from ._kernels import Op, dispatch
from .devices import CPU, METAL, DeviceError, require_same_device
from .dtypes import float32, int32
from .tensor import _mixed, _record, _shape, no_grad

if TYPE_CHECKING:
    from .streams import StreamTensor


@dataclass(frozen=True, slots=True)
class Node:
    op: Op | str
    parents: tuple[StreamTensor, ...]
    versions: tuple[int, ...]
    params: tuple


def record(result, op, parents, params):
    if _record.get() and any(t.requires_grad for t in parents):
        result._node = Node(op, parents, tuple(t._version for t in parents), params)
        result._tracked = True
    return result


def apply(stream, op, shape, inputs=(), params=(), *, layout=None):
    if inputs:
        require_same_device(*inputs)
        indexed = op in (Op.GATHER, Op.SCATTER, Op.NLL, Op.NLL_BACK, Op.PACKED, Op.PACKED_DX,
                         Op.VOCAB_TARGET, Op.VOCAB_GRAD)
        for i, t in enumerate(inputs):
            dtype = int32 if op == Op.TOKEN_ROWS or (indexed and i == 1) else float32
            if t._stream is not stream or t.dtype != dtype:
                raise DeviceError(f"Expected {dtype} for operand {i + 1} on this stream")
    coeffs = tuple(c_float(x).value for x in params)
    if not all(map(math.isfinite, coeffs)):
        raise ValueError("Expected finite FP32 coefficients")
    rows, cols = layout or (math.prod(shape[:-1]), shape[-1] if shape else 1)
    slots = tuple(t._slot for t in inputs)
    result = stream._new(shape, int32 if op == Op.TOKEN_ROWS else float32)
    args = (stream.device, op, rows, cols, slots, coeffs, result._slot)
    stream._submit("compute", dispatch, args, reads=slots, write=result._slot)
    return record(result, op, inputs, coeffs)


def fill(stream, shape, value):
    return apply(stream, Op.FILL, shape, params=(value,))


def join_rows(parts, shape):
    # Join adjacent gradients in a balanced tree, avoiding repeated full-size
    # scatter buffers. The final join restores the original batch/time axes.
    while len(parts) > 1:
        joined = []
        for i in range(0, len(parts) - 1, 2):
            a, b = parts[i], parts[i + 1]
            width = shape[-1]
            left = a.numel() // width
            layout = (left + b.numel() // width, width)
            joined.append(
                apply(
                    a._stream,
                    Op.JOIN,
                    shape if len(parts) == 2 else layout,
                    (a, b),
                    (left,),
                    layout=layout,
                )
            )
        if len(parts) % 2:
            joined.append(parts[-1])
        parts = joined
    return parts[0]


def linear(a, b, alpha=1., beta=1.):
    require_same_device(a, b)
    if a.dtype != float32 or b.dtype != float32:
        raise DeviceError("Stream addition and subtraction require FP32 tensors")
    if a.shape != b.shape:
        # A final-axis bias is repeated over the leading axes.
        if b.ndim == 1 and a.ndim > 1 and b.shape == a.shape[-1:]:
            b = apply(a._stream, Op.REPEAT, a.shape, (b,))
        elif a.ndim == 1 and b.ndim > 1 and a.shape == b.shape[-1:]:
            a = apply(b._stream, Op.REPEAT, b.shape, (a,))
        else:
            raise ValueError("Expected equal shapes or a matching final-axis bias")
    return apply(a._stream, Op.LINEAR, a.shape, (a, b), (alpha, beta))


def scale(x, factor):
    return apply(x._stream, Op.SCALE, x.shape, (x,), (factor,))


def swiglu(gate, up, compiler):
    if compiler is None:
        return gate.silu() * up
    require_same_device(gate, up)
    if gate.shape != up.shape:
        raise ValueError("SwiGLU requires matching shapes")
    out = apply(gate._stream, Op.SWIGLU, gate.shape, (gate, up))
    compiler._stream_gate()
    return out


def rms_norm(x, weight, eps):
    if not c_float(eps).value > 0.0:
        raise ValueError("RMSNorm requires a positive FP32 epsilon")
    if weight is not None:
        require_same_device(x, weight)
        if weight.dtype != float32:
            raise DeviceError("RMSNorm needs FP32 weights")
    unit = apply(x._stream, Op.RMS, x.shape, (x,), (eps,))
    if weight is None:
        return unit
    return unit * apply(x._stream, Op.REPEAT, x.shape, (weight,))


def embedding(table, ids, dtype=float32):
    require_same_device(table, ids)
    if table.ndim != 2 or ids.dtype != int32:
        raise ValueError("Expected a matrix and integer stream IDs")
    vocab, width = table.shape
    if ids._slot.max_id >= vocab or ids._slot.valid_tokens != ids.numel():
        raise ValueError("Embedding index outside the table")
    shape = _shape((*ids.shape, width))
    if dtype == float32:
        return apply(table._stream, Op.GATHER, shape, (table, ids), (vocab,))
    # Gather backward uses only the ID map. Keep no FP32 alias of the output.
    with no_grad():
        out = _cast(apply(table._stream, Op.GATHER, shape, (table, ids), (vocab,)), dtype)
    return record(out, Op.GATHER, (table, ids), (vocab,))


def token_loss(logits, ids):
    require_same_device(logits, ids)
    if ids.dtype != int32:
        raise DeviceError("Use stream.tokens() for integer targets")
    live = ids._slot.valid_tokens
    if not live or ids._slot.max_id >= logits.shape[-1]:
        raise ValueError("Expected at least one valid token and no out-of-vocabulary targets")
    losses = apply(logits._stream, Op.NLL, ids.shape, (logits, ids),
                   layout=(ids.numel(), logits.shape[-1]))
    return losses.sum() * (1. / live)


def _reduce_batches(x, shape):
    if x.shape == shape:
        return x
    n = math.prod(shape)
    return apply(x._stream, Op.COL_SUM, shape, (x,), layout=(x.numel() // n, n))


def checkpoint_block(block, index, plan, x, buffers):
    """Retain only the block boundary and references to its existing weights."""
    if not _record.get():
        return _cast(block(index, plan, expand(x)), x.dtype)
    precision = _mixed.get()
    with no_grad():
        out = _cast(block(index, plan, expand(x)), x.dtype)
    return record(out, "decoder_block", (x, *buffers), (block, index, plan, precision))


def _replay(node, gradient):
    # Capture the exact forward plan and precision. Another batch may already
    # have replaced the model's current plan by the time backward runs.
    block, index, plan, precision = node.params
    with profiler.record_function("block replay", category="compute", layer=index):
        with _record.set(True), _mixed.set(precision):
            out = block(index, plan, expand(node.parents[0]))
    # Traverse just this block, stopping at the original input and parameters.
    # The outer traversal handles shared inputs and leaf accumulation once.
    boundary = set(node.parents)
    yield from _propagate(out, gradient, _order(out, boundary), boundary)


def _edges(y, g):
    node = y._node
    a, *rest = node.parents
    s = y._stream
    match node.op:
        case Op.PACKED:
            codes, scales = rest
            _, kind, block = node.params
            yield a, apply(s, Op.PACKED_DX, a.shape, (g, codes, scales), (g.shape[-1], kind, block))
        case Op.ROUND16 | "expand_activation":
            yield a, g
        case "gather_logits":
            from ._vocab_parallel import split_logits
            yield from split_logits(node.parents, g)
        case "vocab_loss":
            from ._vocab_parallel import gradients as vocab_gradients
            yield from vocab_gradients(node.parents, node.params[0], g)
        case "chunked_loss":
            from ._chunked_loss import gradients as chunk_gradients
            head, targets = rest
            limit, = node.params
            yield from chunk_gradients(a, head, targets, g, limit)
        case "stage_transfer":
            move, = node.params
            yield a, move(g, a._stream, backward=True, dtype=a.dtype)
        case "decoder_block":
            yield from _replay(node, g)
        case "grouped_attention":
            plan, stats = node.params
            yield from plan.gradients(*node.parents, y, g, stats)
        case "attention" | "online_attention":
            from ._stream_attention import gradients
            yield from gradients(y, g)
        case "matmul":
            b, = rest
            ta, tb = node.params
            if a.requires_grad:
                da = (b.matmul(g, transpose_left=tb, transpose_right=True) if ta else
                      g.matmul(b, transpose_right=not tb))
                yield a, _reduce_batches(da, a.shape)
            if b.requires_grad:
                db = (g.matmul(a, transpose_left=True, transpose_right=ta) if tb else
                      a.matmul(g, transpose_left=not ta))
                yield b, _reduce_batches(db, b.shape)
        case Op.LINEAR:
            for t, coef in zip(node.parents, node.params, strict=True):
                if t.requires_grad:
                    yield t, scale(g, coef)
        case Op.SWIGLU:
            b, = rest
            if a.requires_grad:
                yield a, apply(s, Op.SWIGLU_GATE, a.shape, (a, b, g))
            if b.requires_grad:
                yield b, apply(s, Op.SWIGLU_UP, b.shape, (a, g))
        case Op.MUL:
            b, = rest
            if a.requires_grad:
                yield a, g * b
            if b.requires_grad:
                yield b, g * a
        case Op.SCALE:
            yield a, scale(g, node.params[0])
        case Op.SIGMOID:
            yield a, g * (y - y * y)
        case Op.EXP:
            yield a, g * y
        case Op.LOGSM:
            cols = y.shape[-1]
            rows = y.numel() // cols
            total = apply(s, Op.ROW_SUM, (rows, 1), (g,), layout=(rows, cols))
            yield a, g - y.exp() * apply(s, Op.EXPAND, y.shape, (total,))
        case Op.ROW_SUM:
            yield a, apply(s, Op.EXPAND, a.shape, (g,), layout=(1, a.numel()))
        case Op.REPEAT:
            yield a, _reduce_batches(g, a.shape)
        case Op.RMS:
            yield a, apply(s, Op.RMS_BACK, a.shape, (a, g), node.params)
        case Op.ROPE:
            time, base, sign = node.params
            yield a, apply(s, Op.ROPE, a.shape, (g,), (time, base, -sign))
        case Op.GATHER:
            ids, = rest
            yield a, apply(s, Op.SCATTER, a.shape, (g, ids), node.params,
                           layout=(ids.numel(), a.shape[1]))
        case Op.NLL:
            ids, = rest
            yield a, apply(s, Op.NLL_BACK, a.shape, (a, ids, g))
        case _:
            raise RuntimeError(f"Missing derivative for {node.op}")


def _order(root, boundary=()):
    # Check every saved version and gradient before queuing any partial update.
    seen, order, stack = set(), [], [(root, False)]
    while stack:
        t, visited = stack.pop()
        if visited:
            order.append(t)
            continue
        if t in seen:
            continue
        seen.add(t)
        t._check_live()
        stack.append((t, True))
        if t in boundary:
            continue
        if t._node is None:
            if t.grad is not None:
                t.grad._check_live()
            continue
        for parent, saved in zip(t._node.parents, t._node.versions, strict=True):
            parent._check_live()
            if saved != parent._version:
                raise RuntimeError("A stream input changed after forward. Recompute the loss")
            if parent.requires_grad:
                stack.append((parent, False))
    return reversed(order)


def backward(root, gradient, *, into=None):
    """Accumulate into the leaves or into a private pipeline gradient table."""
    if not root.requires_grad:
        raise RuntimeError("Expected a gradient-tracked stream output")
    order = _order(root)
    with no_grad(), _mixed.set(False):
        if gradient is None:
            if root.numel() != 1:
                raise ValueError("Supply a matching stream gradient for a non-scalar output")
            seed = fill(root._stream, root.shape, 1.)
        else:
            require_same_device(root, gradient)
            if gradient.shape != root.shape or gradient.dtype != float32 or gradient.requires_grad:
                raise ValueError("Expected an untracked FP32 stream gradient of the output shape")
            seed = scale(gradient, 1.)
        for leaf, g in _propagate(root, seed, order):
            if into is None:
                leaf._grad = g if leaf.grad is None else leaf.grad + g
            else:
                into[leaf] = g if leaf not in into else into[leaf] + g


def _propagate(root, seed, order, boundary=()):
    grads = {root: seed}
    for y in order:
        g = grads.pop(y)
        if y.is_leaf or y in boundary:
            yield y, g
        else:
            for parent, delta in _edges(y, g):
                if parent.requires_grad:
                    grads[parent] = delta if parent not in grads else grads[parent] + delta


def _muon(t, opt):
    mu = c_float(opt.momentum).value
    old = opt.velocity.get(t)
    velocity = scale(t.grad, 1-mu) if old is None else linear(old, t.grad, mu, 1-mu)
    update = linear(velocity, t.grad, mu, 1-mu) if opt.nesterov else velocity
    if t.device == METAL:
        x = apply(t._stream, Op.MUON, t.shape, (update,), (opt.eps, opt.ns_steps))
    else:
        x = apply(t._stream, Op.UNIT, t.shape, (update,), (opt.eps,))
        tall = t.shape[0] > t.shape[1]
        for _ in range(opt.ns_steps):
            gram = x.matmul(x, transpose_left=tall, transpose_right=not tall)
            poly = linear(gram, gram @ gram, -4.775, 2.0315)
            x = linear(x, x @ poly if tall else poly @ x, 3.4445, 1.)
    return linear(t, x, 1-opt.lr*opt.weight_decay, -opt._rate(t.shape)), velocity


def _cpu_adam(t, opt):
    # Blood updates all three arrays in place. Snapshot into fresh private
    # buffers so failed or partial updates never overwrite live optimizer state.
    from concurrent.futures import Future
    from time import perf_counter_ns
    from . import _native
    from .tensor import _leaf

    def snapshot(src):
        out = t._stream._new(t.shape, float32)
        values = _native.zeros(t.numel()) if src is None else src.wait()._slot.data._read()[:]
        out._slot.data = _leaf(t.shape, values)
        return out, values

    first, second, k = opt.moments.get(t, (None, None, 0))
    value, w = snapshot(t)
    m, a = snapshot(first)
    v, b = snapshot(second)
    grad = t.grad.wait()._slot.data._read()
    started = perf_counter_ns() if t._stream._timing else 0
    opt._apply(w, grad, a, b, k + 1)
    if t._stream._timing:
        elapsed = perf_counter_ns() - started
        with t._stream._cv:
            t._stream._compute_ns += elapsed
    ready = Future()
    ready.set_result(None)
    for result in (value, m, v):
        result._slot.writer = ready
    return t, value, [m, v, k + 1]


def _updates(optimizer):
    from .optim import Muon, SGD
    active = []
    for t in optimizer.params:
        t._check_live()
        if t.grad is not None:
            t.grad._check_live()
            active.append(t)
    updates = []
    with no_grad(), _mixed.set(False):
        for t in active:
            if isinstance(optimizer, Muon):
                value, state = _muon(t, optimizer)
                updates.append((t, value, state))
                continue
            if isinstance(optimizer, SGD):
                velocity = t.grad
                if optimizer.momentum:
                    old = optimizer.velocity.get(t)
                    velocity = (scale(t.grad, 1.) if old is None else
                                linear(old, t.grad, optimizer.momentum, 1.))
                updates.append((t, linear(t, velocity, 1., -optimizer.lr), velocity))
                continue
            if t.device == CPU:
                updates.append(_cpu_adam(t, optimizer))
                continue
            b1, b2 = (c_float(b).value for b in optimizer.betas)
            old = optimizer.moments.get(t)
            if old is None:
                m, v, k = scale(t.grad, 1-b1), scale(t.grad.square(), 1-b2), 1
            else:
                m = linear(old[0], t.grad, b1, 1-b1)
                v = linear(old[1], t.grad.square(), b2, 1-b2)
                k = old[2] + 1
            decay = getattr(optimizer, 'weight_decay', 0.)
            coeffs = (1 - optimizer.lr * decay, optimizer.lr / (1-b1**k), 1 / (1-b2**k), optimizer.eps)
            value = apply(t._stream, Op.ADAM, t.shape, (t, m, v), coeffs)
            updates.append((t, value, [m, v, k]))
    return updates


def step(*optimizers):
    """Build all groups' replacements before publishing any new parameter version."""
    from .optim import SGD, Muon
    groups = [(opt, _updates(opt)) for opt in optimizers]
    if any(opt.params[0]._shard_group is not None for opt in optimizers):
        # A failure on a later rank must not publish an earlier rank's slots.
        for stream in {p._stream for opt in optimizers for p in opt.params}:
            stream.synchronize()
    for optimizer, updates in groups:
        for t, value, state in updates:
            t._adopt(value)
            if isinstance(optimizer, Muon) or (isinstance(optimizer, SGD) and optimizer.momentum):
                optimizer.velocity[t] = state
            elif not isinstance(optimizer, SGD):
                optimizer.moments[t] = state
