"""Dropless token routing and variable-size grouped FP32 projections."""
from dataclasses import dataclass
import math
from collections.abc import Sequence

from ..dtypes import float32
from ..shapes import ShapeError
from ..tensor import (Tensor, _record, _EXPERT_PARALLEL, _GROUPED, _HISTOGRAM, _ROUTED, _TOPK, _op, _shape, _mixed,
                      autocast, ones, tensor)
from .modules import Linear, Module


@dataclass(frozen=True, slots=True)
class MoEConfig:
    experts: int = 4
    top_k: int = 2
    shared_experts: int = 0
    balance_loss: float = 0.01
    router_z_loss: float = 0.001

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.experts, self.top_k, self.shared_experts))
                or not 1 <= self.top_k <= self.experts or self.shared_experts < 0):
            raise ValueError("Require 1 <= top_k <= experts and nonnegative shared_experts")
        if any(type(v) not in (float, int) or not 0 <= v <= 3.40282346e38
               for v in (self.balance_loss, self.router_z_loss)):
            raise ValueError("Router loss coefficients must be nonnegative finite FP32 values")


@dataclass(frozen=True, slots=True)
class Routing:
    """Per-forward tensors. Integer-valued IDs and counts are discrete."""
    indices: Tensor
    weights: Tensor
    counts: Tensor
    balance: Tensor
    z_loss: Tensor
    auxiliary_loss: Tensor

    def utilization(self) -> tuple[float, ...]:
        counts = self.counts._read()
        total = sum(counts)
        return tuple(n / total if total else 0. for n in counts)


def _precision():
    return {False: 0, "float16": 1, "bfloat16": 2}[_mixed.get()]


def grouped_matmul(x: Tensor, weights: Sequence[Tensor], counts: Sequence[int], *,
                   transpose_right: bool = False) -> Tensor:
    """Multiply successive row groups of x by their own matrices. Counts may include zeros."""
    weights, counts = tuple(weights), tuple(counts)
    if not isinstance(x, Tensor) or x.ndim != 2 or type(transpose_right) is not bool:
        raise ShapeError("Expected a matrix and a boolean transpose_right")
    if (not weights or len(weights) != len(counts) or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) != x.shape[0]):
        raise ShapeError("Provide one nonnegative row count per matrix covering every input row")
    if any(not isinstance(w, Tensor) or w.ndim != 2 or w.shape != weights[0].shape for w in weights):
        raise ShapeError("Grouped weights must be identically shaped matrices")
    if x.dtype != float32 or any(w.dtype != float32 for w in weights):
        raise TypeError("Grouped matrix products require FP32")
    inner, out = weights[0].shape[::-1] if transpose_right else weights[0].shape
    if inner != x.shape[1]:
        raise ShapeError("Grouped projection input width mismatch")
    right = weights if transpose_right else tuple(w.T for w in weights)
    return _op(_GROUPED, _shape((x.shape[0], out)), x, *right, axis=(_precision(), *counts))


class MoE(Module):
    """SwiGLU experts with a learned FP32 router, for [..., width] tensors."""
    def __init__(self, width: int, hidden: int, config: MoEConfig):
        from .decoder import SwiGLU
        if not isinstance(config, MoEConfig):
            raise TypeError("Expected MoEConfig")
        _shape((config.experts, width))
        _shape((width, hidden))
        self.config = config
        self.width = width
        self.hidden = hidden
        self.router = Linear(width, config.experts, bias=False)
        self.experts = [SwiGLU(width, hidden) for _ in range(config.experts)]
        self.shared = [SwiGLU(width, hidden) for _ in range(config.shared_experts)]

    def forward_with_routing[*Batch, D](self, x: Tensor[*Batch, D], *,
                                        valid: Tensor[*Batch] | None = None
                                        ) -> tuple[Tensor[*Batch, D], Routing]:
        if not isinstance(x, Tensor) or x.ndim < 2 or x.shape[-1] != self.width:
            raise ShapeError(f"Expected [..., {self.width}] token features")
        if x.dtype != float32:
            raise TypeError("MoE expects FP32 token features")
        cfg = self.config
        k, n = cfg.top_k, cfg.experts
        rows = math.prod(x.shape[:-1])
        _shape((rows, k, max(self.width, self.hidden)))
        _shape((rows, n))
        if valid is None:
            active = ones(rows, 1)
            total = rows
        else:
            if valid.shape != x.shape[:-1] or valid.requires_grad:
                raise ShapeError("Expected an untracked validity mask matching the token axes")
            flags = valid._read()
            if any(v not in (0, 1) for v in flags):
                raise ValueError("Validity mask must be binary")
            active = tensor(list(flags)).reshape(rows, 1)
            total = max(1, int(sum(flags)))
        flat = x.reshape(rows, self.width)
        with autocast(enabled=False):
            logits = self.router(flat)
            ids = _op(_TOPK, (rows, k), logits, axis=k)
            counts = _op(_HISTOGRAM, (n,), ids, active, axis=n)
            offsets = tensor(list(range(0, rows * n, n))).reshape(rows, 1)
            selected = ids + offsets

            def pick(values):
                return values.reshape(rows * n).gather_rows(selected)

            log_probs = logits.log_softmax()
            # Top-1 needs the full softmax probability for a task gradient.
            scores = pick(logits)
            selected_logs = pick(log_probs)
            gates = selected_logs.exp() if k == 1 else scores.softmax()
            balance = ((log_probs.exp() * active).sum(0) * counts).sum() * (n / (total * total * k))
            # logsumexp(z) = z_max - log_softmax(z)_max, without exponentiating large logits.
            log_z = scores[:, :1] - selected_logs[:, :1]
            z = (log_z.square() * active).sum() / total
            aux = balance * cfg.balance_loss + z * cfg.router_z_loss
        params = [p.weight for e in self.experts for p in (e.gate, e.up, e.down)]
        binding = getattr(self, "_expert_parallel", None)
        if binding is None:
            routed = _op(_ROUTED, (rows, k, self.width), flat, ids, *params, axis=_precision())
        else:
            routed = _op(_EXPERT_PARALLEL, (rows, k, self.width), flat, ids, *params,
                         axis=(binding, _precision()))
        output = (routed * gates.reshape(rows, k, 1)).sum(1)
        for shared in self.shared:
            output = output + shared(flat)
        return output.reshape(x.shape), Routing(ids, gates, counts, balance, z, aux)

    def forward[*Batch, D](self, x: Tensor[*Batch, D]) -> Tensor[*Batch, D]:
        if not _record.get():
            # The lazy output omits statistics that the caller did not request.
            with _record.set(True):
                output, _ = self.forward_with_routing(x)
            return output.detach()
        return self.forward_with_routing(x)[0]
