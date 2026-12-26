"""Diagonal selective recurrence and a causal, gated state-space mixer."""
from dataclasses import dataclass
import math
from typing import cast

from ..shapes import ShapeError, check_shapes
from ..tensor import (Tensor, _JOIN_TIME, _SELECTIVE_SCAN, _SOFTPLUS, _op, _record,
                      _rng, _shape, ones, zeros)
from .modules import Linear, Module, Parameter


def _join_time(left: Tensor, right: Tensor) -> Tensor:
    if (left.ndim < 2 or left.shape[:-2] != right.shape[:-2]
            or left.shape[-1:] != right.shape[-1:] or left.ndim != right.ndim):
        raise ShapeError("Expected matching [..., time, features] tensors")
    shape = (*left.shape[:-2], left.shape[-2] + right.shape[-2], left.shape[-1])
    return _op(_JOIN_TIME, _shape(shape), left, right)


@check_shapes
def selective_scan[B, T, D, N](x: Tensor[B, T, D], delta: Tensor[B, T, D],
                                a: Tensor[D, N], b: Tensor[B, T, N], c: Tensor[B, T, N],
                                d: Tensor[D], initial: Tensor[B, D, N] | None = None
                                ) -> tuple[Tensor[B, T, D], Tensor[B, D, N]]:
    """Return all outputs and the final state of a diagonal selective scan.

    Supply discretization steps delta directly, and signed continuous rates a.
    h = exp(delta * a) * h + delta * x * b, y = sum(c * h) + d * x.
    B and C coefficients vary by token and are shared across channels.
    Both results participate in autograd, including across chunk boundaries.
    """
    batch, time, width = x.shape
    size = a.shape[1]
    if initial is None:
        initial = zeros(batch, width, size)
    packed = _op(_SELECTIVE_SCAN, _shape((batch, time + size, width)), x, delta, a, b, c, d, initial)
    state = packed[:, time:].transpose(1, 2)
    # An inference view would otherwise retain the whole sequence allocation.
    return cast(Tensor[B, T, D], packed[:, :time]), state if _record.get() else state.detach()


@dataclass(frozen=True, slots=True)
class MambaState:
    """One recurrent matrix and the last kernel_size - 1 pre-convolution inputs."""
    recurrent: Tensor
    history: Tensor | None

    def detach(self) -> MambaState:
        return MambaState(self.recurrent.detach(), None if self.history is None else self.history.detach())


def _positive(**dims: int) -> None:
    for name, n in dims.items():
        if type(n) is not int or n < 1:
            raise ValueError(f"{name} must be a positive integer")


class Mamba(Module):
    """Mamba-style sequence mixer. The caller owns state and residual connections."""

    def __init__(self, width: int, state_size: int = 16, *, expand: int = 2, kernel_size: int = 4,
                 dt_rank: int | None = None):
        _positive(width=width, state_size=state_size, expand=expand, kernel_size=kernel_size)
        rank = (width + 15) // 16 if dt_rank is None else dt_rank
        _positive(dt_rank=rank)
        self.width = width
        self.state_size = state_size
        self.kernel_size = kernel_size
        self.inner = inner = width * expand
        self.dt_rank = rank
        _shape((inner, state_size))
        _shape((kernel_size, inner))
        self.in_proj = Linear(width, 2 * inner, bias=False)
        bound = kernel_size ** -0.5
        self.conv_weight = Parameter([[_rng.uniform(-bound, bound) for _ in range(inner)]
                                      for _ in range(kernel_size)])
        self.conv_bias = Parameter(zeros(inner))
        self.x_proj = Linear(inner, rank + 2 * state_size, bias=False)
        self.dt_proj = Linear(rank, inner, bias=False)
        # Inverse softplus of log-uniform initial steps in [0.001, 0.1].
        self.dt_bias = Parameter([math.log(math.expm1(10 ** _rng.uniform(-3, -1))) for _ in range(inner)])
        self.a_log = Parameter([[math.log(j + 1) for j in range(state_size)] for _ in range(inner)])
        self.d = Parameter(ones(inner))
        self.out_proj = Linear(inner, width, bias=False)

    def _convolve(self, x: Tensor, history: Tensor | None) -> tuple[Tensor, Tensor | None]:
        batch, steps, inner = x.shape
        tail = self.kernel_size - 1
        if not tail:
            return x * self.conv_weight[0] + self.conv_bias, None
        if history is None:
            history = zeros(batch, tail, inner)
        window = _join_time(history, x)
        result = self.conv_bias
        for j in range(self.kernel_size):
            result = result + window[:, j:j + steps] * self.conv_weight[j]
        recent = window[:, -tail:]
        return result, recent if _record.get() else recent.detach()

    @check_shapes
    def forward_chunk[B, T, D](self, x: Tensor[B, T, D], state: MambaState | None = None
                                ) -> tuple[Tensor[B, T, D], MambaState]:
        """Process one or more tokens. Keep state attached for full backpropagation."""
        batch, _, width = x.shape
        if width != self.width:
            raise ShapeError(f"Mamba expected width {self.width}, got {width}")
        if state is not None:
            tail = self.kernel_size - 1
            if (not isinstance(state, MambaState) or not isinstance(state.recurrent, Tensor)
                    or state.recurrent.shape != (batch, self.inner, self.state_size)
                    or (tail == 0 and state.history is not None)
                    or (tail and (not isinstance(state.history, Tensor)
                                  or state.history.shape != (batch, tail, self.inner)))):
                raise ShapeError("Mamba state does not match batch, expansion, state size or convolution width")
        projected = self.in_proj(x)
        drive, gate = projected[..., :self.inner], projected[..., self.inner:]
        filtered, history = self._convolve(drive, None if state is None else state.history)
        u = filtered.silu()
        coeff = self.x_proj(u)
        r, n = self.dt_rank, self.state_size
        raw = self.dt_proj(coeff[..., :r]) + self.dt_bias
        delta = _op(_SOFTPLUS, raw.shape, raw)
        y, recurrent = selective_scan(u, delta, -self.a_log.exp(), coeff[..., r:r+n], coeff[..., r+n:],
                                      self.d, None if state is None else state.recurrent)
        return self.out_proj(y * gate.silu()), MambaState(recurrent, history)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_chunk(x)[0]
