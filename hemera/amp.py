"""Dynamic loss scaling for host-tape training with FP32 master parameters."""
import math
from . import _native
from .tensor import Tensor


class GradScaler:
    """Scale loss seeds, check an entire accumulated step and unscale before clipping."""
    def __init__(self, init_scale: float = 65536., *, growth_interval: int = 2000):
        if (type(init_scale) not in (float, int) or not 1 <= init_scale <= 2.**24
                or type(growth_interval) is not int or growth_interval < 1):
            raise ValueError("Expected a loss scale in [1, 2**24] and a positive growth interval")
        self._scale = float(init_scale)
        self.growth_interval = growth_interval
        self.successes = self.overflows = 0

    @property
    def scale(self) -> float:
        return self._scale

    def backward(self, loss: Tensor, *, weight: float = 1.0) -> float:
        """Accumulate a scaled gradient and return the original scalar loss."""
        if not isinstance(loss, Tensor) or not math.isfinite(weight) or weight < 0:
            raise ValueError("Expected a host loss and a nonnegative finite microbatch weight")
        return loss.backward_and_item(scale=self._scale * weight)

    def _overflow(self, optimizer):
        optimizer.zero_grad()
        self._scale = max(1., self._scale / 2)
        self.successes = 0
        self.overflows += 1
        return False

    def step(self, optimizer, *, max_grad_norm: float | None = None) -> bool:
        """Apply a finite step. On overflow, clear gradients and return False for retry."""
        if max_grad_norm is not None and not 0 <= max_grad_norm <= 3.40282346e38:
            raise ValueError("Invalid gradient clip limit")
        params = tuple(dict.fromkeys(optimizer.params))
        if any(not isinstance(p, Tensor) or not p.is_leaf or p.dtype != "float32" for p in params):
            raise ValueError("Scaling requires FP32 master parameters on the host tape")
        grads = [p._node.grad for p in params if p._node.grad is not None]
        if not grads:
            raise ValueError("No gradients to unscale")
        try:
            # Blood checks every element before any optimizer or gradient mutation.
            norm = math.sqrt(math.fsum(_native.norm2(g) for g in grads)) / self._scale
        except ValueError:
            return self._overflow(optimizer)
        factor = 1. / self._scale
        if max_grad_norm is not None:
            factor *= min(1., max_grad_norm / (norm + 1e-6))
        if factor != 1.:
            for g in grads:
                _native.scale_grad(g, factor)
        optimizer.step()
        self.successes += 1
        if self.successes == self.growth_interval:
            self._scale = min(2.**24, 2 * self._scale)
            self.successes = 0
        return True

    def state_dict(self):
        return dict(scale=self._scale, growth_interval=self.growth_interval,
                    successes=self.successes, overflows=self.overflows)

    @classmethod
    def from_state_dict(cls, state):
        if not isinstance(state, dict) or state.keys() != {"scale", "growth_interval", "successes", "overflows"}:
            raise ValueError("Invalid loss scaler snapshot")
        result = cls(state["scale"], growth_interval=state["growth_interval"])
        successes, overflows = state["successes"], state["overflows"]
        if (type(successes) is not int or not 0 <= successes < result.growth_interval
                or type(overflows) is not int or overflows < 0):
            raise ValueError("Invalid loss scaler counters")
        result.successes, result.overflows = successes, overflows
        return result

    def load_state_dict(self, state):
        self.__dict__.update(vars(self.from_state_dict(state)))
