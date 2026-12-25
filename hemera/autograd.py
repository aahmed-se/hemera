"""First-order reverse differentiation and numerical checks for small functions."""
import math

from . import _native
from .tensor import Tensor, _leaf, _record, _run, no_grad

__all__ = ["backward", "gradcheck", "no_grad"]


def backward(output, gradient=None):
    """Accumulate gradients of a single output, optionally weighted by a seed."""
    output.backward(gradient)


def gradcheck(func, inputs, *, eps=0.002, atol=0.002, rtol=0.01, raise_exception=True):
    """Check the full Jacobian of a deterministic, single-Tensor function.

    Each tracked argument is treated independently. Pass constants as untracked
    tensors. Use small inputs away from discontinuities and ReLU's kink.
    The defaults allow for float32 roundoff. Existing gradients are untouched.
    """
    if not all(math.isfinite(v) and v >= 0 for v in (eps, atol, rtol)) or eps == 0:
        raise ValueError("Expected finite eps > 0 and nonnegative finite tolerances")
    args = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    if not all(isinstance(x, Tensor) for x in args) or not any(x.requires_grad for x in args):
        raise ValueError("Provide Tensor inputs with at least one requiring gradients")
    if not _record.get():
        raise RuntimeError("gradcheck requires gradient tracking")
    args = tuple(Tensor(x, requires_grad=x.requires_grad) for x in args)
    tracked = {x._node for x in args if x.requires_grad}
    out = func(*args)
    if not isinstance(out, Tensor):
        raise TypeError("gradcheck expects one Tensor output")

    # Compare a column at a time, retaining only the reverse-mode Jacobian.
    jac = []
    for row in range(out.numel()):
        seed = _native.zeros(out.numel())
        seed[row] = 1
        for node in tracked:
            node.grad = None
        _run(out._node, True, seed, only=tracked)
        jac.append({node: node.grad for node in tracked})

    def evaluate(index, data):
        new = _leaf(args[index].shape, data, True)
        value = func(*args[:index], new, *args[index + 1:])
        if not isinstance(value, Tensor) or value.shape != out.shape:
            raise ValueError("Output shape changed during gradcheck")
        return value._read()

    for i, x in enumerate(args):
        if not x.requires_grad:
            continue
        values = x._read()
        for j, value in enumerate(values):
            hi, lo = values[:], values[:]
            hi[j], lo[j] = value + eps, value - eps
            width = hi[j] - lo[j]
            if not math.isfinite(width) or width <= 0:
                raise ValueError(f"Invalid float32 perturbation at input {i}, element {j}")
            pos, neg = evaluate(i, hi), evaluate(i, lo)
            for row, (p, n) in enumerate(zip(pos, neg)):
                estimate = (p - n) / width
                grad = jac[row][x._node]
                actual = 0.0 if grad is None else grad[j]
                if (not math.isfinite(estimate) or not math.isfinite(actual)
                        or abs(estimate - actual) > atol + rtol * abs(estimate)):
                    if not raise_exception:
                        return False
                    raise RuntimeError(f"Jacobian mismatch at output {row}, input {i}, element {j}. "
                                       f"Analytical {actual:.7g}, numerical {estimate:.7g}")
    return True
