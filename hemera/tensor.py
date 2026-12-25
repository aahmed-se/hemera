"""A small lazy tensor API. Blood evaluates the graph and differentiates it."""
from array import array
from contextlib import contextmanager
from contextvars import ContextVar
import math
import numbers
import operator
import random
from . import _native as native

_backend = ContextVar("hemera_backend", default="reference")
_mixed = ContextVar("hemera_mixed", default=False)
_record = ContextVar("hemera_grad", default=True)
_rng = random.Random()
_LIMIT = 16_777_216

# Wire opcodes match abi.blood.
_ADD, _SUB, _MUL, _DIV, _MM, _T, _RELU, _TANH, _SIGMOID, _EXP, _LOG, _SUM, _MEAN, _SUM_DIM, _MEAN_DIM, _LOGSM, _CE, _RESHAPE, _BCE = range(1, 20)
_UNFOLD, _MAXPOOL, _AVGPOOL, _SWAP, _RSQRT, _CAUSAL, _GATHER = range(20, 27)
_ROPE, _MASK_KEYS, _TOKEN_LOSS, _ATTENTION, _MM16 = range(27, 32)
_DECODER, _GREEDY = 34, 35


def available_backends():
    names = ["reference"]
    if native.HAS_ACCELERATE:
        names.append("accelerate")
    if native.HAS_METAL:
        names.append("metal")
    from .webgpu import _backends
    return tuple(names) + _backends()


def get_backend():
    return _backend.get()


@contextmanager
def backend(name, *, device=0):
    """Select the matrix kernel for evaluations in this context."""
    from .webgpu import _index, _select
    if name in ("webgpu", "vulkan", "nvidia"):
        _select(name, device)
    elif name not in available_backends():
        raise ValueError(f"Backend {name!r} unavailable. Choose from {available_backends()}")
    elif device != 0:
        raise ValueError("Only WebGPU adapters have selectable device indices")
    selection = _index.set(device)
    token = _backend.set(name)
    try:
        yield
    finally:
        _backend.reset(token)
        _index.reset(selection)


@contextmanager
def autocast(dtype="float16", *, enabled=True):
    """Capture a matmul precision policy when constructing the graph."""
    if dtype != "float16" or type(enabled) is not bool:
        raise ValueError("Expected dtype='float16' and a boolean enabled flag")
    token = _mixed.set(enabled)
    try:
        yield
    finally:
        _mixed.reset(token)


@contextmanager
def no_grad():
    token = _record.set(False)
    try:
        yield
    finally:
        _record.reset(token)


def manual_seed(seed):
    _rng.seed(seed)


def _shape(shape):
    if isinstance(shape, numbers.Integral):
        shape = (shape,)
    dims = tuple(operator.index(n) for n in shape)
    if len(dims) > 32 or any(n <= 0 for n in dims) or math.prod(dims) > _LIMIT:
        raise ValueError(f"Expected a dense tensor of rank <= 32 and of at most {_LIMIT} values, got {dims}")
    return dims


def _broadcast(x, y):
    n = max(len(x), len(y))
    dims = []
    for a, b in zip((1,) * (n - len(x)) + x, (1,) * (n - len(y)) + y):
        if a != b and 1 not in (a, b):
            raise ValueError(f"Cannot broadcast {x} with {y}")
        dims.append(max(a, b))
    return _shape(dims)


def _parse(data):
    if isinstance(data, Tensor):
        return data.shape, data._read()[:]
    if hasattr(data, "tolist"):
        data = data.tolist()
    values = array("f")

    def visit(value, depth):
        if isinstance(value, numbers.Real):
            values.append(float(value))
            return ()
        if depth >= 32 or not isinstance(value, (list, tuple, array)) or not value:
            raise ValueError("Expected a number or nonempty rectangular sequence of rank <= 32")
        child = visit(value[0], depth + 1)
        for i in range(1, len(value)):
            if visit(value[i], depth + 1) != child:
                raise ValueError("Ragged tensor")
        return _shape((len(value), *child))

    return visit(data, 0), values


class _Node:
    __slots__ = ("shape", "values", "op", "parents", "track", "grad", "retired", "axis", "resident")

    def __init__(self, shape, values, track, op=0, parents=(), axis=None):
        self.resident = None
        self.axis = axis
        self.shape, self.values, self.track = shape, values, track
        self.op, self.parents = op, parents
        self.grad, self.retired = None, False


def _run(root, backward=False, seed=None, only=None):
    # Iterative postorder keeps shared nodes unique, even for x * x.
    plan, inputs, indices, leaves = array("Q"), array("f"), {}, []
    residents = []
    gpu = get_backend() in ("metal", "webgpu", "vulkan", "nvidia")
    stack = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node in indices:
            continue
        # Linear and the tied vocabulary head use x @ weight.T. Keep each
        # immutable weight version in its original orientation across microbatches.
        parents = node.parents
        projected = (gpu and node.op in (_MM, _MM16) and len(parents[0].shape) >= 2 and
                     parents[1].op == _T and len(parents[1].shape) == 2 and
                     not parents[1].parents[0].op and parents[1].parents[0].track)
        if projected:
            parents = parents[0], parents[1].parents[0]
        if not ready and parents:
            stack.append((node, True))
            stack.extend((p, False) for p in reversed(parents))
            continue
        indices[node] = len(indices)
        if node.op:
            src = indices[node.parents[0]]
            if projected:
                if get_backend() == "metal":
                    from .metal import _weight_buffer
                else:
                    from .webgpu import _weight_buffer
                residents.append(_weight_buffer(parents[1], node.op == _MM16))
                plan.extend((33 if node.op == _MM16 else 32, src, indices[parents[1]]))
            elif node.op in (_DECODER, _GREEDY):
                plan.extend((node.op, src, len(parents) - 1, *node.axis[:4]))
                plan.extend(indices[p] for p in parents[1:])
                plan.extend(node.axis[4:])
            elif node.op == _ATTENTION:
                refs = [indices[p] for p in node.parents]
                plan.extend((_ATTENTION, *refs[:3], refs[3] + 1 if len(refs) == 4 else 0, node.axis))
            elif node.op == _RESHAPE:
                plan.extend((_RESHAPE, src, len(node.shape), *node.shape))
            elif node.op in (_UNFOLD, _MAXPOOL, _AVGPOOL, _SWAP):
                plan.extend((node.op, src, *node.axis))
            else:
                arg = node.axis if node.axis is not None else indices[node.parents[-1]]
                plan.extend((node.op, src, arg))
        else:
            if backward and node.retired:
                raise RuntimeError("A parameter changed after the forward pass. Rebuild the loss.")
            plan.extend((0, len(node.shape), *node.shape))
            if node.track and (only is None or node in only):
                leaves.append((node, len(inputs)))
            inputs.extend(node.values)

    out, grads = native.evaluate(plan, inputs, math.prod(root.shape), backward, get_backend(), seed, residents)
    if not backward:
        return out
    for leaf, start in leaves:
        delta = grads[start:start + len(leaf.values)]
        if leaf.grad is None:
            leaf.grad = delta
        else:
            native.accumulate(leaf.grad, delta)
    return out


def _wrap(node):
    result = object.__new__(Tensor)
    result._node = node
    return result


def _leaf(shape, data, track=False):
    return _wrap(_Node(shape, data, track))


def _op(code, shape, *operands, axis=None):
    parents = tuple(x._node for x in operands)
    expr = _Node(shape, None, any(p.track for p in parents), code, parents, axis)
    if not _record.get():
        return _leaf(shape, _run(expr))
    return _wrap(expr)


def _as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


class Tensor[*Dims]:
    """Contiguous float32 tensor. Operations record a graph until a value is read."""
    __slots__ = ("_node",)
    dtype = "float32"

    def __init__(self, data, *, requires_grad=False):
        shape, values = _parse(data)
        self._node = _Node(shape, values, bool(requires_grad))

    @property
    def shape(self) -> tuple[int, ...]:
        return self._node.shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def requires_grad(self):
        return self._node.track

    @property
    def is_leaf(self):
        return self._node.op == 0

    @property
    def grad(self) -> Tensor[*Dims] | None:
        g = self._node.grad
        return None if g is None else _leaf(self.shape, g[:])

    def numel(self):
        return math.prod(self.shape)

    def _read(self):
        return self._node.values if self.is_leaf else _run(self._node)

    def item(self):
        if self.numel() != 1:
            raise ValueError("item() expects one element")
        return self._read()[0]

    def tolist(self):
        values = iter(self._read())

        def unpack(depth):
            if depth == self.ndim:
                return next(values)
            return [unpack(depth + 1) for _ in range(self.shape[depth])]

        return unpack(0)

    def numpy(self):
        from importlib import import_module
        np = import_module("numpy")
        return np.array(self._read(), dtype=np.float32, copy=True).reshape(self.shape)

    def __repr__(self):
        if self.numel() > 32:
            return f"Tensor(shape={self.shape}, dtype=float32, requires_grad={self.requires_grad})"
        return f"Tensor({self.tolist()!r}, requires_grad={self.requires_grad})"

    def detach(self) -> Tensor[*Dims]:
        return _leaf(self.shape, self._read()[:])

    def zero_grad(self):
        self._node.grad = None

    def backward_and_item(self) -> float:
        """Accumulate gradients and return the scalar value from the same forward pass."""
        if self.numel() != 1:
            raise ValueError("backward_and_item() needs a scalar loss")
        if not self.requires_grad:
            raise RuntimeError("No gradient-tracked input in this expression")
        return _run(self._node, True)[0]

    def backward(self, gradient=None):
        if not self.requires_grad:
            raise RuntimeError("No gradient-tracked input in this expression")
        if gradient is None:
            if self.numel() != 1:
                raise ValueError("A non-scalar output needs a matching gradient")
            seed = None
        else:
            gradient = _as_tensor(gradient)
            if gradient.shape != self.shape:
                raise ValueError(f"Expected gradient of shape {self.shape}, got {gradient.shape}")
            seed = gradient._read()
        _run(self._node, True, seed)

    def _binary(self, op, other):
        other = _as_tensor(other)
        return _op(op, _broadcast(self.shape, other.shape), self, other)

    def __add__(self, other):
        return self._binary(_ADD, other)

    __radd__ = __add__

    def __mul__(self, other):
        return self._binary(_MUL, other)

    __rmul__ = __mul__

    def __sub__(self, other):
        return self._binary(_SUB, other)

    def __rsub__(self, other):
        return _as_tensor(other) - self

    def __truediv__(self, other):
        return self._binary(_DIV, other)

    def __rtruediv__(self, other):
        return _as_tensor(other) / self

    def __neg__(self):
        return self * -1

    def __pow__(self, exponent):
        if exponent != 2:
            raise NotImplementedError("Only the square exponent is supported")
        return self.square()

    def square(self) -> Tensor[*Dims]:
        return self * self

    def matmul(self, other):
        other = _as_tensor(other)
        a, b = self._node, other._node
        left, right = a.shape, b.shape
        if not left or not right or left[-1] != right[-2 if len(right) >= 2 else -1]:
            raise ValueError(f"Cannot multiply {left} @ {right}")
        if len(right) == 2:
            # A shared right matrix preserves every leading dimension.
            # Only the number of output elements needs rechecking.
            k, n = right
            shape = left[:-1] + (n,)
            if math.prod(shape) > _LIMIT:
                raise ValueError(f"Matrix product exceeds {_LIMIT} elements")
            if (not _record.get() and not _mixed.get() and get_backend() == "accelerate"
                    and not a.op and not b.op and len(left) >= 2):
                return _leaf(shape, native.mm_accelerate(a.values, b.values, len(a.values) // k, k, n))
        else:
            batch = _broadcast(left[:-2], right[:-2])
            shape = _shape(batch + left[-2:-1] + (right[-1:] if len(right) > 1 else ()))
        return _op(_MM16 if _mixed.get() else _MM, shape, self, other)

    __matmul__ = matmul

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        dims = [operator.index(d) for d in shape]
        if dims.count(-1) == 1 and 0 not in dims:
            dims[dims.index(-1)] = self.numel() // -math.prod(dims)
        dims = _shape(dims)
        if math.prod(dims) != self.numel():
            raise ValueError(f"Cannot reshape {self.shape} to {dims}")
        return _op(_RESHAPE, dims, self)

    @property
    def mT(self):
        if self.ndim < 2:
            raise ValueError("mT expects at least two dimensions")
        return _op(_T, self.shape[:-2] + self.shape[-2:][::-1], self)

    @property
    def T(self):
        if self.ndim > 2:
            raise ValueError("Use mT to transpose the last two axes of a batch")
        return self.mT if self.ndim == 2 else self

    def transpose(self, dim0, dim1):
        a, b = operator.index(dim0), operator.index(dim1)
        if not (-self.ndim <= a < self.ndim and -self.ndim <= b < self.ndim):
            raise IndexError("Transpose dimension out of range")
        a, b = a % self.ndim, b % self.ndim
        dims = list(self.shape)
        dims[a], dims[b] = dims[b], dims[a]
        return _op(_SWAP, tuple(dims), self, axis=(a, b))

    def gather_rows(self, indices):
        """Index the leading dimension with an arbitrary shape of discrete IDs."""
        ids = _as_tensor(indices)
        if self.ndim == 0 or ids.requires_grad:
            raise ValueError("Expected a row table and untracked indices")
        return _op(_GATHER, _shape(ids.shape + self.shape[1:]), self, ids)

    def silu(self) -> Tensor[*Dims]:
        return self * self.sigmoid()

    def rsqrt(self) -> Tensor[*Dims]:
        return _op(_RSQRT, self.shape, self)

    def relu(self) -> Tensor[*Dims]:
        return _op(_RELU, self.shape, self)

    def sigmoid(self) -> Tensor[*Dims]:
        return _op(_SIGMOID, self.shape, self)

    def tanh(self) -> Tensor[*Dims]:
        return _op(_TANH, self.shape, self)

    def exp(self) -> Tensor[*Dims]:
        return _op(_EXP, self.shape, self)

    def log(self) -> Tensor[*Dims]:
        return _op(_LOG, self.shape, self)

    def log_softmax(self, dim=-1):
        if not self.ndim or dim not in (-1, self.ndim - 1):
            raise ValueError("log_softmax supports only the last dimension")
        return _op(_LOGSM, self.shape, self)

    def softmax(self, dim=-1):
        return self.log_softmax(dim).exp()

    def _reduce(self, dim, keepdim, mean):
        if dim is None:
            out = _op(_MEAN if mean else _SUM, (), self)
            return out.reshape((1,) * self.ndim) if keepdim else out
        dims = dim if isinstance(dim, (tuple, list)) else (dim,)
        if not dims:
            return self._reduce(None, keepdim, mean)
        axes = set()
        for d in dims:
            d = operator.index(d)
            if not -self.ndim <= d < self.ndim:
                raise IndexError("Reduction dimension out of range")
            d %= self.ndim
            if d in axes:
                raise ValueError("Duplicate reduction dimension")
            axes.add(d)
        out = self
        for axis in sorted(axes):
            shape = out.shape[:axis] + (1,) + out.shape[axis + 1:]
            out = _op(_MEAN_DIM if mean else _SUM_DIM, shape, out, axis=axis)
        if keepdim:
            return out
        return out.reshape(tuple(n for i, n in enumerate(self.shape) if i not in axes))

    def sum(self, dim=None, keepdim=False):
        return self._reduce(dim, keepdim, False)

    def mean(self, dim=None, keepdim=False):
        return self._reduce(dim, keepdim, True)


def tensor(data, *, requires_grad=False):
    return Tensor(data, requires_grad=requires_grad)


def _factory_shape(shape):
    return _shape(shape[0] if len(shape) == 1 else shape)


def zeros(shape, *more, requires_grad=False):
    shape = _factory_shape((shape, *more))
    return _leaf(shape, native.zeros(math.prod(shape)), requires_grad)


def ones(shape, *more, requires_grad=False):
    shape = _factory_shape((shape, *more))
    return _leaf(shape, array("f", [1]) * math.prod(shape), requires_grad)


def randn(*shape, requires_grad=False):
    shape = _factory_shape(shape)
    values = array("f", (_rng.gauss(0.0, 1.0) for _ in range(math.prod(shape))))
    return _leaf(shape, values, requires_grad)
