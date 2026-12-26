"""Modules, parameter discovery, dense layers and simple activations."""
import math
import operator

from ..shapes import ShapeError
from .. import _native
from ..tensor import Tensor, _rng, _shape, _leaf, zeros


class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    training = True

    def modules(self):
        seen = set()

        def visit(value):
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, Module):
                yield value
                for child in vars(value).values():
                    yield from visit(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    yield from visit(child)

        return visit(self)

    def train(self, mode: bool = True):
        if not isinstance(mode, bool):
            raise TypeError("Training mode must be a boolean")
        for module in self.modules():
            module.training = mode
        return self

    def eval(self):
        return self.train(False)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def named_parameters(self):
        seen = set()

        def visit(prefix, value):
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, Parameter):
                yield prefix, value
            elif isinstance(value, Module):
                for name, child in vars(value).items():
                    yield from visit(f"{prefix}.{name}" if prefix else name, child)
            elif isinstance(value, (tuple, list)):
                for i, child in enumerate(value):
                    yield from visit(f"{prefix}.{i}", child)
        return visit("", self)

    def parameters(self):
        return (value for _, value in self.named_parameters())

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def state_dict(self):
        return {name: p.detach() for name, p in self.named_parameters()}

    def load_state_dict(self, state):
        current = dict(self.named_parameters())
        if set(state) != set(current):
            raise ValueError("State keys must match the model's named parameters")
        updates = []
        for key, p in current.items():
            fresh = Parameter(state[key])
            if fresh.dtype != p.dtype:
                raise TypeError(f"Incorrect dtype for {key}: expected {p.dtype}, got {fresh.dtype}")
            if fresh.shape != p.shape:
                raise ValueError(f"Incorrect shape for {key}")
            updates.append((p, fresh._node))
        for p, node in updates:
            p._node.retired = True
            p._node = node


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        n, m = _shape((operator.index(in_features), operator.index(out_features)))
        bound = math.sqrt(6 / (n + m))
        self.weight = Parameter([[_rng.uniform(-bound, bound) for _ in range(n)] for _ in range(m)])
        self.bias = Parameter(zeros(m)) if bias else None

    def forward(self, x):
        if not x.ndim or x.shape[-1] != self.weight.shape[1]:
            raise ShapeError(f"Linear expected last axis {self.weight.shape[1]}, got shape {x.shape}")
        y = x @ self.weight.T
        return y + self.bias if self.bias is not None else y


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class Softmax(Module):
    def __init__(self, dim=-1):
        self.dim = dim

    def forward(self, x):
        return x.softmax(self.dim)


class LogSoftmax(Softmax):
    def forward(self, x):
        return x.log_softmax(self.dim)


class Flatten(Module):
    def __init__(self, start_dim=1):
        self.start_dim = operator.index(start_dim)

    def forward(self, x):
        if not -x.ndim <= self.start_dim < x.ndim:
            raise IndexError("Flatten start dimension out of range")
        return x.reshape(*x.shape[:self.start_dim % x.ndim], -1)


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __getitem__(self, index):
        return self.layers[index]


class Dropout(Module):
    """Inverted dropout. The graph retains its mask across repeated evaluations."""
    def __init__(self, p=0.5):
        if not 0 <= p <= 1:
            raise ValueError("Dropout p must be in [0, 1]")
        self.p = float(p)

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        mask = _native.dropout_mask(x.numel(), self.p, _rng.getrandbits(64))
        return x * _leaf(x.shape, mask)


class SiLU(Module):
    def forward(self, x):
        return x.silu()
