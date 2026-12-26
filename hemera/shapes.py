"""Per-call shape contracts. Symbol binding inspects metadata, never tensor data."""
from annotationlib import Format
from dataclasses import dataclass
from functools import cache, wraps
import inspect
from typing import (Annotated, Any, Callable, Protocol, Literal, TypeVar, TypeVarTuple,
                    Unpack, get_args, get_origin, get_type_hints, overload)

from .dtypes import DType
from .devices import Device, DeviceError, DeviceTensor, _matches_device, require_same_device
from .tensor import Tensor


class ShapeError(ValueError):
    """A tensor violated a declared rank, size or axis equality."""


@dataclass(frozen=True, init=False)
class Shape:
    """Shape("batch 3 height width"), or Shape("*batch", "tokens", 64)."""
    axes: tuple[str | int, ...]

    dtype: DType | None
    device: str | None

    def __init__(self, *axes: str | int, dtype: DType | str | None = None, device: str | None = None):
        object.__setattr__(self, "dtype", DType(dtype) if dtype is not None else None)
        if device is not None and device != "gpu":
            if isinstance(device, str) and device.startswith("$"):
                if not device[1:].isidentifier():
                    raise ValueError(f"Invalid device binding {device!r}")
            else:
                device = Device(device)
        object.__setattr__(self, "device", device)
        if len(axes) == 1 and isinstance(axes[0], str):
            axes = tuple(axes[0].split())
        normalized = []
        variadic = False
        for axis in axes:
            if isinstance(axis, str) and axis.isdecimal():
                axis = int(axis)
            if type(axis) is int:
                if axis <= 0:
                    raise ValueError("Fixed axis sizes must be positive")
            elif isinstance(axis, str):
                if axis == "...":
                    axis = "*_"
                if axis.startswith("*"):
                    if variadic:
                        raise ValueError("Only one variable-rank group is allowed per tensor")
                    variadic = True
                if not axis.removeprefix("*").isidentifier():
                    raise ValueError(f"Invalid axis name {axis!r}")
            else:
                raise TypeError("Expected positive integers or axis names")
            normalized.append(axis)
        object.__setattr__(self, "axes", tuple(normalized))

    def _check(self, value, where, bindings):
        if not isinstance(value, (Tensor, DeviceTensor)):
            raise ShapeError(f"{where} expected a Hemera tensor, got {type(value).__name__}")
        if isinstance(value, DeviceTensor):
            value._check_live()
        if self.device is not None:
            if self.device.startswith("$"):
                first, source = bindings.setdefault(self.device, (value, where))
                try:
                    require_same_device(first, value)
                except DeviceError as exc:
                    raise ShapeError(f"{where} expected {self.device} on {first.device} from {source}, "
                                     f"got {value.device}") from exc
            elif self.device == "gpu":
                if not isinstance(value, DeviceTensor):
                    raise ShapeError(f"{where} expected a GPU tensor, got {value.device}")
            elif not _matches_device(value.device, Device(self.device)):
                raise ShapeError(f"{where} expected device {self.device}, got {value.device}")
        if self.dtype is not None and self.dtype != value.dtype:
            raise ShapeError(f"{where} expected dtype {self.dtype}, got {value.dtype}")
        dims = value.shape
        variable = any(str(axis).startswith("*") for axis in self.axes)
        minimum = len(self.axes) - int(variable)
        if len(dims) < minimum or (not variable and len(dims) != minimum):
            rank = f"at least {minimum}" if variable else str(minimum)
            raise ShapeError(f"{where} expected rank {rank} for {self.axes}, got shape {dims}")
        i = 0
        for axis in self.axes:
            position = f"{where} axis {i}"
            if isinstance(axis, str) and axis.startswith("*"):
                size = len(dims) - minimum
                actual = dims[i:i + size]
                i += size
            else:
                actual = dims[i]
                i += 1
            if axis in ("_", "*_"):
                continue
            if isinstance(axis, int):
                if actual != axis:
                    raise ShapeError(f"{position} expected {axis}, got {actual} in shape {dims}")
                continue
            name = axis.removeprefix("*")
            expected, source = bindings.setdefault(name, (actual, position))
            if actual != expected:
                raise ShapeError(f"{position} ({axis}) expected {expected} from {source}, "
                                 f"got {actual} in shape {dims}")


def _axis(arg):
    if arg is Any or arg is int:
        return "_"
    if isinstance(arg, TypeVar):
        return arg.__name__
    if get_origin(arg) is Unpack:
        group, = get_args(arg)
        if isinstance(group, TypeVarTuple):
            return "*" + group.__name__
    if get_origin(arg) is Literal:
        literals = get_args(arg)
        if len(literals) == 1 and type(literals[0]) is int:
            return literals[0]
    raise TypeError(f"Unsupported dimension {arg!r}. Use a type parameter, Literal[n], int or *Batch")


@dataclass(frozen=True)
class _TensorSpec:
    kind: type
    shape: Shape


def _typed(hint, shape):
    kind = get_origin(hint) or hint
    if isinstance(kind, type) and issubclass(kind, (Tensor, DeviceTensor)):
        return _TensorSpec(kind, shape)
    return shape


def _contract(hint):
    args = get_args(hint)
    if get_origin(hint) is Annotated:
        for meta in args[1:]:
            if isinstance(meta, Shape):
                return _typed(args[0], meta)
        return _contract(args[0])
    origin = get_origin(hint)
    if isinstance(hint, type) and issubclass(hint, (Tensor, DeviceTensor)):
        return _TensorSpec(hint, Shape("..."))
    if isinstance(origin, type) and issubclass(origin, (Tensor, DeviceTensor)):
        return _TensorSpec(origin, Shape(*(_axis(arg) for arg in args)))
    if get_origin(hint) is tuple and Ellipsis not in args:
        items = tuple(_contract(arg) for arg in args)
        return items if any(item is not None for item in items) else None
    if type(None) in args and len(args) == 2:
        item = _contract(next(arg for arg in args if arg is not type(None)))
        return _Optional(item) if item is not None else None
    return None


@dataclass(frozen=True)
class _Optional:
    item: object


def _validate(spec, value, where, bindings):
    if isinstance(spec, _Optional):
        if value is not None:
            _validate(spec.item, value, where, bindings)
    elif isinstance(spec, tuple):
        if not isinstance(value, tuple) or len(value) != len(spec):
            raise ShapeError(f"{where} expected a tuple of length {len(spec)}")
        for i, (part, element) in enumerate(zip(spec, value)):
            _validate(part, element, f"{where}[{i}]", bindings)
    elif isinstance(spec, _TensorSpec):
        if not isinstance(value, spec.kind):
            raise ShapeError(f"{where} expected {spec.kind.__name__}, got {type(value).__name__}")
        spec.shape._check(value, where, bindings)
    elif isinstance(spec, Shape):
        spec._check(value, where, bindings)


class _Decorator(Protocol):
    def __call__[**P, R](self, func: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def check_shapes[**P, R](func: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def check_shapes(**patterns: str | Shape) -> _Decorator: ...


def check_shapes(func=None, /, **patterns) -> Callable:
    """Check annotated tensors, or pass named input patterns and 'returns'."""
    def decorate(fn):
        signature = inspect.signature(fn, annotation_format=Format.STRING)
        unknown = patterns.keys() - signature.parameters.keys() - {"returns"}
        if unknown:
            raise TypeError(f"Unknown shape parameters {sorted(unknown)}")
        if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn):
            raise TypeError("Shape contracts require a synchronous function returning a value")

        @cache
        def contracts():
            hints = get_type_hints(fn, include_extras=True)
            specs = {name: _contract(hint) for name, hint in hints.items()}
            for name, spec in patterns.items():
                key = "return" if name == "returns" else name
                specs[key] = _typed(hints.get(key), spec if isinstance(spec, Shape) else Shape(spec))
            if not any(spec is not None for spec in specs.values()):
                raise TypeError(f"{fn.__qualname__} has no tensor shape contracts")
            return specs

        @wraps(fn)
        def checked(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            specs, bindings = contracts(), {}
            for name, value in bound.arguments.items():
                _validate(specs.get(name), value, f"{fn.__qualname__} argument {name!r}", bindings)
            result = fn(*args, **kwargs)
            _validate(specs.get("return"), result, f"{fn.__qualname__} return", bindings)
            return result

        return checked
    return decorate(func) if func is not None else decorate
