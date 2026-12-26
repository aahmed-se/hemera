"""Storage placement and buffer ownership."""
from abc import ABC, abstractmethod
import math
from typing import Literal, Self, TYPE_CHECKING, cast, overload

from .dtypes import DType, float16, float32

if TYPE_CHECKING:
    from .tensor import Tensor

_WEBGPU = ("webgpu", "vulkan", "nvidia")


class DeviceError(ValueError):
    """A buffer cannot be used on the requested device."""


class Device(str):
    """CPU, native Metal, or a backend-filtered WebGPU adapter selector."""
    __slots__ = ()

    def __new__(cls, name: str, index: int | None = None):
        if not isinstance(name, str):
            raise TypeError("Expected a device name")
        backend, sep, suffix = name.partition(":")
        if sep:
            if index is not None or not suffix.isascii() or not suffix.isdecimal():
                raise DeviceError(f"Invalid device selector {name!r}")
            index = int(suffix)
        if index is not None and (type(index) is not int or index < 0):
            raise DeviceError("Expected a nonnegative adapter index")
        if backend in _WEBGPU:
            return super().__new__(cls, f"{backend}:{index or 0}")
        if backend not in ("cpu", "metal") or index is not None:
            raise DeviceError(f"Invalid device {name!r}. Use cpu, metal, webgpu, vulkan or nvidia")
        return super().__new__(cls, backend)

    @property
    def backend(self) -> str:
        return self.partition(":")[0]

    @property
    def adapter_index(self) -> int:
        return int(self.partition(":")[2] or 0)

    def resolve(self) -> Device:
        """Map filtered indices to the process-wide WebGPU adapter list."""
        if self.backend not in _WEBGPU:
            return self
        from .webgpu import _placement, _select
        return _placement(_select(self.backend, self.adapter_index))


CPU = Device("cpu")
METAL = Device("metal")


def _matches_device(actual: Device, expected: Device):
    if actual == expected:
        return True
    if actual.backend != "webgpu" or expected.backend not in ("vulkan", "nvidia"):
        return False
    try:
        return actual == expected.resolve()
    except ValueError:
        return False


def require_same_device(first, *others) -> Device:
    """Require live tensors on the same allocation device, without reading data."""
    from .tensor import Tensor

    def owner(x):
        if isinstance(x, _BufferTensor):
            x._check_live()
            return x._owner
        if isinstance(x, Tensor):
            return CPU
        raise TypeError(f"Expected a Hemera tensor, got {type(x).__name__}")

    expected = owner(first)
    for i, x in enumerate(others, 2):
        if owner(x) is not expected:
            if x.device == first.device:
                raise DeviceError(f"Tensor {i} has a different buffer owner on {x.device}. "
                                  "Use a single stream or transfer through .cpu()")
            raise DeviceError(f"Tensor {i} is on {x.device}, expected the same device as tensor 1 "
                              f"({first.device}). Transfer explicitly with .cpu() or .to(device=...)")
    return first.device


class _BufferTensor[*Dims](ABC):
    """A process-local allocation. Reading a value requires an explicit cpu() call."""
    __slots__ = ()
    _shape: tuple[int, ...]
    _half: bool

    @property
    @abstractmethod
    def device(self) -> Device: ...

    @property
    def _owner(self) -> object:
        return self.device

    @property
    @abstractmethod
    def closed(self) -> bool: ...

    @property
    def dtype(self) -> DType:
        return float16 if self._half else float32

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel() * self.dtype.itemsize

    def _check_live(self) -> None:
        if self.closed:
            raise RuntimeError(f"Closed or foreign buffer on {self.device}")

    def __reduce_ex__(self, protocol):
        raise TypeError("Device and stream allocations are process-local. Transfer a host copy with .cpu()")

    def __enter__(self) -> Self:
        self._check_live()
        return self

    def __exit__(self, *exc):
        self.close()

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def cpu(self) -> Tensor[*Dims]: ...

    @overload
    def to(self, device: Literal["cpu"], *, dtype: DType | str | None = None) -> Tensor[*Dims]: ...

    @overload
    def to(self, device: str, *, dtype: DType | str | None = None) -> Self | Tensor[*Dims]: ...

    def to(self, device: str, *, dtype: DType | str | None = None) -> Self | Tensor[*Dims]:
        """Download or reuse an existing allocation. Cross-device staging must be explicit."""
        self._check_live()
        target = Device(device)
        if target == CPU:
            result = self.cpu()
            return result if dtype is None else result.to(dtype=dtype)
        if (dtype is None or DType(dtype) == self.dtype) and _matches_device(self.device, target):
            return self
        raise DeviceError("Use .cpu().to(device=..., dtype=...) to change GPU or storage dtype")

    def matmul(self, other, *, transpose_left=False, transpose_right=False) -> _BufferTensor:
        return self._product(other, transpose_left, transpose_right, None, 1.0, 0.0)

    __matmul__ = matmul

    def addmm_(self, left, right, *, alpha=1.0, beta=1.0, transpose_left=False, transpose_right=False) -> Self:
        """Update a separate FP32 destination on the same device."""
        require_same_device(self, left, right)
        left._product(right, transpose_left, transpose_right, self, alpha, beta)
        return self

    def _product(self, other, ta, tb, dest, alpha, beta):
        from .tensor import _broadcast, _shape
        require_same_device(self, other)
        if type(ta) is not bool or type(tb) is not bool:
            raise TypeError("Transpose flags must be boolean")
        if not self.dtype.is_floating_point or self.dtype != other.dtype or min(self.ndim, other.ndim) < 2:
            raise ValueError("Expected matrices with matching dtypes")
        m, k = self.shape[-2:][::-1] if ta else self.shape[-2:]
        inner, n = other.shape[-2:][::-1] if tb else other.shape[-2:]
        if k != inner:
            raise ValueError("Matrix inner dimensions must agree")
        shape = _shape((*_broadcast(self.shape[:-2], other.shape[:-2]), m, n))
        if dest is not None and (dest.dtype != float32 or dest.shape != shape or
                                 dest is self or dest is other):
            raise ValueError("Expected a separate FP32 destination of the output shape")
        flags = int(ta) | (int(tb) << 1) | (int(self._half) << 2)
        return self._dispatch(other, shape, flags, dest, alpha, beta)

    @abstractmethod
    def _dispatch(self, other, shape, flags, dest, alpha, beta) -> _BufferTensor: ...


class DeviceTensor[*Dims](_BufferTensor[*Dims]):
    """Synchronous, process-local GPU storage."""
    __slots__ = ()

    @abstractmethod
    def _overwrite(self, values): ...

    def _synchronize(self):
        # Native Metal products already wait on their own command buffer.
        self._check_live()

    def matmul(self, other, *, transpose_left=False, transpose_right=False) -> DeviceTensor:
        return cast(DeviceTensor, super().matmul(other, transpose_left=transpose_left,
                                                 transpose_right=transpose_right))

    __matmul__ = matmul


def upload[*Dims](x: Tensor[*Dims], device: str, *, dtype: DType | str | None = None) -> DeviceTensor[*Dims]:
    """Upload a floating-point host tensor, preserving its shape and default dtype."""
    from .tensor import Tensor
    if not isinstance(x, Tensor):
        raise TypeError("Expected a CPU Tensor for upload")
    target = Device(device)
    if target == CPU:
        raise DeviceError("Upload requires a GPU device")
    dtype = x.dtype if dtype is None else DType(dtype)
    if x.requires_grad:
        raise DeviceError("Call .detach() before uploading a tracked tensor")
    if not x.dtype.is_floating_point or dtype not in (float16, float32):
        raise DeviceError("GPU uploads require floating-point inputs and float16 or float32 storage")
    if target == METAL:
        from .metal import tensor
        result = tensor(x, dtype=dtype)
    else:
        from .webgpu import tensor
        result = tensor(x, backend=target.backend, device=target.adapter_index, dtype=dtype)
    return cast(DeviceTensor[*Dims], result)
