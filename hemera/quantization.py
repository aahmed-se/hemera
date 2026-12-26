"""Immutable row-block weights. Only explicit dequantization creates a dense matrix."""
from array import array
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Literal

from . import _native, dtypes as dt
from ._files import unique_keys
from .safetensors import _load_with_metadata, save_safetensors
from .shapes import ShapeError
from .tensor import Tensor, _LIMIT, _QUANTIZED_LINEAR, _leaf, _op, _shape, from_buffer

type QuantFormat = Literal["int8", "int4", "nf4"]
_FORMATS = ("int8", "int4", "nf4")
_INT4_VALID = bytes(i < 240 and i % 16 != 15 for i in range(256))


def _layout(format, block_size):
    if sys.byteorder != "little":
        raise RuntimeError("Packed projections require a little-endian CPU")
    if format not in _FORMATS or type(block_size) is not int or not 1 <= block_size <= _LIMIT:
        raise ValueError(f"Expected int8, int4 or nf4 and a block size in [1, {_LIMIT}]")
    return _FORMATS.index(format)


@dataclass(frozen=True, slots=True)
class QuantizedWeight:
    """Codes in row-major order, low nibble first, plus one FP32 absmax per row block."""
    shape: tuple[int, int]
    format: QuantFormat
    block_size: int
    codes: bytes = field(repr=False)
    _scales: bytes = field(repr=False)

    def __post_init__(self):
        _layout(self.format, self.block_size)
        if (type(self.shape) is not tuple or len(self.shape) != 2 or any(type(i) is not int for i in self.shape)
                or type(self.codes) is not bytes or type(self._scales) is not bytes):
            raise ValueError("Expected a matrix shape and immutable packed bytes")
        rows, cols = _shape(self.shape)
        n = rows * cols
        expected = n if self.format == "int8" else (n + 1) // 2
        groups = rows * ((cols + self.block_size - 1) // self.block_size)
        if len(self.codes) != expected or len(self._scales) != 4 * groups:
            raise ValueError("Invalid packed weight length")
        if self.format != "int8" and n % 2 and self.codes[-1] > 15:
            raise ValueError("Nonzero final padding nibble")
        if ((self.format == "int8" and 255 in self.codes) or
                (self.format == "int4" and 0 in self.codes.translate(_INT4_VALID))):
            raise ValueError("Reserved integer quantization code")
        if any(not math.isfinite(s) or s < 0 for s in self.scales):
            raise ValueError("Invalid quantization scale")

    @property
    def scales(self) -> memoryview[float]:
        return memoryview(self._scales).cast("f")

    @property
    def nbytes(self) -> int:
        return len(self.codes) + len(self._scales)

    def _append(self, plan):
        plan.extend((self.shape[1], _FORMATS.index(self.format), self.block_size))
        for payload in (self._scales, self.codes):
            end = len(payload) // 8 * 8
            plan.frombytes(memoryview(payload)[:end])
            if end < len(payload):
                plan.append(int.from_bytes(payload[end:], "little"))

    def dequantize(self) -> Tensor[int, int]:
        plan = array("Q")
        self._append(plan)
        return _leaf(self.shape, _native.dequantize(*self.shape, plan))

    def linear[*Batch](self, x: Tensor[*Batch, int]) -> Tensor[*Batch, int]:
        if not isinstance(x, Tensor) or not x.ndim or x.shape[-1] != self.shape[1]:
            raise ShapeError(f"Packed linear expected final dimension {self.shape[1]}")
        return _op(_QUANTIZED_LINEAR, _shape((*x.shape[:-1], self.shape[0])), x, axis=self)

    def save(self, path: str | Path) -> None:
        spec = dict(version=1, shape=self.shape, format=self.format, block_size=self.block_size)
        state = {"codes": from_buffer(self.codes, dtype=dt.uint8, copy=False),
                 "scales": from_buffer(self._scales, dtype=dt.float32, copy=False)}
        save_safetensors(state, path, metadata={"hemera.quantized": json.dumps(spec)})

    @classmethod
    def load(cls, path: str | Path) -> QuantizedWeight:
        state, metadata = _load_with_metadata(path)
        spec = json.loads(metadata.get("hemera.quantized", "null"), object_pairs_hook=unique_keys)
        if (not isinstance(spec, dict) or set(spec) != {"version", "shape", "format", "block_size"}
                or spec["version"] != 1 or not isinstance(spec["shape"], list)
                or set(state) != {"codes", "scales"} or state["codes"].dtype != dt.uint8
                or state["scales"].dtype != dt.float32 or any(t.ndim != 1 for t in state.values())):
            raise ValueError("Invalid packed Hemera weight")
        return cls(tuple(spec["shape"]), spec["format"], spec["block_size"],
                   state["codes"]._packed().tobytes(), state["scales"]._packed().tobytes())


def quantize(weight: Tensor[int, int], format: QuantFormat = "int4", *, block_size: int = 64) -> QuantizedWeight:
    """Copy a floating-point matrix into a frozen packed weight on the host."""
    kind = _layout(format, block_size)
    if not isinstance(weight, Tensor) or weight.ndim != 2 or not weight.dtype.is_floating_point:
        raise ValueError("Expected a floating-point weight matrix")
    rows, cols = weight.shape
    codes, scales = _native.quantize(rows, cols, kind, block_size, weight._read())
    return QuantizedWeight((rows, cols), format, block_size, codes, scales)
