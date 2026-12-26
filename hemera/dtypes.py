"""Storage types and checked conversions. The differentiable tape uses FP32."""
from array import array
from enum import StrEnum
from operator import index
from typing import Any
import sys

from . import _native


class DType(StrEnum):
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"
    int32 = "int32"
    int64 = "int64"
    uint8 = "uint8"
    bool = "bool"

    @property
    def itemsize(self):
        return _WIDTH[self]

    @property
    def typecode(self) -> Any:
        return _CODE[self]

    @property
    def is_floating_point(self):
        return self in (float32, float16, bfloat16)


float32, float16, bfloat16, int32, int64, uint8, bool_ = DType
_CODE = {float32: "f", float16: "H", bfloat16: "H", int32: "i", int64: "q", uint8: "B", bool_: "B"}
_WIDTH = {float32: 4, float16: 2, bfloat16: 2, int32: 4, int64: 8, uint8: 1, bool_: 1}
for _dt in DType:
    if array(_dt.typecode).itemsize != _dt.itemsize:
        raise ImportError(f"Unsupported storage width for {_dt}")


def buffer_dtype(mv):
    fmt = mv.format
    if fmt.startswith(("<", ">", "!")) and mv.itemsize > 1:
        if (fmt[0] == "<") != (sys.byteorder == "little"):
            raise TypeError("A native-endian buffer is required")
    code = fmt.lstrip("=@<>!")
    if code == "l":
        code = "i" if mv.itemsize == 4 else "q"
    dtype = {"f": float32, "e": float16, "i": int32, "q": int64,
             "B": uint8, "?": bool_}.get(code)
    if dtype is None or mv.itemsize != dtype.itemsize:
        raise TypeError(f"Unsupported buffer format {fmt!r}")
    return dtype


def encode(values, dtype):
    if dtype.is_floating_point:
        data = values if isinstance(values, array) and values.typecode == "f" else array("f", values)
        return data if dtype == float32 else _native.pack16(data, dtype == bfloat16)
    out = array(dtype.typecode)
    for x in values:
        if isinstance(x, float):
            if not x.is_integer():
                raise ValueError(f"Cannot convert {x} to {dtype} without truncation")
            x = int(x)
        n = index(x)
        if dtype == bool_ and n not in (0, 1):
            raise ValueError("Boolean values must be 0 or 1")
        out.append(n)
    return out


def decode(raw, dtype):
    if dtype in (float16, bfloat16):
        return _native.unpack16(raw, dtype == bfloat16)
    return raw


def as_compute(values, dtype):
    if dtype.is_floating_point:
        return values
    if dtype in (int32, int64) and any(abs(x) > 16777216 for x in values):
        raise OverflowError("Index exceeds the exact FP32 execution range")
    return array("f", values)
