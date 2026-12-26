"""Safetensors weights. All offsets refer to packed little-endian tensor data."""
from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
import sys

from . import dtypes as dt
from ._files import atomic_write, mapped_file, unique_keys
from .tensor import Tensor, _shape, from_buffer

_TAGS = {"F32": dt.float32, "F16": dt.float16, "BF16": dt.bfloat16, "I32": dt.int32,
         "I64": dt.int64, "U8": dt.uint8, "BOOL": dt.bool_}
_CODES = {dtype: tag for tag, dtype in _TAGS.items()}
_MAX_HEADER = 100_000_000


def _metadata(values):
    if not isinstance(values, Mapping) or any(not isinstance(k, str) or not isinstance(v, str)
                                              for k, v in values.items()):
        raise ValueError("Safetensors metadata requires string keys and values")
    return dict(values)


def save_safetensors(state: Mapping[str, Tensor], path: str | Path, *,
                     metadata: Mapping[str, str] | None = None) -> None:
    """Write packed model weights atomically, one tensor at a time."""
    if sys.byteorder != "little":
        raise RuntimeError("Safetensors requires a little-endian CPU")
    header: dict[str, object] = {} if metadata is None else {"__metadata__": _metadata(metadata)}
    entries = list(state.items())
    for name, t in entries:
        if not isinstance(name, str) or not name or name == "__metadata__" or not isinstance(t, Tensor):
            raise ValueError("Expected named tensors. __metadata__ is reserved")
    # Largest element width first keeps the data aligned without internal holes.
    entries.sort(key=lambda item: -item[1].dtype.itemsize)
    start = 0
    for name, t in entries:
        end = start + t.numel() * t.dtype.itemsize
        header[name] = dict(dtype=_CODES[t.dtype], shape=t.shape, data_offsets=[start, end])
        start = end
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    if len(encoded) > _MAX_HEADER:
        raise ValueError("Safetensors header too large")
    with atomic_write(path) as stream:
        stream.write(len(encoded).to_bytes(8, "little"))
        stream.write(encoded)
        for _, t in entries:
            stream.write(memoryview(t._packed()).cast("B"))


def _index(view, *, shape_check=_shape):
    n = int.from_bytes(view[:8], "little")
    base = 8 + n
    if not 0 < n <= _MAX_HEADER or base > len(view) or view[8] != ord("{"):
        raise ValueError("Invalid Safetensors header")
    header = json.loads(bytes(view[8:base]).decode("utf-8"), object_pairs_hook=unique_keys)
    metadata = _metadata(header.pop("__metadata__", {}))
    entries = {}
    ranges = []
    for name, rec in header.items():
        if not name or not isinstance(rec, dict):
            raise ValueError("Malformed Safetensors entry")
        tag, dims, span = rec.get("dtype"), rec.get("shape"), rec.get("data_offsets")
        if not isinstance(tag, str) or tag not in _TAGS:
            raise ValueError(f"Unsupported Safetensors dtype {tag!r}")
        if not isinstance(dims, list) or any(type(d) is not int for d in dims):
            raise ValueError("Invalid Safetensors shape")
        shape, dtype = shape_check(dims), _TAGS[tag]
        if not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span):
            raise ValueError("Invalid Safetensors offsets")
        start, end = span
        if start < 0 or end - start != math.prod(shape) * dtype.itemsize or end > len(view) - base:
            raise ValueError("Invalid Safetensors tensor length")
        ranges.append((start, end))
        entries[name] = (shape, dtype, base + start, base + end)
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError("Overlapping or missing Safetensors data")
        cursor = end
    if base + cursor != len(view):
        raise ValueError("Trailing Safetensors data")
    return entries, metadata


def load_safetensors(path: str | Path, *, names: Iterable[str] | None = None,
                     copy: bool = False) -> dict[str, Tensor]:
    """Validate every span. Borrow selected weights from a pinned read-only map by default."""
    return _load_with_metadata(path, names=names, copy=copy)[0]


def _load_with_metadata(path, *, names=None, copy=False):
    """Read metadata and data from the same mapping, even if a writer replaces the path."""
    view = memoryview(mapped_file(path))
    entries, metadata = _index(view)
    if isinstance(names, str):
        names = (names,)
    result = {}
    for name in entries if names is None else names:
        shape, dtype, start, end = entries[name]
        result[name] = from_buffer(view[start:end], shape=shape, dtype=dtype, copy=copy)
    return result, metadata


def safetensors_metadata(path: str | Path) -> dict[str, str]:
    """Read user metadata without materializing any tensor."""
    return _index(memoryview(mapped_file(path)))[1]
