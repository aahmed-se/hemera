"""Read large, possibly sharded SafeTensors files without an unbounded dense tensor."""

from array import array
from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from . import _native, dtypes
from ._files import mapped_file, unique_keys
from .safetensors import _index
from .tensor import _LIMIT, _shape, _leaf


def read_json(path, limit=32 << 20):
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Oversize JSON file {path}")
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return obj


def _large_shape(dims):
    if not 1 <= len(dims) <= 2 or min(dims) <= 0 or math.prod(dims) > (1 << 63) - 1:
        raise ValueError("Expected a positive vector or matrix within signed 64-bit indexing")
    return tuple(dims)


def shard_map(index):
    names = index.get("weight_map")
    if not isinstance(names, dict) or not names:
        raise ValueError("Expected a nonempty SafeTensors weight_map")
    for key, name in names.items():
        if (
            not key
            or not isinstance(name, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*\.safetensors", name)
        ):
            raise ValueError("Invalid SafeTensors shard filename")
    return names


class _WeightRows:
    shape: tuple[int, ...]

    def read(self, start=0, stop=None, left=0, right=None):
        raise NotImplementedError

    def _window(self, start, stop, left, right):
        rows, cols = self.shape if len(self.shape) == 2 else (1, self.shape[0])
        stop = rows if stop is None else stop
        right = cols if right is None else right
        if any(type(i) is not int for i in (start, stop, left, right)) or not (
            0 <= start < stop <= rows and 0 <= left < right <= cols
        ):
            raise ValueError("Weight slice outside mapped dimensions")
        return start, stop, left, right, cols

    def blocks(self, max_elements=_LIMIT):
        if type(max_elements) is not int or not 0 < max_elements <= _LIMIT:
            raise ValueError("Invalid block capacity")
        width = self.shape[-1]
        if width > max_elements:
            raise ValueError("A complete row must fit in a block")
        rows = self.shape[0] if len(self.shape) == 2 else 1
        step = max_elements // width
        for i in range(0, rows, step):
            yield i, self.read(i, min(i + step, rows))


@dataclass(frozen=True)
class MappedWeight(_WeightRows):
    """An immutable logical weight. Byte offsets are relative to the pinned file."""

    shape: tuple[int, ...]
    dtype: dtypes.DType
    offset: int
    end: int
    _view: memoryview

    def read(self, start=0, stop=None, left=0, right=None):
        """Materialize a checked rectangle as a contiguous FP32 tensor."""
        start, stop, left, right, cols = self._window(start, stop, left, right)
        shape = _shape((stop - start, right - left) if len(self.shape) == 2 else (right - left,))
        raw = array(self.dtype.typecode)
        size = self.dtype.itemsize
        if left == 0 and right == cols:
            raw.frombytes(self._view[self.offset + start * cols * size : self.offset + stop * cols * size])
        else:
            for i in range(start, stop):
                base = self.offset + i * cols * size
                raw.frombytes(self._view[base + left * size : base + right * size])
        data = raw if self.dtype == dtypes.float32 else _native.unpack16(raw, self.dtype == dtypes.bfloat16)
        return _leaf(shape, data)


class _MappedFiles[T](Mapping[str, T]):
    _entries: dict[str, T]
    _files: list

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __getitem__(self, key):
        return self._entries[key]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._entries.clear()
        for view, data in self._files:
            view.release()
            data.close()
        self._files.clear()


class MappedWeights(_MappedFiles[MappedWeight]):
    """Open a directory, index or single file. Views expire when the mapping closes."""

    def __init__(self, path):
        self._files = []
        self._entries = {}
        path = Path(path)
        if path.is_dir():
            index = path / "model.safetensors.index.json"
            path = index if index.exists() else path / "model.safetensors"
        root = path.parent.resolve()
        if path.resolve().parent != root:
            raise ValueError("Weight path escapes the checkpoint directory")
        if path.name.endswith(".safetensors.index.json"):
            lookup = shard_map(read_json(path))
            shards = sorted(set(lookup.values()))
        elif path.suffix == ".safetensors":
            lookup = None
            shards = [path.name]
        else:
            raise ValueError("Expected SafeTensors file or index")
        try:
            for name in shards:
                src = root / name
                if src.resolve().parent != root:
                    raise ValueError("Shard escapes the checkpoint directory")
                data = mapped_file(src)
                view = memoryview(data)
                self._files.append((view, data))
                entries, _ = _index(view, shape_check=_large_shape)
                for key, (shape, dtype, start, end) in entries.items():
                    if key in self._entries or (lookup is not None and lookup.get(key) != name):
                        raise ValueError(f"Duplicate or misindexed tensor {key}")
                    if not dtype.is_floating_point:
                        raise ValueError(f"Expected floating weights for {key}")
                    self._entries[key] = MappedWeight(shape, dtype, start, end, view)
            if lookup is not None and self._entries.keys() != lookup.keys():
                raise ValueError("Missing tensors listed in SafeTensors index")
        except BaseException:
            self.close()
            raise
