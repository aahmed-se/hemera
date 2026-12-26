"""Read little-endian GGUF v2/v3 decoder weights. No model code is executed."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from struct import Struct
from types import MappingProxyType

from . import _native, dtypes
from ._files import mapped_file
from .tensor import _leaf, _shape
from .weights import MappedWeight, _large_shape, _MappedFiles, _WeightRows

# GGML type -> (display name, logical block size, serialized bytes).
_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    30: ("BF16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
}
_FLOAT = {0: dtypes.float32, 1: dtypes.float16, 30: dtypes.bfloat16}
_SCALARS = {i: Struct("<" + code) for i, code in enumerate("BbHhIifBxxQqd") if code != "x"}
_SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")
_MAX_HEADER = 128 << 20


@dataclass(frozen=True)
class _PackedRows:
    kind: int
    skip: int
    cols: int
    stride: int
    codes: bytearray

    def row(self, i):
        return _native.gguf_rows(
            self.kind, self.skip, self.cols, memoryview(self.codes)[i * self.stride : (i + 1) * self.stride], 1
        )


@dataclass(frozen=True)
class GGUFTensor(_WeightRows):
    """An immutable descriptor. Reads return owned FP32 values while the file is open."""

    shape: tuple[int, ...]
    kind: int
    offset: int
    end: int
    _view: memoryview

    @property
    def format(self):
        return _TYPES[self.kind][0]

    @property
    def quantized(self):
        return self.kind not in _FLOAT

    def _packed(self, rows=None, cols=None):
        a, b = rows or (0, None)
        lo, hi = cols or (0, None)
        a, b, lo, hi, width = self._window(a, b, lo, hi)
        _, tile, size = _TYPES[self.kind]
        first, last = lo // tile, (hi + tile - 1) // tile
        stride = width // tile * size
        take = (last - first) * size
        start = self.offset + a * stride + first * size
        if take == stride:
            codes = bytearray(self._view[start : start + (b - a) * stride])
        else:
            codes = bytearray()
            for i in range(b - a):
                base = start + i * stride
                codes.extend(self._view[base : base + take])
        return _PackedRows(self.kind, lo % tile, hi - lo, take, codes)

    def read(self, start=0, stop=None, left=0, right=None):
        if not self.quantized:
            return MappedWeight(self.shape, _FLOAT[self.kind], self.offset, self.end, self._view).read(
                start, stop, left, right
            )
        a, b, lo, hi, _ = self._window(start, stop, left, right)
        shape = _shape((b - a, hi - lo) if len(self.shape) == 2 else (hi - lo,))
        data = self._packed((a, b), (lo, hi))
        return _leaf(shape, _native.gguf_rows(self.kind, data.skip, data.cols, data.codes, b - a))


class _Header:
    def __init__(self, view, limit):
        self.view = view
        self.limit = min(len(view), limit)
        self.pos = 0
        self.remaining = 4_000_000

    def take(self, n):
        if n > self.limit - self.pos:
            raise ValueError("Truncated or oversized GGUF header")
        start = self.pos
        self.pos += n
        return start

    def string(self, limit=16 << 20):
        n = self.u64()
        if n > limit:
            raise ValueError("Oversized GGUF string")
        i = self.take(n)
        return bytes(self.view[i : i + n]).decode("utf-8")

    def u32(self) -> int:
        return _SCALARS[4].unpack_from(self.view, self.take(4))[0]

    def u64(self) -> int:
        return _SCALARS[10].unpack_from(self.view, self.take(8))[0]

    def scalar(self, kind):
        if kind == 8:
            return self.string()
        fmt = _SCALARS.get(kind)
        if fmt is None:
            raise ValueError(f"Unsupported GGUF metadata type {kind}")
        value = fmt.unpack_from(self.view, self.take(fmt.size))[0]
        if kind == 7:
            if value > 1:
                raise ValueError("Invalid GGUF boolean")
            return bool(value)
        return value

    def value(self):
        kind = self.u32()
        if kind != 9:
            return self.scalar(kind)
        element, n = self.u32(), self.u64()
        if (element != 8 and element not in _SCALARS) or n > self.remaining:
            raise ValueError("Invalid or oversized GGUF metadata array")
        self.remaining -= n
        return tuple(self.scalar(element) for _ in range(n))

    def parse(self):
        if self.u32() != 0x46554747:
            raise ValueError("Expected little-endian GGUF magic")
        version = self.u32()
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        count, pairs = self.u64(), self.u64()
        if not 1 <= count <= 100_000 or pairs > 65_536:
            raise ValueError("Invalid GGUF tensor or metadata count")
        meta = {}
        for _ in range(pairs):
            key = self.string(65535)
            if not key or key in meta or "\x00" in key:
                raise ValueError("Invalid or duplicate GGUF metadata key")
            meta[key] = self.value()
        alignment = meta.get("general.alignment", 32)
        if type(alignment) is not int or not 8 <= alignment <= 1 << 20 or alignment % 8:
            raise ValueError("Invalid GGUF alignment")
        desc = {}
        for _ in range(count):
            name = self.string(64)
            if not name or name in desc or "\x00" in name:
                raise ValueError("Invalid or duplicate GGUF tensor name")
            rank = self.u32()
            if rank not in (1, 2):
                raise ValueError("GGUF decoder weights must be vectors or matrices")
            shape = _large_shape(tuple(self.u64() for _ in range(rank))[::-1])
            kind, offset = self.u32(), self.u64()
            if kind not in _TYPES:
                raise ValueError(f"Unsupported GGML tensor type {kind} for {name}")
            _, tile, size = _TYPES[kind]
            if shape[-1] % tile or offset % alignment:
                raise ValueError(f"Misaligned GGUF offset or block width for {name}")
            length = shape[-1] // tile * size * (shape[0] if rank == 2 else 1)
            desc[name] = (offset, offset + length, kind, shape)
        start = (self.pos + alignment - 1) // alignment * alignment
        entries = {}
        prev = 0
        for name, (lo, hi, kind, shape) in sorted(desc.items(), key=lambda item: item[1][0]):
            if lo < prev or hi > len(self.view) - start:
                raise ValueError(f"Overlapping or truncated GGUF tensor {name}")
            entries[name] = GGUFTensor(shape, kind, start + lo, start + hi, self.view)
            prev = hi
        return version, meta, entries


class GGUFFile(_MappedFiles[GGUFTensor]):
    """Map a single checkpoint or its first numbered shard. Closing expires descriptors."""

    metadata: Mapping

    def __init__(self, path):
        self._files = []
        self._entries = {}
        path = Path(path).expanduser()
        root = path.parent.resolve()
        budget = _MAX_HEADER
        prefix = path.stem
        parts = 1
        total = None
        try:
            i = 0
            while i < parts:
                shard = path if not i else path.with_name(f"{prefix}-{i + 1:05}-of-{parts:05}.gguf")
                if shard.resolve().parent != root:
                    raise ValueError("GGUF shard escapes the checkpoint directory")
                data = mapped_file(shard)
                view = memoryview(data)
                self._files.append((view, data))
                header = _Header(view, budget)
                version, meta, entries = header.parse()
                budget -= header.pos
                count = meta.get("split.count", 1)
                number = meta.get("split.no", 0 if count == 1 else None)
                declared = meta.get("split.tensors.count")
                if type(count) is not int or not 1 <= count <= 1024 or type(number) is not int or number != i:
                    raise ValueError("Invalid GGUF shard count or order")
                if (declared is not None or count > 1) and (
                    type(declared) is not int or not count <= declared <= 100_000
                ):
                    raise ValueError("Invalid GGUF split tensor count")
                if not i:
                    parts, total = count, declared
                    self.version = version
                    self.metadata = MappingProxyType(meta)
                    if parts > 1:
                        match = _SHARD.fullmatch(path.name)
                        if not match or match[2] != "00001" or int(match[3]) != parts:
                            raise ValueError("Open the first numbered GGUF shard")
                        prefix = match[1]
                elif (
                    count != parts
                    or total != declared
                    or version != self.version
                    or any(
                        k != "split.no" and k in self.metadata and self.metadata[k] != v
                        for k, v in meta.items()
                    )
                ):
                    raise ValueError("Conflicting GGUF shard metadata")
                if entries.keys() & self._entries.keys():
                    raise ValueError("Duplicate tensor in GGUF shards")
                self._entries.update(entries)
                i += 1
            if total is not None and total != len(self):
                raise ValueError("Inconsistent GGUF split tensor count")
        except BaseException:
            self.close()
            raise
