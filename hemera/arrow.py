"""Uncompressed Arrow IPC files and streams backed by Blood's Arrow reader."""
from array import array
from collections.abc import Iterable, Iterator
from itertools import batched
from pathlib import Path

from . import _native, dtypes as dt
from ._files import atomic_write, mapped_file
from .tensor import Tensor, _leaf, _shape, from_buffer

_NUMERIC = {1: dt.float32, 2: dt.int32, 3: dt.int64, 4: dt.uint8}


def _name(column):
    if not isinstance(column, str) or not column:
        raise ValueError("Expected a nonempty Arrow column name")
    return bytearray(column, "utf-8")


def write_text(path: str | Path, documents: Iterable[str], *, column: str = "text",
               batch_size: int = 256) -> None:
    """Atomically write one UTF-8 IPC stream, taking at most batch_size documents at once."""
    name = _name(column)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    with atomic_write(path) as stream:
        wire = None
        for batch in batched(documents, batch_size):
            data = bytearray()
            offsets = array("Q", [0])
            for doc in batch:
                if not isinstance(doc, str):
                    raise TypeError("Arrow text documents must be strings")
                data.extend(doc.encode("utf-8"))
                offsets.append(len(data))
            first = wire is None
            wire, schema_end = _native.arrow_text(name, data, offsets)
            stream.write(wire[0 if first else schema_end:-8])
        if wire is None:
            wire, schema_end = _native.arrow_text(name, bytearray(), array("Q", [0]))
            stream.write(wire[:schema_end])
        stream.write(wire[-8:])


def _batches(path, columns):
    names = [_name(column) for column in columns]
    if not names or len(set(columns)) != len(names):
        raise ValueError("Select at least one distinct Arrow column")
    source = mapped_file(path, private=True)
    view = memoryview(source).toreadonly()
    is_file = source[:6] == b"ARROW1"
    cursor = 0
    while True:
        spans = [_native.arrow_column(source, cursor, is_file, name) for name in names]
        next_cursor, rows, tag = spans[0][:3]
        if not tag:
            return
        if next_cursor <= cursor:
            raise ValueError("Invalid Arrow IPC cursor")
        cursor = next_cursor
        if rows:
            yield view, spans


def _strings(view, span) -> Iterator[str]:
    _, rows, tag, start, _, data, size = span
    if tag not in (6, 7):
        raise TypeError("Expected an Arrow Utf8 or LargeUtf8 column")
    width = 4 if tag == 6 else 8
    offsets = view[start:start + width * (rows + 1)].cast("i" if tag == 6 else "q")
    values = view[data:data + size]
    for i in range(rows):
        yield str(values[offsets[i]:offsets[i + 1]], "utf-8")


def iter_text(path: str | Path, *, column: str = "text") -> Iterator[str]:
    """Decode one document at a time, including empty strings."""
    for view, spans in _batches(path, (column,)):
        yield from _strings(view, spans[0])


def _column(view, span, copy):
    _, rows, tag, start, _, _, _ = span
    if tag in (6, 7):
        return tuple(_strings(view, span))
    shape = _shape((rows,))
    if tag == 5:
        if copy is False:
            raise BufferError("Arrow Boolean data is bit-packed and must be unpacked")
        data = array("B", ((view[start + i // 8] >> (i % 8)) & 1 for i in range(rows)))
        return _leaf(shape, data, dtype=dt.bool_)
    dtype = _NUMERIC[tag]
    return from_buffer(view[start:start + rows * dtype.itemsize], shape=shape, dtype=dtype, copy=copy is True)


def iter_batches(path: str | Path, *, columns: Iterable[str], copy: bool | None = None
                 ) -> Iterator[dict[str, Tensor | tuple[str, ...]]]:
    """Project non-null flat columns. Fixed-width tensors borrow storage unless copy=True.

    Text is decoded to tuples. Boolean tensors require unpacking and reject copy=False.
    """
    if copy is not None and type(copy) is not bool:
        raise TypeError("copy must be True, False or None")
    selected = (columns,) if isinstance(columns, str) else tuple(columns)
    for view, spans in _batches(path, selected):
        yield {key: _column(view, span, copy) for key, span in zip(selected, spans, strict=True)}
