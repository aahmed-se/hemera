"""Indexed CPU token caches with bounded, ordered preparation and batch loading."""
from array import array
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import random
import struct
import sys

from ._files import atomic_write, mapped_file
from .bpe import BPETokenizer
from .dtypes import int32
from .tensor import Tensor, _leaf, _shape, from_buffer
from .text import ByteTokenizer

# Header, contiguous int32 IDs, then one uint64 end offset per document.
_MAGIC = b"HMTOK01\0"
_HEADER = struct.Struct("<8sQQQ32s")


def _ordered_map(fn, items, workers):
    if not workers:
        yield from map(fn, items)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hemera-data") as pool:
        yield from pool.map(fn, items, buffersize=2 * workers)


def _workers(n):
    if type(n) is not int or not 0 <= n <= 64:
        raise ValueError("Expected 0 to 64 workers")
    return n


def prepare_tokens(path: str | Path, documents: Iterable[str], *,
                   tokenizer: ByteTokenizer | BPETokenizer | None = None,
                   eos_id: int | None = None, workers: int = 0) -> int:
    """Tokenize once, preserving document order. Return the total number of IDs."""
    if sys.byteorder != "little":
        raise RuntimeError("Token caches require a little-endian CPU")
    if isinstance(documents, str):
        documents = (documents,)
    tok = tokenizer if tokenizer is not None else ByteTokenizer()
    vocab = tok.vocab_size
    if not 1 <= vocab <= 16777216 or (eos_id is not None and
                                      (type(eos_id) is not int or not 0 <= eos_id < vocab)):
        raise ValueError("Expected a valid vocabulary and in-vocabulary EOS ID")

    def encode(doc):
        if not isinstance(doc, str):
            raise TypeError("Expected text documents")
        ids = array("i", tok.encode(doc))
        if eos_id is not None:
            ids.append(eos_id)
        return ids

    digest = hashlib.sha256()
    ends = array("Q")
    count = 0
    with atomic_write(path) as output:
        output.write(bytes(_HEADER.size))
        for block in _ordered_map(encode, documents, _workers(workers)):
            output.write(block)
            digest.update(block)
            count += len(block)
            ends.append(count)
        if count < 2:
            raise ValueError("Need at least two tokens")
        output.write(ends)
        digest.update(ends)
        output.seek(0)
        output.write(_HEADER.pack(_MAGIC, vocab, count, len(ends), digest.digest()))
    return count


class TokenDataset:
    """Seekable, rank-sharded batches. Packing explicitly allows cross-document context."""

    def __init__(self, path: str | Path, *, context_length: int, batch_size: int,
                 pack: bool = False, shuffle: bool = False, seed: int = 0,
                 rank: int = 0, world_size: int = 1, drop_last: bool = False,
                 workers: int = 0, verify: bool = True):
        if (any(type(v) is not int for v in (context_length, batch_size, seed, rank, world_size))
                or not 0 <= rank < world_size):
            raise ValueError("Invalid batch, seed or shard")
        if any(type(v) is not bool for v in (pack, shuffle, drop_last, verify)):
            raise TypeError("Expected Boolean dataset options")
        self.shape = _shape((batch_size, context_length))
        self.workers = _workers(workers)
        self.pack, self.shuffle, self.seed = pack, shuffle, seed
        self.rank, self.world_size, self.drop_last = rank, world_size, drop_last
        self.epoch = 0
        view = memoryview(mapped_file(path))
        if len(view) < _HEADER.size:
            raise ValueError("Truncated token cache")
        magic, vocab, n, docs, checksum = _HEADER.unpack_from(view)
        end = _HEADER.size + 4 * n
        if (magic != _MAGIC or n < 2 or not docs or not 1 <= vocab <= 16777216
                or end + 8 * docs != len(view)):
            raise ValueError("Invalid token cache header")
        if verify and hashlib.sha256(view[_HEADER.size:]).digest() != checksum:
            raise ValueError("Token cache checksum mismatch")
        self._ids = view[_HEADER.size:end].cast("i")
        self._ends = view[end:].cast("Q")
        self.vocab_size, self.token_count, self.documents = vocab, n, docs
        self.checksum = checksum.hex()
        self._prefix = array("Q", [0])
        start = 0
        for stop in self._ends:
            if not start <= stop <= n:
                raise ValueError("Invalid document offsets")
            if not pack:
                pairs = max(0, stop - start - 1)
                self._prefix.append(self._prefix[-1] + (pairs + context_length - 1) // context_length)
            start = stop
        if start != n:
            raise ValueError("Unindexed token data")
        self.windows = (n - 2) // context_length + 1 if pack else self._prefix[-1]
        if not self.windows:
            raise ValueError("No next-token pairs in the selected layout")

    def signature(self):
        return dict(checksum=self.checksum, vocab_size=self.vocab_size, tokens=self.token_count,
                    shape=list(self.shape), pack=self.pack, shuffle=self.shuffle, seed=self.seed,
                    rank=self.rank, world_size=self.world_size, drop_last=self.drop_last)

    def __len__(self):
        batch = self.shape[0]
        full, tail = divmod(self.windows, batch * self.world_size)
        return full + int(not self.drop_last and tail > self.rank * batch)

    def set_epoch(self, epoch: int):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Expected a nonnegative epoch")
        self.epoch = epoch

    def _order(self, epoch):
        # A bijection modulo the window count needs constant state, even at
        # a mid-epoch seek. Every rank applies the same permutation.
        if not self.shuffle or self.windows == 1:
            return 1, 0
        rng = random.Random(self.seed + epoch)
        step = rng.randrange(1, self.windows)
        while math.gcd(step, self.windows) != 1:
            step = rng.randrange(1, self.windows)
        return step, rng.randrange(self.windows)

    def _batch(self, index, order):
        batch, width = self.shape
        first = (index * self.world_size + self.rank) * batch
        rows = min(batch, self.windows - first)
        shape = (rows, width)
        if self.pack and not self.shuffle and (first + rows) * width < self.token_count:
            # Overlapping read-only views keep the mmap alive after the loader closes.
            start, end = first * width, (first + rows) * width
            return (from_buffer(self._ids[start:end], shape=shape, copy=False),
                    from_buffer(self._ids[start + 1:end + 1], shape=shape, copy=False))
        x, y = array("i"), array("i")
        step, offset = order
        for i in range(first, first + rows):
            w = (i * step + offset) % self.windows
            if self.pack:
                start, end = w * width, self.token_count
            else:
                doc = bisect_right(self._prefix, w) - 1
                base = self._ends[doc - 1] if doc else 0
                start = base + (w - self._prefix[doc]) * width
                end = self._ends[doc]
            n = min(width, end - start - 1)
            x.frombytes(self._ids[start:start + n].cast("B"))
            y.frombytes(self._ids[start + 1:start + n + 1].cast("B"))
            if n < width:
                x.extend([0] * (width - n))
                y.extend([-100] * (width - n))
        return _leaf(shape, x, dtype=int32), _leaf(shape, y, dtype=int32)

    def iter_from(self, epoch: int, batch: int = 0) -> Iterator[tuple[Tensor, Tensor]]:
        if type(epoch) is not int or epoch < 0 or type(batch) is not int or not 0 <= batch <= len(self):
            raise ValueError("Invalid epoch or batch cursor")
        order = self._order(epoch)
        return _ordered_map(lambda i: self._batch(i, order), range(batch, len(self)), self.workers)

    def __iter__(self):
        batches = self.iter_from(self.epoch)
        self.epoch += 1
        return batches
