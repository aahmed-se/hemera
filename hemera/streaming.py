"""Bounded next-token windows from a replayable document stream."""
from array import array
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from queue import Queue, ShutDown
import random
from threading import Thread

from . import arrow
from .bpe import BPETokenizer
from .dtypes import int32
from .tensor import Tensor, _leaf, _shape
from .text import ByteTokenizer


def _prefetched(source, limit):
    """A close or early break wakes a producer waiting on a full queue."""
    queue = Queue(limit)

    def produce():
        try:
            for batch in source:
                queue.put((batch, None))
        except ShutDown:
            return
        except Exception as exc:
            try:
                queue.put((None, exc))
            except ShutDown:
                return
        finally:
            queue.shutdown()

    worker = Thread(target=produce, name="hemera-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            try:
                batch, error = queue.get()
            except ShutDown:
                break
            if error is not None:
                raise error
            yield batch
    finally:
        queue.shutdown(immediate=True)
        worker.join(timeout=1)


def _lines(path):
    with open(path, encoding="utf-8", newline="") as stream:
        yield from stream


class StreamingDataset:
    """Next-token batches with isolated documents, right padding and replayable shuffling."""

    def __init__(self, documents: Callable[[], Iterable[str]], *, context_length: int, batch_size: int,
                 tokenizer: ByteTokenizer | BPETokenizer | None = None, shuffle_buffer: int = 0,
                 seed: int = 0, rank: int = 0, world_size: int = 1, drop_last: bool = False,
                 prefetch: int = 0):
        if not callable(documents):
            raise TypeError("Pass a function that opens a fresh document iterator for each epoch")
        if any(type(v) is not int for v in (context_length, batch_size, shuffle_buffer, seed,
                                             rank, world_size, prefetch)):
            raise TypeError("Expected integer streaming dimensions and options")
        if not 0 <= rank < world_size or shuffle_buffer < 0 or prefetch < 0:
            raise ValueError("Invalid shard or buffer size")
        self.shape = _shape((batch_size, context_length))
        self.documents = documents
        self.tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        self.shuffle_buffer, self.seed = shuffle_buffer, seed
        self.rank, self.world_size = rank, world_size
        self.drop_last, self.prefetch = drop_last, prefetch
        self.epoch = 0

    @classmethod
    def from_text(cls, path: str | Path, **options):
        """Each line, including its line ending, is a separate document."""
        return cls(lambda: _lines(path), **options)

    @classmethod
    def from_arrow(cls, path: str | Path, *, column: str = "text", **options):
        return cls(lambda: arrow.iter_text(path, column=column), **options)

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Expected a nonnegative epoch")
        self.epoch = epoch

    def _windows(self):
        width = self.shape[1]
        for doc in self.documents():
            ids = self.tokenizer.encode(doc)
            for start in range(0, len(ids) - 1, width):
                yield ids[start:start + width + 1]

    def _ordered(self, epoch):
        if self.shuffle_buffer < 2:
            yield from self._windows()
            return
        rng = random.Random(self.seed + epoch)
        pending = []
        for window in self._windows():
            if len(pending) < self.shuffle_buffer:
                pending.append(window)
            else:
                index = rng.randrange(len(pending))
                yield pending[index]
                pending[index] = window
        rng.shuffle(pending)
        yield from pending

    def _batches(self, epoch):
        batch, width = self.shape
        x, y = array("i"), array("i")
        # Shuffle once in the same order on every rank. Wait for a complete
        # global batch so drop_last gives all replicas the same step count.
        for i, window in enumerate(self._ordered(epoch)):
            if i % self.world_size == self.rank:
                pad = width + 1 - len(window)
                x.extend(window[:-1] + [0] * pad)
                y.extend(window[1:] + [-100] * pad)
            if (i + 1) % (batch * self.world_size) == 0:
                yield _leaf(self.shape, x, dtype=int32), _leaf(self.shape, y, dtype=int32)
                x, y = array("i"), array("i")
        if x and not self.drop_last:
            shape = (len(x) // width, width)
            yield _leaf(shape, x, dtype=int32), _leaf(shape, y, dtype=int32)

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        batches = self._batches(self.epoch)
        self.epoch += 1
        return _prefetched(batches, self.prefetch) if self.prefetch else batches
