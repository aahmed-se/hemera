"""UTF-8 byte tokens and reproducible next-token batches from files or memory."""
from array import array
import operator
from pathlib import Path
import random

from .dtypes import int32
from .tensor import Tensor, _shape, _leaf


class ByteTokenizer:
    vocab_size = 256

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def token_bytes(token: int) -> bytes:
        return bytes([operator.index(token)])

    @staticmethod
    def decode(tokens) -> str:
        # Generated token sequences may end in the middle of a UTF-8 character.
        return bytes(tokens).decode("utf-8", errors="replace")


class ByteCorpus:
    """Sample windows directly from a byte file. No full-corpus tensor is built."""
    def __init__(self, source: bytes | str | Path, *, context_length: int, batch_size: int, seed=0):
        self.shape = _shape((batch_size, context_length))
        self.seed = operator.index(seed)
        self.source = source if isinstance(source, bytes) else Path(source)
        self.length = len(self.source) if isinstance(self.source, bytes) else self.source.stat().st_size
        if self.length <= context_length:
            raise ValueError("Need at least context_length + 1 bytes to make shifted targets")

    def batch(self, step: int) -> tuple[Tensor[int, int], Tensor[int, int]]:
        step = operator.index(step)
        if step < 0:
            raise ValueError("Step must be nonnegative")
        batch_size, width = self.shape
        rng = random.Random(self.seed + step)
        inputs, targets = array("i"), array("i")
        starts = [rng.randrange(self.length - width) for _ in range(batch_size)]

        def append(block):
            if len(block) != width + 1:
                raise ValueError("Corpus was truncated while sampling")
            inputs.extend(block[:-1])
            targets.extend(block[1:])

        if isinstance(self.source, bytes):
            for start in starts:
                append(self.source[start:start + width + 1])
        else:
            with self.source.open("rb") as stream:
                for start in starts:
                    stream.seek(start)
                    append(stream.read(width + 1))
        return _leaf(self.shape, inputs, dtype=int32), _leaf(self.shape, targets, dtype=int32)
