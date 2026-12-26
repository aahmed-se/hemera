"""Deterministic byte-pair training in Python and ranked merges in Blood."""
from array import array
from collections import Counter
from collections.abc import Iterable
import json
import operator
from pathlib import Path

from . import _native
from ._files import atomic_write, unique_keys

_MAX_VOCAB = 65536
_MAX_PIECE = 4096
_FORMAT = "hemera.byte-bpe.v1"


def _merge(ids, pair, new_id):
    result = []
    i = 0
    left, right = pair
    while i < len(ids):
        if ids[i] == left and i + 1 < len(ids) and ids[i + 1] == right:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


class BPETokenizer:
    """The first 256 IDs are bytes. Each subsequent ID represents one ordered pair."""

    def __init__(self, merges=()):
        pieces = [bytes([i]) for i in range(256)]
        rules = []
        seen = set()
        for pair in merges:
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or len(pieces) >= _MAX_VOCAB
                    or any(type(i) is not int or not 0 <= i < len(pieces) for i in pair)):
                raise ValueError("Invalid BPE merge or forward reference")
            a, b = pair
            if (a, b) in seen or len(pieces[a]) + len(pieces[b]) > _MAX_PIECE:
                raise ValueError("Duplicate or oversized BPE merge")
            seen.add((a, b))
            pieces.append(pieces[a] + pieces[b])
            rules.append((a, b))
        self._pieces = tuple(pieces)
        self._merges = tuple(rules)
        self._table = array("Q", (i for pair in rules for i in pair))

    @property
    def merges(self) -> tuple[tuple[int, int], ...]:
        return self._merges

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    @classmethod
    def train(cls, documents: Iterable[str] | str, *, vocab_size: int = 320,
              min_frequency: int = 2, max_bytes: int = 262144):
        """Learn from a bounded prefix, breaking frequency ties by ascending token IDs."""
        if (any(type(i) is not int for i in (vocab_size, min_frequency, max_bytes))
                or not 256 <= vocab_size <= _MAX_VOCAB or min_frequency < 1 or max_bytes < 1):
            raise ValueError("Expected vocabulary 256..65536 and positive frequency and byte budget")
        if vocab_size == 256:
            return cls()
        sample = []
        remaining = max_bytes
        for doc in (documents,) if isinstance(documents, str) else documents:
            if not isinstance(doc, str):
                raise TypeError("BPE training documents must be strings")
            data = doc[:remaining].encode("utf-8")[:remaining]
            if len(data) > 1:
                sample.append(list(data))
            remaining -= len(data)
            if not remaining:
                break
        lengths = [1] * 256
        rules = []
        while len(lengths) < vocab_size:
            counts = Counter()
            for ids in sample:
                counts.update(zip(ids, ids[1:]))
            eligible = (pair for pair, count in counts.items() if count >= min_frequency
                        and lengths[pair[0]] + lengths[pair[1]] <= _MAX_PIECE)
            pair = min(eligible, key=lambda p: (-counts[p], p), default=None)
            if pair is None:
                break
            sample = [_merge(ids, pair, len(lengths)) for ids in sample]
            rules.append(pair)
            lengths.append(lengths[pair[0]] + lengths[pair[1]])
        return cls(rules)

    def encode(self, text: str) -> list[int]:
        return _native.bpe(bytearray(text, "utf-8"), self._table)

    def token_bytes(self, token: int) -> bytes:
        """Raw bytes of one piece. A UTF-8 character may span several pieces."""
        i = operator.index(token)
        if not 0 <= i < self.vocab_size:
            raise ValueError(f"Token {i} is outside the vocabulary")
        return self._pieces[i]

    def decode(self, tokens: Iterable[int], *, errors: str = "replace") -> str:
        result = bytearray()
        for token in tokens:
            result.extend(self.token_bytes(token))
        return result.decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        with atomic_write(path, binary=False) as stream:
            json.dump({"format": _FORMAT, "merges": self.merges}, stream, separators=(",", ":"))

    @classmethod
    def load(cls, path: str | Path):
        with open(path, encoding="utf-8") as stream:
            record = json.load(stream, object_pairs_hook=unique_keys)
        if (not isinstance(record, dict) or record.get("format") != _FORMAT
                or not isinstance(record.get("merges"), list)):
            raise ValueError("Expected a Hemera byte BPE tokenizer")
        return cls(record["merges"])
