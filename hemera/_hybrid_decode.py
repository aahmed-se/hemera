"""CPU state slots for the continuous batcher. No prompt replay."""
from array import array
from collections.abc import Iterable, Mapping
import math

from .devices import CPU
from .inference import DecodeChunk, _ids, _positive
from .nn.hybrid import HybridLM, HybridState
from .shapes import ShapeError
from .tensor import Tensor, _leaf, _shape, no_grad


class HybridDecodeState:
    device = CPU

    def __init__(self, model: HybridLM, max_sequences: int):
        if any(layer.training for layer in model.modules()):
            raise ValueError("Call eval() before creating a hybrid batcher")
        self.model = model
        self.capacity = self.max_sequences = _positive("max_sequences", max_sequences)
        self.vocab_size = model.config.vocab_size
        self.token_limit = model.config.context_length
        self._bounded = "attention" in model.config.layout
        self._slots: dict[int, HybridState] = {}
        self._weights = tuple(p._node for p in model.parameters())
        self.weight_bytes = sum(p.nbytes for p in model.parameters())
        self.transfers: dict[str, int] = {}
        self._closed = False

    @property
    def used_units(self) -> int:
        return len(self._slots)

    @property
    def nbytes(self) -> int:
        return sum(state.nbytes for state in self._slots.values())

    def reservation(self, prompt_length: int, steps: int) -> int:
        if self._bounded and prompt_length + steps - 1 > self.token_limit:
            raise ShapeError("Prompt and requested generation exceed the hybrid attention context")
        return 1

    def prepare(self, prompt: list[int]) -> list[int]:
        return prompt.copy()

    def chunk(self, slot: int, window: list[int], budget: int) -> DecodeChunk:
        # Derive the offset from committed state. A failed append can be retried.
        current = self._slots.get(slot)
        start = current.position if current is not None and len(window) > 1 else 0
        tokens = window[start:start + budget]
        return DecodeChunk(tokens, start + len(tokens) == len(window))

    def advance(self, window: list[int], token: int) -> list[int]:
        return [token]

    def append(self, chunks: Mapping[int, Iterable[int]]) -> Tensor[int, int]:
        if self._closed:
            raise RuntimeError("Closed hybrid decode state")
        if (any(layer.training for layer in self.model.modules())
                or tuple(p._node for p in self.model.parameters()) != self._weights):
            raise RuntimeError("Hybrid decoding requires unchanged evaluation weights")
        if not chunks or any(type(i) is not int or not 0 <= i < self.capacity for i in chunks):
            raise ValueError("Expected valid state slots")
        ids = {i: _ids(tokens, self.vocab_size) for i, tokens in chunks.items()}
        if sum(map(len, ids.values())) > self.token_limit:
            raise ValueError("Exceeded batch token budget")
        shape = _shape((len(ids), self.vocab_size))
        scores = array("f")
        updated = {}
        with no_grad():
            for slot, tokens in ids.items():
                logits, state = self.model.forward_chunk(Tensor([tokens]), self._slots.get(slot))
                scores.extend(logits[0, -1]._read())
                updated[slot] = state
        if not all(map(math.isfinite, scores)):
            raise ValueError("Nonfinite generation logits")
        self._slots.update(updated)
        return _leaf(shape, scores)

    def release(self, slot: int) -> None:
        self._slots.pop(slot, None)

    def close(self) -> None:
        self._closed = True
        self._slots.clear()
        self._weights = ()
