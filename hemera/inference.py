"""Synchronous CPU inference. A scheduler tick issues one ragged Blood forward pass."""
from array import array
from collections import deque
from heapq import nlargest
from itertools import islice
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import operator
import random
from threading import RLock
from typing import Literal

from . import _native, profiler
from .dtypes import float32
from .nn import (AdapterLM, CausalLM, DecoderBlock, Embedding, GroupedQueryAttention,
                 Linear, LoRALinear, QuantizedLinear, QuantizedLM, RMSNorm, SwiGLU)
from .nn.decoder import _sample_token, _stock
from .quantization import _FORMATS, QuantizedWeight
from .tensor import Tensor, _LIMIT, _leaf, _mixed, _shape, get_backend


def _positive(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _ids(tokens, vocab):
    values = [operator.index(i) for i in tokens]
    if not values or any(i < 0 or i >= vocab for i in values):
        raise ValueError("Expected nonempty in-vocabulary token IDs")
    return values


def _snapshot(model, page_size, pages, slots):
    """Pack in decoder order once. Every projection has a format, block size and rank."""
    cfg = model.config
    if (type(model) not in (CausalLM, QuantizedLM, AdapterLM) or "forward" in vars(model)
            or cfg.moe is not None or model.head is not None or not cfg.tie_embeddings
            or not _stock(model.embedding, Embedding) or len(model.blocks) != cfg.layers):
        raise ValueError("Paged inference expects a built-in dense decoder with tied embeddings")
    d = cfg.width
    kv = d // cfg.heads * cfg.kv_heads
    layout = array("Q", [cfg.vocab_size, cfg.context_length, d, cfg.layers, cfg.heads,
                         cfg.kv_heads, cfg.hidden, cfg.rope_base, page_size, pages, slots])
    values = array("f")
    codes = bytearray()

    def store(tensor, shape):
        if not isinstance(tensor, Tensor) or tensor.dtype != float32 or tensor.shape != shape:
            raise ValueError(f"Expected FP32 decoder parameter of shape {shape}")
        values.extend(tensor._packed())

    def norm(layer):
        if not _stock(layer, RMSNorm) or layer.eps != 1e-6:
            raise ValueError("Expected standard decoder RMSNorm")
        store(layer.weight, (d,))

    def project(layer, rows, cols):
        adapter = layer if _stock(layer, LoRALinear) else None
        base = layer if adapter is None else adapter.base
        if not (_stock(base, Linear) or _stock(base, QuantizedLinear)) or base.bias is not None:
            raise ValueError("Expected a bias-free decoder projection")
        w = base.weight
        rank = 0 if adapter is None else adapter.rank
        if isinstance(w, QuantizedWeight):
            if w.shape != (rows, cols):
                raise ValueError("Incorrect packed projection dimensions")
            layout.extend((_FORMATS.index(w.format) + 1, w.block_size, rank))
            codes.extend(w.codes)
            values.frombytes(w.scales.cast("B"))
        else:
            layout.extend((0, 0, rank))
            store(w, (rows, cols))
        if adapter is not None:
            store(adapter.lora_a, (rank, cols))
            store(adapter.lora_b, (rows, rank))
            values.append(adapter.alpha / rank)

    store(model.embedding.weight, (cfg.vocab_size, d))
    for block in model.blocks:
        a, f = block.attention, block.ffn
        if (not _stock(block, DecoderBlock) or not _stock(a, GroupedQueryAttention)
                or a.config != cfg or a.head_dim != d // cfg.heads or not _stock(f, SwiGLU)):
            raise ValueError("Expected a standard dense decoder block")
        norm(block.attn_norm)
        project(a.q, d, d)
        project(a.k, kv, d)
        project(a.v, kv, d)
        project(a.out, d, d)
        norm(block.ffn_norm)
        project(f.gate, cfg.hidden, d)
        project(f.up, cfg.hidden, d)
        project(f.down, d, cfg.hidden)
    norm(model.norm)
    return layout, values, codes


class PagedKVCache:
    """Fixed page pool and immutable inference snapshot shared by numbered slots.

    Each append consumes only new IDs. Release a slot before starting a different
    sequence or replaying a shifted window. All returned logits are untracked.
    """
    def __init__(self, model: CausalLM, *, page_size: int = 16, num_pages: int | None = None,
                 max_sequences: int = 1):
        if not isinstance(model, CausalLM):
            raise TypeError("Expected a CausalLM")
        self.backend = get_backend()
        if self.backend not in ("reference", "parallel", "accelerate") or _mixed.get():
            raise ValueError("Paged inference requires a CPU backend without autocast")
        cfg = self.config = model.config
        self.page_size = _positive("page_size", page_size)
        self.max_sequences = _positive("max_sequences", max_sequences)
        if num_pages is None:
            num_pages = max_sequences * self.pages_for(cfg.context_length)
        self.num_pages = _positive("num_pages", num_pages)
        if max_sequences > num_pages or cfg.context_length >= 2**64:
            raise ValueError("Expected at least one page per slot and a uint64 context length")
        cells = num_pages * page_size * cfg.layers * 2 * cfg.kv_heads * (cfg.width // cfg.heads)
        _shape((cells,))
        self._layout, self._weights, self._codes = _snapshot(model, page_size, num_pages, max_sequences)
        self._state = array("Q", [0]) * (max_sequences + 2 * num_pages)
        self._pool = _native.zeros(cells)
        self._lock = RLock()

    @property
    def nbytes(self) -> int:
        """KV pool bytes, excluding page metadata and the weight snapshot."""
        return 4 * len(self._pool)

    @property
    def weight_bytes(self) -> int:
        return 4 * len(self._weights) + len(self._codes)

    def pages_for(self, length: int) -> int:
        return (length + self.page_size - 1) // self.page_size

    @property
    def free_pages(self) -> int:
        with self._lock:
            return self.num_pages - sum(self.pages_for(n) for n in self._state[:self.max_sequences])

    def _check(self, slot):
        if type(slot) is not int or not 0 <= slot < self.max_sequences:
            raise ValueError("Invalid cache slot")

    def length(self, slot: int) -> int:
        self._check(slot)
        with self._lock:
            return self._state[slot]

    def page_table(self, slot: int) -> tuple[int, ...]:
        """Physical page indices in logical token order. Does not expose other slots' data."""
        self._check(slot)
        with self._lock:
            start = self.max_sequences
            pages = [i for i in range(self.num_pages) if self._state[start + i] == slot + 1]
            return tuple(sorted(pages, key=lambda i: self._state[start + self.num_pages + i]))

    def release(self, slot: int) -> None:
        self._check(slot)
        with self._lock:
            _native.paged_release(self._state, self.max_sequences, slot)

    def append(self, chunks: Mapping[int, Iterable[int]]) -> Tensor[int, int]:
        """Return last-token logits in mapping order, shaped [sequences, vocabulary]."""
        if not isinstance(chunks, Mapping) or not chunks:
            raise ValueError("Expected a nonempty mapping of slots to new token IDs")
        cfg = self.config
        batch = [(slot, _ids(ids, cfg.vocab_size)) for slot, ids in chunks.items()]
        shape = _shape((len(batch), cfg.vocab_size))
        with self._lock:
            segments, tokens = array("Q"), array("Q")
            need = 0
            for slot, values in batch:
                self._check(slot)
                start = self._state[slot]
                end = start + len(values)
                if end > cfg.context_length:
                    raise ValueError("Cache append exceeds context length. Release and replay the visible window")
                need += self.pages_for(end) - self.pages_for(start)
                segments.extend((slot, len(values)))
                tokens.extend(values)
            if need > self.free_pages:
                raise BufferError("Insufficient free KV pages for this batch")
            _shape((len(tokens), max(cfg.width, cfg.hidden)))
            with profiler.record_function("paged forward", category="inference", backend=self.backend,
                                          sequences=len(batch), tokens=len(tokens), new_pages=need):
                logits = _native.paged_step(self.backend, self._layout, self._weights, self._codes, segments,
                                            tokens, self._state, self._pool, math.prod(shape))
            return _leaf(shape, logits)


@dataclass(frozen=True, slots=True)
class TokenEvent:
    request_id: int
    token_id: int
    finish_reason: Literal["eos", "length"] | None


@dataclass(frozen=True, slots=True)
class BatchStats:
    waiting: int
    active: int
    completed: int
    cancelled: int
    steps: int
    forwarded_tokens: int
    generated_tokens: int
    window_replays: int
    used_pages: int
    reserved_pages: int
    peak_pages: int
    peak_batch_size: int


@dataclass(slots=True)
class _Request:
    window: list[int]
    remaining: int
    temperature: float
    top_k: int
    eos_id: int | None
    rng: random.Random
    reservation: int
    slot: int = -1


class ContinuousBatcher:
    """Admit requests between ticks, sharing a bounded pool and ragged CPU forward.

    Admission reserves the maximum visible pages for each request. Physical
    pages are allocated only when written. This makes progress possible even
    when every active request grows at the same time.
    """
    def __init__(self, model: CausalLM, *, max_batch_size: int = 8, page_size: int = 16,
                 num_pages: int | None = None, max_batch_tokens: int | None = None):
        slots = _positive("max_batch_size", max_batch_size)
        if num_pages is not None:
            slots = min(slots, _positive("num_pages", num_pages))
        self.cache = PagedKVCache(model, page_size=page_size, num_pages=num_pages, max_sequences=slots)
        cfg = self.cache.config
        limit = _LIMIT // max(cfg.hidden, cfg.width)
        if max_batch_tokens is None:
            max_batch_tokens = min(limit, slots * min(64, cfg.context_length))
        self.max_batch_tokens = _positive("max_batch_tokens", max_batch_tokens)
        _shape((min(slots, max_batch_tokens), cfg.vocab_size))
        if self.max_batch_tokens > limit:
            raise ValueError(f"Batch token budget exceeds the decoder limit of {limit}")
        self._lock = RLock()
        self._free = list(reversed(range(slots)))
        self._waiting: dict[int, _Request] = {}
        self._active: dict[int, _Request] = {}
        self._turns: deque[int] = deque()
        self._next = self._reserved = self._completed = self._cancelled = 0
        self._steps = self._forwarded = self._generated = self._replays = self._peak = self._batch = 0

    @property
    def stats(self) -> BatchStats:
        with self._lock:
            return BatchStats(len(self._waiting), len(self._active), self._completed, self._cancelled, self._steps,
                              self._forwarded, self._generated, self._replays, self.cache.num_pages - self.cache.free_pages,
                              self._reserved, self._peak, self._batch)

    def __bool__(self):
        with self._lock:
            return bool(self._waiting or self._active)

    def submit(self, prompt: Iterable[int], max_new_tokens: int, *, temperature: float = 0.0,
               top_k: int | None = None, seed: int | None = None, eos_id: int | None = None) -> int:
        """Enqueue a nonempty prompt and return a unique request ID for this batcher."""
        cfg = self.cache.config
        steps = _positive("max_new_tokens", max_new_tokens)
        window = _ids(prompt, cfg.vocab_size)[-cfg.context_length:]
        pages = self.cache.pages_for(min(cfg.context_length, len(window) + steps - 1))
        if pages > self.cache.num_pages:
            raise BufferError(f"Request needs up to {pages} KV pages, pool has {self.cache.num_pages}")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Expected a finite nonnegative temperature")
        k = cfg.vocab_size if top_k is None else _positive("top_k", top_k)
        if k > cfg.vocab_size or (eos_id is not None and (type(eos_id) is not int or not 0 <= eos_id < cfg.vocab_size)):
            raise ValueError("Invalid top_k or EOS token")
        req = _Request(window, steps, temperature, k, eos_id, random.Random(seed), pages)
        with self._lock:
            key = self._next
            self._next += 1
            self._waiting[key] = req
            return key

    def _admit(self):
        while self._waiting and self._free:
            key = next(iter(self._waiting))
            req = self._waiting[key]
            if self._reserved + req.reservation > self.cache.num_pages:
                break
            req.slot = self._free.pop()
            self._reserved += req.reservation
            self._active[key] = self._waiting.pop(key)
            self._turns.append(key)

    def _release(self, key):
        req = self._active.pop(key)
        self.cache.release(req.slot)
        self._free.append(req.slot)
        self._reserved -= req.reservation
        self._turns.remove(key)

    def cancel(self, request_id: int) -> bool:
        """Cancel queued or active work. Return False for an unknown or finished request."""
        with self._lock:
            if request_id in self._active:
                self._release(request_id)
            elif request_id in self._waiting:
                del self._waiting[request_id]
            else:
                return False
            self._cancelled += 1
            return True

    def step(self) -> list[TokenEvent]:
        """Run at most one native batch. A partial prefill can return no tokens."""
        with self._lock:
            if not self._active and not self._waiting:
                return []
            with profiler.record_function("continuous batch", category="inference") as trace:
                return self._tick(trace)

    def _tick(self, trace):
        self._admit()
        budget = self.max_batch_tokens
        count = min(len(self._turns), budget)
        keys = list(islice(self._turns, count))
        chunks = {}
        ready = []
        replays = 0
        for i, key in enumerate(keys):
            req = self._active[key]
            start = self.cache.length(req.slot)
            if start == self.cache.config.context_length:
                # Sliding changes RoPE positions and earlier hidden states.
                self.cache.release(req.slot)
                start = 0
                replays += 1
            # Reserve at least one row for every other selected request.
            stop = min(len(req.window), start + budget - (count - i - 1))
            chunks[req.slot] = req.window[start:stop]
            budget -= stop - start
            if stop == len(req.window):
                ready.append((i, key))
        scores = self.cache.append(chunks)._read()
        self._turns.rotate(-count if count < len(self._turns) else -1)
        self._steps += 1
        self._forwarded += self.max_batch_tokens - budget
        self._replays += replays
        used = self.cache.num_pages - self.cache.free_pages
        self._peak = max(self._peak, used)
        if trace is not None:
            trace.update(sequences=count, waiting=len(self._waiting), generated=len(ready),
                         forwarded=self.max_batch_tokens - budget, replays=replays, pages=used,
                         reserved=self._reserved, pool_bytes=self.cache.nbytes)
        self._batch = max(self._batch, count)
        events = []
        vocab = self.cache.config.vocab_size
        for i, key in ready:
            req = self._active[key]
            choice = _sample_token(scores[i * vocab:(i + 1) * vocab], req.temperature, req.top_k, req.rng)
            req.remaining -= 1
            self._generated += 1
            reason = "eos" if choice == req.eos_id else "length" if req.remaining == 0 else None
            if reason is not None:
                self._release(key)
                self._completed += 1
            else:
                req.window.append(choice)
                if len(req.window) > self.cache.config.context_length:
                    del req.window[0]
            events.append(TokenEvent(key, choice, reason))
        return events


def generate_batch(model, prompts, max_new_tokens, *, max_batch_size=8, page_size=16,
                   num_pages=None, max_batch_tokens=None, **sampling):
    outputs = [_ids(prompt, model.config.vocab_size) for prompt in prompts]
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("Expected a nonnegative generation length")
    if not outputs or not max_new_tokens:
        return outputs
    slots = min(_positive("max_batch_size", max_batch_size), len(outputs))
    _positive("page_size", page_size)
    if num_pages is None:
        # For a known workload the largest concurrent reservations suffice.
        sizes = (min(model.config.context_length, len(p) + max_new_tokens - 1) for p in outputs)
        num_pages = sum((n + page_size - 1) // page_size for n in nlargest(slots, sizes))
    engine = ContinuousBatcher(model, max_batch_size=slots, page_size=page_size,
                               num_pages=num_pages, max_batch_tokens=max_batch_tokens)
    for prompt in outputs:
        engine.submit(prompt, max_new_tokens, **sampling)
    while engine:
        for event in engine.step():
            outputs[event.request_id].append(event.token_id)
    return outputs
