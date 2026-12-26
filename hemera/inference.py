"""Continuous batching over slot-based decoder state on CPU and GPU."""
from array import array
from collections import Counter, deque
from heapq import nlargest
from itertools import islice
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import operator
import random
from threading import RLock
from typing import Literal, Protocol, Self

from .parallel import ParallelLM, MeshState
from ._prefix import History, PagePlan
from ._memory import pages_for, kv_bits
from .devices import CPU, Device, _WEBGPU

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


@dataclass(frozen=True, slots=True)
class DecodeChunk:
    tokens: list[int]
    ready: bool
    replay: bool = False


class DecodeState(Protocol):
    """Exclusive state for a batcher. Capacity units are defined by the model.

    chunk selects up to budget new IDs. append returns one row per slot in
    insertion order. advance chooses which inputs survive a generation step.
    """
    max_sequences: int
    vocab_size: int
    token_limit: int
    capacity: int
    device: Device

    @property
    def used_units(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def weight_bytes(self) -> int: ...
    @property
    def transfers(self) -> dict[str, int]: ...
    def reservation(self, prompt_length: int, steps: int) -> int: ...
    def prepare(self, prompt: list[int]) -> list[int]: ...
    def chunk(self, slot: int, window: list[int], budget: int) -> DecodeChunk: ...
    def advance(self, window: list[int], token: int) -> list[int]: ...
    def append(self, chunks: Mapping[int, Iterable[int]]) -> Tensor[int, int]: ...
    def release(self, slot: int) -> None: ...
    def close(self) -> None: ...


def _placement(device):
    backend = get_backend()
    if device is None and backend in _WEBGPU:
        from .webgpu import _index
        device = Device(backend, _index.get())
    if device is None:
        device = "metal" if backend == "metal" else "cpu"
    target = Device(device)
    if target != CPU:
        return target, str(target)
    return CPU, backend if backend in ("reference", "parallel", "accelerate") else "reference"


class PagedKVCache:
    """Fixed page pool and immutable inference snapshot shared by numbered slots.

    Each append consumes only new IDs. Release a slot before starting a different
    sequence or replaying a shifted window. All returned logits are untracked.
    """
    def __init__(
        self,
        model: CausalLM | ParallelLM,
        *,
        page_size: int = 16,
        num_pages: int | None = None,
        max_sequences: int = 1,
        device: str | None = None,
        share_prefix: bool = False,
        kv_dtype: Literal["float32", "float16", "int4", "int8"] | None = None,
    ):
        if not isinstance(model, (CausalLM,ParallelLM)):
            raise TypeError("Expected a CausalLM")
        if _mixed.get():
            raise ValueError("Paged inference requires autocast to be disabled")
        parallel = isinstance(model,ParallelLM)
        self._mesh: MeshState | None = None
        self.eos_ids = model.eos_ids if parallel else ()
        if kv_dtype is None:
            kv_dtype = model.kv_dtype if parallel else "float32"
        if parallel:
            if device is not None:
                raise ValueError("Choose devices on the model mesh")
            self.device = model.mesh.devices[0]
            self.backend = "mesh["+",".join(model.mesh.devices)+"]"
        else:
            self.device, self.backend = _placement(device)
        self.window = (model.sliding_window or 0) if parallel else 0
        if type(share_prefix) is not bool or kv_dtype not in ("float32", "float16", "int8", "int4"):
            raise ValueError("Expected boolean share_prefix and a supported KV dtype")
        if kv_bits(kv_dtype) and (not parallel or "metal" in model.mesh.devices):
            raise ValueError("Compressed KV requires a CPU or WebGPU ParallelLM")
        if kv_dtype == "float16" and (CPU in model.mesh.devices if parallel else self.device == CPU):
            raise ValueError("FP16 KV storage requires a GPU")
        if not parallel and self.device != CPU and not (type(model) is CausalLM or
                                      (type(model) is QuantizedLM and model.format in ("int4", "int8"))):
            raise ValueError("GPU paging supports dense FP32, INT4 and INT8 models without adapters")
        self.kv_dtype = kv_dtype
        self.share_prefix = share_prefix
        self._mapped = parallel or share_prefix or self.device != CPU
        self._live: dict[int, History] = {}
        self._refs: Counter[int] = Counter()
        self._reused = self._copies = self._peak_shared = self.last_forwarded = 0
        cfg = self.config = model.config
        self.vocab_size = cfg.vocab_size
        self.token_limit = _LIMIT // max(cfg.hidden, cfg.width)
        if parallel:
            self.token_limit = min(self.token_limit,_LIMIT//max(p.width for p in model.partitions))
        self.page_size = _positive("page_size", page_size)
        self.max_sequences = _positive("max_sequences", max_sequences)
        if num_pages is None:
            num_pages = max_sequences * self.pages_for(cfg.context_length)
            if parallel:
                # Bound the default reservation for long-context HF checkpoints.
                # Explicit sizes are checked against each rank's local pool.
                budget = max(max_sequences,self.pages_for(1024))
                if model.memory.budget_bytes is not None:
                    budget = max(max_sequences, model.memory.reserved_tokens // page_size)
                if self.window:
                    window_pages = max_sequences * pages_for(cfg.context_length, page_size, self.window)
                    budget = (
                        min(budget, window_pages) if model.memory.budget_bytes is not None else window_pages
                    )
                num_pages = min(num_pages,budget)
        self.num_pages = _positive("num_pages", num_pages)
        if max_sequences > num_pages or cfg.context_length >= 2**64:
            raise ValueError("Expected at least one page per slot and a uint64 context length")
        self._closed = False
        self._lock = RLock()
        self.capacity = num_pages
        self._gpu = None
        if parallel:
            self._state = array("Q")
            self._mesh = MeshState(model, num_pages, page_size, kv_dtype)
            self._nbytes = self._mesh.nbytes
            self._weight_bytes = model.weight_bytes
            return
        cells = num_pages * page_size * cfg.layers * 2 * cfg.kv_heads * (cfg.width // cfg.heads)
        _shape((cells,))
        self._nbytes = (2 if kv_dtype == "float16" else 4) * cells
        self._layout, weights, self._codes = _snapshot(model, page_size, num_pages, max_sequences)
        self._weight_bytes = 4 * len(weights) + len(self._codes)
        self._state = array("Q", [0]) * (max_sequences + 2 * num_pages)
        if self.device == CPU:
            self._weights = weights
            self._pool = _native.zeros(cells)
        else:
            from ._gpu_pages import GPUDecoder
            self._gpu = GPUDecoder(cfg, self.device, self._layout, weights, self._codes, kv_dtype == "float16")
            self._codes = bytearray()

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def weight_bytes(self) -> int:
        return self._weight_bytes

    @property
    def transfers(self) -> dict[str, int]:
        """Logical payloads only. Excludes dispatch headers and driver traffic."""
        if self._mesh is not None:
            return self._mesh.transfers
        gpu = self._gpu
        return dict(model_upload_bytes=self.weight_bytes if gpu else 0,
                    input_bytes=gpu.input_bytes if gpu else 0, logit_bytes=gpu.output_bytes if gpu else 0,
                    token_id_bytes=gpu.id_bytes if gpu else 0)

    @property
    def execution_stats(self) -> dict[str, int]:
        if self._mesh is not None:
            return self._mesh.execution_stats
        gpu = self._gpu
        return dict(plan_builds=gpu.builds if gpu else 0, plan_hits=gpu.hits if gpu else 0,
                    submissions=gpu.submissions if gpu else 0)

    @property
    def prefix_stats(self) -> dict[str, int]:
        with self._lock:
            return dict(reused_tokens=self._reused, copied_pages=self._copies,
                        saved_pages=self._refs.total()-len(self._refs), peak_saved_pages=self._peak_shared)

    @property
    def page_refcounts(self) -> tuple[int, ...]:
        with self._lock:
            if self._mapped:
                return tuple(self._refs[p] for p in range(self.num_pages))
            return tuple(int(bool(owner)) for owner in self._state[self.max_sequences:self.max_sequences+self.num_pages])

    def fork(self, source: int, destination: int) -> None:
        """Branch a live prefix into an empty slot. Divergent tails detach on write."""
        self._check(source)
        self._check(destination)
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed decode state")
            if not self.share_prefix or source not in self._live or destination in self._live:
                raise ValueError("Fork requires sharing, a populated source and an empty destination")
            history = self._live[destination] = self._live[source]
            self._refs.update(history.pages)
            self._peak_shared = max(self._peak_shared, self._refs.total()-len(self._refs))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._live.clear()
            self._refs.clear()
            if self._mesh is not None:
                self._mesh.close()
            elif self._gpu is not None:
                self._gpu.close()
            else:
                del self._weights, self._pool, self._codes
            self._state = array("Q", [0]) * len(self._state)

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Closed decode state")
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def used_units(self) -> int:
        return self.num_pages - self.free_pages

    def reservation(self, prompt_length: int, steps: int) -> int:
        return pages_for(
            min(self.config.context_length, prompt_length + steps - 1), self.page_size, self.window
        )

    def prepare(self, prompt: list[int]) -> list[int]:
        return prompt[-self.config.context_length:]

    def chunk(self, slot: int, window: list[int], budget: int) -> DecodeChunk:
        start = self.length(slot)
        replay = start == self.config.context_length
        if replay:
            # Sliding changes RoPE positions and all earlier hidden states.
            self.release(slot)
            start = 0
        if self.window:
            room = pages_for(self.config.context_length, self.page_size, self.window) * self.page_size
            budget = min(budget, room - len(self._live.get(slot, History()).ids))
        return DecodeChunk(window[start:start+budget], start+budget >= len(window), replay)

    def advance(self, window: list[int], token: int) -> list[int]:
        window.append(token)
        if len(window) > self.config.context_length:
            del window[0]
        return window

    def pages_for(self, length: int) -> int:
        return (length + self.page_size - 1) // self.page_size

    @property
    def free_pages(self) -> int:
        with self._lock:
            if self._mapped:
                return self.num_pages - len(self._refs)
            return self.num_pages - sum(self.pages_for(n) for n in self._state[:self.max_sequences])

    def _check(self, slot):
        if type(slot) is not int or not 0 <= slot < self.max_sequences:
            raise ValueError("Invalid cache slot")

    def length(self, slot: int) -> int:
        self._check(slot)
        with self._lock:
            if self._mapped:
                entry = self._live.get(slot, History())
                return entry.base + len(entry.ids)
            return self._state[slot]

    def page_table(self, slot: int) -> tuple[int, ...]:
        """Physical page indices in logical token order. Does not expose other slots' data."""
        self._check(slot)
        with self._lock:
            if self._mapped:
                return self._live.get(slot, History()).pages
            start = self.max_sequences
            pages = [i for i in range(self.num_pages) if self._state[start + i] == slot + 1]
            return tuple(sorted(pages, key=lambda i: self._state[start + self.num_pages + i]))

    def release(self, slot: int) -> None:
        self._check(slot)
        with self._lock:
            if not self._mapped:
                _native.paged_release(self._state, self.max_sequences, slot)
                return
            for page in self._live.pop(slot, History()).pages:
                self._refs[page] -= 1
                if not self._refs[page]:
                    del self._refs[page]

    def append(self, chunks: Mapping[int, Iterable[int]]) -> Tensor[int, int]:
        """Return last-token logits in mapping order, shaped [sequences, vocabulary]."""
        return self._append(chunks, False)

    def _append(self, chunks, greedy):
        if not isinstance(chunks, Mapping) or not chunks:
            raise ValueError("Expected a nonempty mapping of slots to new token IDs")
        cfg = self.config
        batch = [(slot, _ids(ids, cfg.vocab_size)) for slot, ids in chunks.items()]
        shape = _shape((len(batch), 1 if greedy else cfg.vocab_size))
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed decode state")
            segments, tokens = array("Q"), array("Q")
            need = 0
            for slot, values in batch:
                self._check(slot)
                start = self.length(slot)
                end = start + len(values)
                if end > cfg.context_length:
                    raise ValueError("Cache append exceeds context length. Release and replay the visible window")
                need += self.pages_for(end) - self.pages_for(start)
                segments.extend((slot, len(values)))
                tokens.extend(values)
            if self.window:
                limit = (
                    min(self.num_pages, pages_for(cfg.context_length, self.page_size, self.window))
                    * self.page_size
                )
                if any(
                    len(self._live.get(slot, History()).ids) + len(values) > limit for slot, values in batch
                ):
                    return self._window_append(batch, greedy, limit, shape)
            if self._mapped:
                plan = PagePlan(
                    self._live, batch, self.page_size, self.num_pages, self.share_prefix, self.window
                )
                # Parallel GPU prefill checks each bounded tile independently.
                if self._mesh is None or not self._mesh.has_gpu:
                    _shape((len(plan.tokens), max(cfg.width, cfg.hidden)))
                with profiler.record_function("paged forward", category="inference", backend=self.backend,
                                              sequences=len(batch), tokens=len(plan.tokens), reused=plan.reused,
                                              copies=len(plan.copies), unique_sequences=len(plan.spans)):
                    if self._mesh is not None:
                        rows = self._mesh.forward(plan, greedy)
                    elif self._gpu is None:
                        rows = self._mapped_cpu(plan)
                    else:
                        rows = self._gpu.forward(plan, greedy)._read()
                    cols = shape[1]
                    out = array("f")
                    for row in plan.last:
                        out.extend(rows[row*cols:(row+1)*cols])
                    result = _leaf(shape, out)
                    self._live, self._refs = plan.live, plan.refs
                    self._reused += plan.reused
                    self._copies += len(plan.copies)
                    self._peak_shared = max(self._peak_shared, self._refs.total()-len(self._refs))
                    self.last_forwarded = len(plan.tokens)
                    return result
            if need > self.free_pages:
                raise BufferError("Insufficient free KV pages for this batch")
            _shape((len(tokens), max(cfg.width, cfg.hidden)))
            with profiler.record_function("paged forward", category="inference", backend=self.backend,
                                          sequences=len(batch), tokens=len(tokens), new_pages=need):
                logits = _native.paged_step(self.backend, self._layout, self._weights, self._codes, segments,
                                            tokens, self._state, self._pool, math.prod(shape))
            self.last_forwarded = len(tokens)
            return _leaf(shape, logits)

    def _window_append(self, batch, greedy, limit, shape):
        # A large direct append can circle the pool several times. The normal
        # scheduler already chunks at page boundaries and needs no backup.
        assert self._mesh is not None
        old = self._live, self._refs, self._reused, self._copies, self._peak_shared, self.last_forwarded
        pages = {p for slot, _ in batch for p in self._live.get(slot, History()).pages}
        saved = self._mesh.backup_pages(pages)
        out = array("f")
        forwarded = 0
        try:
            for slot, ids in batch:
                offset = 0
                while offset < len(ids):
                    room = limit - len(self._live.get(slot, History()).ids)
                    if room <= 0:
                        raise BufferError("Insufficient pages for sliding attention")
                    row = self._append({slot: ids[offset : offset + room]}, greedy)
                    offset += room
                    forwarded += self.last_forwarded
                    if offset >= len(ids):
                        out.extend(row._read())
            self.last_forwarded = forwarded
            return _leaf(shape, out)
        except BaseException:
            self._live, self._refs, self._reused, self._copies, self._peak_shared, self.last_forwarded = old
            self._mesh.restore_pages(saved)
            raise

    def _mapped_cpu(self, plan):
        cfg = self.config
        stride = 2 * cfg.kv_heads * (cfg.width // cfg.heads)
        for src, dst, rows in plan.copies:
            for layer in range(cfg.layers):
                base = layer * self.page_size * self.num_pages
                a, b = (base+src)*stride, (base+dst)*stride
                self._pool[b:b+rows*stride] = self._pool[a:a+rows*stride]
        return _native.paged_step(self.backend, self._layout, self._weights, self._codes, plan.requests(),
                                  plan.tokens, array("Q"), self._pool, len(plan.spans)*cfg.vocab_size)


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
    """Admit requests between ticks, sharing a bounded pool and decoder.

    Admission reserves each request's maximum state usage. The default
    decoder allocates physical pages only when written. Custom state uses
    the same counters in its own units.
    """
    def __init__(
        self,
        model: CausalLM | ParallelLM,
        *,
        max_batch_size: int = 8,
        page_size: int = 16,
        num_pages: int | None = None,
        max_batch_tokens: int | None = None,
        device: str | None = None,
        share_prefix: bool = True,
        kv_dtype: Literal["float32", "float16", "int4", "int8"] | None = None,
    ):
        slots = _positive("max_batch_size", max_batch_size)
        if num_pages is not None:
            slots = min(slots, _positive("num_pages", num_pages))
        cache = PagedKVCache(model, page_size=page_size, num_pages=num_pages, max_sequences=slots, device=device,
                             share_prefix=share_prefix, kv_dtype=kv_dtype)
        if max_batch_tokens is None:
            max_batch_tokens = min(cache.token_limit, slots * min(64, cache.config.context_length))
        self._setup(cache, max_batch_tokens)

    @classmethod
    def from_state(cls, state: DecodeState, *, max_batch_tokens: int | None = None) -> Self:
        """Take ownership of a fresh state. Do not share it with another batcher."""
        self = cls.__new__(cls)
        self._setup(state, max_batch_tokens)
        return self

    def _setup(self, state: DecodeState, max_batch_tokens):
        slots = _positive("max_sequences", state.max_sequences)
        _positive("capacity", state.capacity)
        limit = _positive("token_limit", state.token_limit)
        if state.used_units:
            raise ValueError("Expected an empty decode state")
        self.cache = state
        self._closed = False
        if max_batch_tokens is None:
            max_batch_tokens = min(limit, slots * 64)
        self.max_batch_tokens = _positive("max_batch_tokens", max_batch_tokens)
        _shape((min(slots, max_batch_tokens), state.vocab_size))
        if self.max_batch_tokens > limit:
            raise ValueError(f"Batch token budget exceeds the decoder limit of {limit}")
        self._lock = RLock()
        self._free = list(reversed(range(slots)))
        self._waiting: dict[int, _Request] = {}
        self._active: dict[int, _Request] = {}
        self._turns: deque[int] = deque()
        self._next = self._reserved = self._completed = self._cancelled = 0
        self._steps = self._forwarded = self._generated = self._replays = self._peak = self._batch = 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            for key in [*self._active, *self._waiting]:
                self.cancel(key)
            self.cache.close()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Closed batcher")
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def stats(self) -> BatchStats:
        with self._lock:
            return BatchStats(len(self._waiting), len(self._active), self._completed, self._cancelled, self._steps,
                              self._forwarded, self._generated, self._replays, self.cache.used_units,
                              self._reserved, self._peak, self._batch)

    def __bool__(self):
        with self._lock:
            return bool(self._waiting or self._active)

    def submit(self, prompt: Iterable[int], max_new_tokens: int, *, temperature: float = 0.0,
               top_k: int | None = None, seed: int | None = None, eos_id: int | None = None) -> int:
        """Enqueue a nonempty prompt and return a unique request ID for this batcher."""
        vocab = self.cache.vocab_size
        steps = _positive("max_new_tokens", max_new_tokens)
        ids = _ids(prompt, vocab)
        units = _positive("reservation", self.cache.reservation(len(ids), steps))
        if units > self.cache.capacity:
            raise BufferError(f"Request needs {units} units of decoder state, capacity is {self.cache.capacity}")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Expected a finite nonnegative temperature")
        k = vocab if top_k is None else _positive("top_k", top_k)
        if k > vocab or (eos_id is not None and (type(eos_id) is not int or not 0 <= eos_id < vocab)):
            raise ValueError("Invalid top_k or EOS token")
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed batcher")
            req = _Request(self.cache.prepare(ids), steps, temperature, k, eos_id, random.Random(seed), units)
            key = self._next
            self._next += 1
            self._waiting[key] = req
            return key

    def _admit(self):
        while self._waiting and self._free:
            key = next(iter(self._waiting))
            req = self._waiting[key]
            if self._reserved + req.reservation > self.cache.capacity:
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
            # Reserve at least one input row for every other selected request.
            allowance = budget - (count - i - 1)
            part = self.cache.chunk(req.slot, req.window, allowance)
            if not 1 <= len(part.tokens) <= allowance:
                raise ValueError("Invalid chunk size from decode state")
            chunks[req.slot] = part.tokens
            budget -= len(part.tokens)
            replays += int(part.replay)
            if part.ready:
                ready.append((i, key))
        cache = self.cache
        greedy = (
            isinstance(cache, PagedKVCache)
            and (cache._gpu is not None or (cache._mesh is not None and cache._mesh.decoder is not None))
            and all(self._active[key].temperature == 0 for _, key in ready)
        )
        output = cache._append(chunks, True) if greedy and isinstance(cache, PagedKVCache) else cache.append(chunks)
        forwarded = cache.last_forwarded if isinstance(cache, PagedKVCache) else self.max_batch_tokens - budget
        if output.shape != (count, 1 if greedy else self.cache.vocab_size):
            raise ValueError("Expected one logit row per selected slot")
        scores = output._read()
        self._turns.rotate(-count if count < len(self._turns) else -1)
        self._steps += 1
        self._forwarded += forwarded
        self._replays += replays
        used = self.cache.used_units
        self._peak = max(self._peak, used)
        if trace is not None:
            trace.update(sequences=count, waiting=len(self._waiting), generated=len(ready),
                         forwarded=forwarded, replays=replays, pages=used,
                         reserved=self._reserved, pool_bytes=self.cache.nbytes)
        self._batch = max(self._batch, count)
        events = []
        vocab = self.cache.vocab_size
        for i, key in ready:
            req = self._active[key]
            choice = int(scores[i]) if greedy else _sample_token(
                scores[i * vocab:(i + 1) * vocab], req.temperature, req.top_k, req.rng)
            req.remaining -= 1
            self._generated += 1
            stop = choice == req.eos_id or (req.eos_id is None and isinstance(cache,PagedKVCache) and choice in cache.eos_ids)
            reason = "eos" if stop else "length" if req.remaining == 0 else None
            if reason is not None:
                self._release(key)
                self._completed += 1
            else:
                req.window = self.cache.advance(req.window, choice)
            events.append(TokenEvent(key, choice, reason))
        return events


def generate_batch(
    model,
    prompts,
    max_new_tokens,
    *,
    max_batch_size=8,
    page_size=16,
    num_pages=None,
    max_batch_tokens=None,
    device=None,
    share_prefix=True,
    kv_dtype: Literal["float32", "float16", "int4", "int8"] | None = None,
    **sampling,
):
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
        window = getattr(model, "sliding_window", None)
        num_pages = sum(pages_for(n, page_size, window) for n in nlargest(slots, sizes))
    with ContinuousBatcher(model, max_batch_size=slots, page_size=page_size, device=device,
                           num_pages=num_pages, max_batch_tokens=max_batch_tokens,
                           share_prefix=share_prefix, kv_dtype=kv_dtype) as engine:
        for prompt in outputs:
            engine.submit(prompt, max_new_tokens, **sampling)
        while engine:
            for event in engine.step():
                outputs[event.request_id].append(event.token_id)
    return outputs
