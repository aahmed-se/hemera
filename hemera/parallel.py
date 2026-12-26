"""Tensor-parallel decoder snapshots and execution over a one-dimensional mesh."""

from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from typing import Any, Literal
from threading import RLock
from weakref import finalize

from . import _native, profiler, nn
from .devices import CPU, METAL, upload
from ._gpu_pages import Projection, _MAX_MASK_ENTRIES
from .mesh import DeviceMesh, _collect, bounds
from .quantization import QuantizedWeight
from .tensor import _leaf, _shape, _LIMIT
from .weights import MappedWeight
from ._memory import head_bytes, kv_bits, kv_cost, pages_for, plan_memory
from .gguf import GGUFTensor, _PackedRows, _TYPES
from ._gguf_gpu import VocabPlan, packed_projection


@dataclass(frozen=True)
class DecoderSpec:
    vocab_size: int
    context_length: int
    width: int
    layers: int
    heads: int
    kv_heads: int
    hidden: int
    rope_base: int
    tie_embeddings: bool
    head_dim: int
    eps: float
    qk_norm: bool = False
    split_half: bool = False


@dataclass(frozen=True)
class Partition:
    device: str
    head_dim: int
    heads: int
    kv_heads: int
    hidden: int
    rope_base: int
    kv_start: int
    hidden_start: int

    @property
    def width(self):
        return self.heads * self.head_dim

    @property
    def kv(self):
        return self.kv_heads * self.head_dim


def _interleave(values, head, cols):
    out = values[:0]
    for base in range(0, len(values), head * cols):
        for pair in range(head // 2):
            for i in (pair, pair + head // 2):
                start = base + i * cols
                out.extend(values[start : start + cols])
    return out


def _read(w, rows=None, cols=None):
    if isinstance(w, (MappedWeight, GGUFTensor)):
        start, stop = (0, None) if rows is None else rows
        left, right = (0, None) if cols is None else cols
        return w.read(start, stop, left, right)._read()
    raw = w._read()
    if rows is None and cols is None:
        return raw[:]
    n, d = w.shape
    a, b = rows or (0, n)
    if cols is None:
        return raw[a * d : b * d]
    start, stop = cols
    values = array("f")
    for i in range(a, b):
        values.extend(raw[i * d + start : i * d + stop])
    return values


def _packed_slice(w, rows, cols):
    """Keep original codes. Split a group into equal-scale subgroups at an unaligned cut."""
    n, k = w.shape
    a, b = rows or (0, n)
    lo, hi = cols or (0, k)
    block = math.gcd(w.block_size, lo)
    kind = 1 if w.format == "int8" else 2
    codes = bytearray()
    scales = array("f")
    groups = (k + w.block_size - 1) // w.block_size
    scale = w.scales
    data = w.codes
    for r in range(a, b):
        if block == w.block_size:
            scales.extend(
                array("f", scale[r * groups + lo // block : r * groups + (hi + block - 1) // block])
            )
        else:
            scales.extend(scale[r * groups + j // w.block_size] for j in range(lo, hi, block))
        start, stop = r * k + lo, r * k + hi
        if kind == 1:
            codes.extend(data[start:stop])
        elif start % 2 == 0 and stop % 2 == 0 and (hi - lo) % 2 == 0:
            codes.extend(data[start // 2 : stop // 2])
        else:
            for j in range(start, stop):
                value = (data[j // 2] >> (4 * (j % 2))) & 15
                if ((r - a) * (hi - lo) + j - start) % 2:
                    codes[-1] |= value << 4
                else:
                    codes.append(value)
    return kind, block, codes, scales


def _pack_columns(w, cols, fmt, block):
    # Quantize complete *original* groups at the boundary, then discard
    # neighbouring codes. An arbitrary partition cannot change the scales.
    lo, hi = cols
    start = lo // block * block
    stop = min(w.shape[1], ((hi + block - 1) // block) * block)
    width = stop - start
    count = _LIMIT // width
    if not count:
        raise ValueError("A quantization group is larger than a native block")
    if count > 1:
        count -= count % 2
    packed = bytearray()
    scales = array("f")
    kind = 1 if fmt == "int8" else 2
    local = block
    for row in range(0, w.shape[0], count):
        last = min(row + count, w.shape[0])
        data = _read(w, (row, last), (start, stop))
        codes, gains = _native.quantize(last - row, width, kind - 1, block, data)
        part = QuantizedWeight((last - row, width), fmt, block, bytes(codes), gains)
        _, local, chunk, values = _packed_slice(part, None, (lo - start, hi - start))
        if kind == 2 and (row * (hi - lo)) % 2:
            for j in range((last - row) * (hi - lo)):
                code = (chunk[j // 2] >> (4 * (j % 2))) & 15
                if j % 2:
                    packed.append(code)
                else:
                    packed[-1] |= code << 4
        else:
            packed.extend(chunk)
        scales.extend(values)
    return kind, local, packed, scales


def _mapped_projection(rank, w, rows, cols, rotate):
    """Write bounded row chunks directly into a mapped WebGPU destination."""
    from .webgpu import GPUTensor, _get_engine

    a, b = rows or (0, w.shape[0])
    lo, hi = cols or (0, w.shape[1])
    n, width = b - a, hi - lo
    kind = skip = 0
    stride = width * 4
    if rank.format == "gguf" and isinstance(w, GGUFTensor) and w.quantized:
        _, tile, size = _TYPES[w.kind]
        kind, skip = 100 + w.kind, lo % tile
        stride = (skip + width + tile - 1) // tile * size
    unit = math.lcm(rank.part.head_dim if rotate else 1, 8 // math.gcd(stride, 8))
    step = rank.staging_bytes // (unit * stride) * unit
    if step == 0:
        if n * stride > rank.staging_bytes:
            raise BufferError(f"Staging needs at least {min(n, unit) * stride} bytes for aligned rows")
        step = n
    size = (n * stride + 3) // 4 * 4
    shape = _shape((size // 4,) if kind else (n, width))
    engine = _get_engine(rank.device.backend, rank.device.adapter_index)
    usage = engine.usage
    with engine.lock:
        buf = engine.device.create_buffer(
            size=size, mapped_at_creation=True, usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST
        )
        try:
            for start in range(a, b, step):
                stop = min(b, start + step)
                if kind:
                    data = w._packed((start, stop), cols).codes
                    _native.gguf_validate(w.kind, skip, width, stop - start, data)
                else:
                    data = _read(w, (start, stop), cols)
                if rotate:
                    data = _interleave(data, rank.part.head_dim, stride if kind else width)
                buf.write_mapped(memoryview(data).cast("B"), (start - a) * stride)
                rank.max_upload = max(rank.max_upload, (stop - start) * stride)
                del data
            buf.unmap()
        except BaseException:
            buf.destroy()
            raise
    weight = GPUTensor._owned(engine, buf, shape, False)
    rank.owned.append(weight)
    rank.nbytes += n * stride
    return Projection(weight, None, kind, skip, n, width)


class _Stage:
    """One set of rank-local projections for attention or the feed-forward branch."""

    def __init__(self, rank, weights, offset, ffn, device):
        self.device = device
        c, p = rank.spec, rank.part
        self.ffn = ffn
        self.desc = array("Q")
        self.data = array("f")
        self.codes = bytearray()
        self.projections = []
        self.gains = []
        kv = (p.kv_start * p.head_dim, p.kv_start * p.head_dim + p.kv)
        group = c.heads // c.kv_heads
        q = (group * kv[0], group * kv[1])
        ff = (p.hidden_start, p.hidden_start + p.hidden)

        def project(name, rows=None, cols=None, rope=False):
            w = weights[offset + name + ".weight"]
            m = rows[1] - rows[0] if rows else w.shape[0]
            k = cols[1] - cols[0] if cols else w.shape[1]
            _shape((m, k))
            if (
                device.backend == "webgpu"
                and isinstance(w, (MappedWeight, GGUFTensor))
                and rank.format in ("gguf", "float32")
            ):
                self.projections.append(_mapped_projection(rank, w, rows, cols, rope and c.split_half))
                return
            if rank.format == "gguf" and isinstance(w, GGUFTensor) and w.quantized:
                packed = w._packed(rows, cols)
                codes = packed.codes
                if rope and c.split_half:
                    codes = _interleave(codes, p.head_dim, packed.stride)
                if device == CPU:
                    self.desc.extend((100 + packed.kind, packed.skip, 0))
                    self.codes.extend(codes)
                else:
                    self.projections.append(packed_projection(rank.put, packed, m, codes))
                rank.nbytes += len(codes)
                return
            if isinstance(w, QuantizedWeight):
                kind, block, codes, data = _packed_slice(w, rows, cols)
            elif (
                cols
                and rank.format in ("int4", "int8")
                and (cols[0] % rank.block_size or (cols[1] != w.shape[1] and cols[1] % rank.block_size))
            ):
                kind, block, codes, data = _pack_columns(w, cols, rank.format, rank.block_size)
            else:
                data = _read(w, rows, cols)
                if rope and c.split_half:
                    data = _interleave(data, p.head_dim, k)
                kind, block, codes = 0, 0, b""
                if rank.format in ("int4", "int8"):
                    kind = 1 if rank.format == "int8" else 2
                    block = rank.block_size
                    codes, scales = _native.quantize(m, k, kind - 1, block, data)
                    data = array("f", scales)
            if device == CPU:
                self.desc.extend((kind, block, 0))
                self.data.extend(data)
                self.codes.extend(codes)
            else:
                if kind:
                    packed = array("f", codes + bytes(-len(codes) % 4))
                    weight = rank.put((len(packed),), packed)
                    scale = rank.put((m, (k + block - 1) // block), data)
                else:
                    weight = rank.put((m, k), data)
                    scale = None
                self.projections.append(Projection(weight, scale, kind, block, m, k))
            rank.nbytes += 4 * len(data) + len(codes)

        if ffn:
            project("mlp.gate_proj", ff)
            project("mlp.up_proj", ff)
            project("mlp.down_proj", cols=ff)
        else:
            project("self_attn.q_proj", q, rope=True)
            project("self_attn.k_proj", kv, rope=True)
            project("self_attn.v_proj", kv)
            if c.qk_norm:
                for name in ("q_norm", "k_norm"):
                    gain = _read(weights[offset + "self_attn." + name + ".weight"])
                    if c.split_half:
                        gain = _interleave(gain, p.head_dim, 1)
                    if device == CPU:
                        self.data.extend(gain)
                    else:
                        self.gains.append(rank.put((p.head_dim,), gain))
                    rank.nbytes += 4 * len(gain)
            project("self_attn.o_proj", cols=q)


class _Rank:
    def __init__(self, model, part, weights, first, last):
        self.device, self.part, self.spec = part.device, part, model.config
        self.format, self.block_size = model.format, model.block_size
        self.staging_bytes = model.memory.staging_bytes
        self.max_upload = 0
        self.cpu_layers = model.cpu_layers
        if self.cpu_layers == self.spec.layers:
            self.device = CPU
        self.nbytes = 0
        self.owned = []
        self.layers = []
        self.vocab: list[tuple[int, int, Any, Any]] = []
        self.resident = len(model.mesh) == 1 and self.device.backend == "webgpu" and not self.cpu_layers
        cfg = model.config
        for i in range(cfg.layers):
            prefix = f"model.layers.{i}."
            device = CPU if i < self.cpu_layers else self.device
            self.layers.append(tuple(_Stage(self, weights, prefix, ffn, device) for ffn in (False, True)))

        # Each embedding/head chunk is independently addressable. No complete
        # vocabulary matrix is passed to a native kernel or an adapter.
        def vocab_rows(name, start, stop):
            w = weights[name]
            if (
                self.device.backend == "webgpu"
                and isinstance(w, (MappedWeight, GGUFTensor))
                and (
                    self.resident
                    or name == "lm_head.weight"
                    or (self.format == "gguf" and isinstance(w, GGUFTensor) and w.quantized)
                )
            ):
                projected = _mapped_projection(self, w, (start, stop), None, False)
                return projected if projected.kind else projected.weight
            if self.format == "gguf" and isinstance(w, GGUFTensor) and w.quantized:
                packed = w._packed((start, stop))
                self.nbytes += len(packed.codes)
                if self.device != CPU:
                    return packed_projection(self.put, packed, stop - start, packed.codes)
                return packed
            values = _read(w, (start, stop))
            self.nbytes += 4 * len(values)
            return values

        # Bound transient graph expressions for large output heads on Metal.
        # WebGPU fuses unpacking into the dot and can use the maximum tile.
        limit = 2**21 if self.format == "gguf" and self.device == METAL else _LIMIT
        step = max(1, limit // cfg.width)
        for a in range(first, last, step):
            b = min(a + step, last)
            emb = vocab_rows("model.embed_tokens.weight", a, b)
            head = emb if cfg.tie_embeddings else vocab_rows("lm_head.weight", a, b)
            dest = head
            if self.device != CPU and isinstance(head, array):
                dest = self.put((b - a, cfg.width), head)
            if self.resident and isinstance(emb, array):
                emb = dest if cfg.tie_embeddings else self.put((b - a, cfg.width), emb)
            self.vocab.append((a, b, emb, dest))

        # The first partition owns the shared outer gains for this device.
        if self.resident and first == 0:
            self.norms = [
                (self.put((cfg.width,), attn), self.put((cfg.width,), ffn)) for attn, ffn in model._norms
            ]
            self.final = self.put((cfg.width,), model._final)

    def put(self, shape, data):
        buf = upload(_leaf(_shape(shape), data), self.device)
        self.owned.append(buf)
        return buf

    def close(self):
        for b in self.owned:
            b.close()
        self.owned.clear()
        self.layers.clear()
        self.vocab.clear()


def _partition(c, mesh, partitions=None):
    if len(mesh) > c.kv_heads or c.hidden < len(mesh) or c.vocab_size < len(mesh):
        raise ValueError("Each rank requires a KV head, a feed-forward channel and a vocabulary row")
    # If a matrix is too large, subdivide a physical rank into successive
    # local head groups. All groups contribute to the same two reductions.
    if partitions is not None and (
        type(partitions) is not int or not len(mesh) <= partitions <= min(c.kv_heads, c.vocab_size, c.hidden)
    ):
        raise ValueError(
            "Partition count must cover the mesh and fit the KV heads, vocabulary and hidden size"
        )
    count = len(mesh) if partitions is None else partitions
    while count <= c.kv_heads:
        units = (c.kv_heads + count - 1) // count
        hidden = (c.hidden * units + c.kv_heads - 1) // c.kv_heads
        if max(hidden, units * (c.heads // c.kv_heads) * c.head_dim) * c.width <= _LIMIT:
            break
        if partitions is not None:
            raise ValueError("Requested partition count is too small for the native matrix limit")
        count += 1
    if count > c.kv_heads or count > c.vocab_size:
        raise ValueError("Even a single KV group exceeds the native matrix limit")
    for i in range(count):
        lo, hi = bounds(c.kv_heads, count, i)
        a, b = lo * c.hidden // c.kv_heads, hi * c.hidden // c.kv_heads
        if b <= a:
            raise ValueError("Too few feed-forward features for this mesh")
        yield Partition(
            mesh.devices[i % len(mesh)],
            c.head_dim,
            (hi - lo) * c.heads // c.kv_heads,
            hi - lo,
            b - a,
            c.rope_base,
            lo,
            a,
        )


class ParallelLM:
    """Frozen sharded weights. Independent caches own their own KV state."""

    def __init__(
        self,
        cfg,
        weights,
        mesh,
        dtype,
        block_size,
        kv_dtype,
        tokenizer=None,
        eos_ids=(),
        *,
        partitions=None,
        memory_budget: int | str | None = None,
        offload: int | Literal["auto"] = 0,
        reserve_tokens: int | None = None,
        staging_bytes: int | str = 4 << 20,
        sliding_window: int | None = None,
        _inspect=False,
    ):
        if not isinstance(mesh, DeviceMesh):
            raise TypeError("Expected DeviceMesh")
        if dtype == "gguf" and not isinstance(weights.get("model.embed_tokens.weight"), GGUFTensor):
            raise ValueError("Packed gguf execution requires GGUF weights")
        if dtype not in ("float32", "int4", "int8", "gguf") or kv_dtype not in (
            "float16",
            "float32",
            "int4",
            "int8",
        ):
            raise ValueError(
                "Expected gguf, float32, int4 or int8 weights and float32, float16, int4 or int8 KV"
            )
        if kv_dtype == "float16" and CPU in mesh.devices:
            raise ValueError("FP16 KV storage requires an all-GPU mesh")
        if type(block_size) is not int or not 1 <= block_size <= _LIMIT:
            raise ValueError("Invalid quantization block size")
        self.config, self.mesh, self.format = cfg, mesh, str(dtype)
        self.block_size = block_size
        if sliding_window is not None and (
            type(sliding_window) is not int or not 1 <= sliding_window <= cfg.context_length
        ):
            raise ValueError("sliding_window must be within the model context")
        if kv_bits(kv_dtype) and METAL in mesh.devices:
            raise ValueError("Compressed KV requires CPU or WebGPU")
        self.kv_dtype: Literal["float16", "float32", "int8", "int4"] = kv_dtype
        self.sliding_window = sliding_window
        self.tokenizer, self.eos_ids = tokenizer, tuple(eos_ids)
        self._closed = False
        self._lock = RLock()
        self.partitions = tuple(_partition(cfg, mesh, partitions))
        self._ranks = []
        self.cpu_layers = 0
        self._active_kv = self._device_kv = 0
        self.memory = plan_memory(self, weights, memory_budget, offload, reserve_tokens, staging_bytes)
        if _inspect:
            self._closed = True
            return
        self._norms = [
            (
                _read(weights[f"model.layers.{i}.input_layernorm.weight"]),
                _read(weights[f"model.layers.{i}.post_attention_layernorm.weight"]),
            )
            for i in range(cfg.layers)
        ]
        self._final = _read(weights["model.norm.weight"])
        try:
            for i, part in enumerate(self.partitions):
                self._ranks.append(
                    _Rank(self, part, weights, *bounds(cfg.vocab_size, len(self.partitions), i))
                )
        except BaseException:
            self.close()
            raise
        self.weight_bytes = sum(rank.nbytes for rank in self._ranks) + 4 * cfg.width * (2 * cfg.layers + 1)
        self.device_bytes = sum(b.nbytes for rank in self._ranks for b in rank.owned)
        if self.memory.budget_bytes is not None and (
            self.memory.device_weight_bytes != self.device_bytes
            or self.memory.weight_bytes != self.weight_bytes
        ):
            self.close()
            raise RuntimeError("Allocated weights disagree with the memory plan")

    def memory_summary(self):
        with self._lock:
            return dict(
                **self.memory.summary(),
                active_kv_bytes=self._active_kv,
                active_device_kv_bytes=self._device_kv,
                largest_mapped_upload=max((r.max_upload for r in self._ranks), default=0),
            )

    def cache_pages(self, tokens, page_size=16):
        """Number of pages needed for a single request, including window alignment."""
        if type(tokens) is not int or tokens < 1 or type(page_size) is not int or page_size < 1:
            raise ValueError("Expected positive token count and page size")
        return pages_for(min(tokens, self.config.context_length), page_size, self.sliding_window)

    def cache(self, **options):
        from .inference import PagedKVCache

        return PagedKVCache(self, **options)

    def logits(self, ids):
        if isinstance(ids, str):
            ids = self._encode(ids)
        ids = list(ids)
        with self.cache(page_size=4, num_pages=max(1, pages_for(len(ids), 4, self.sliding_window))) as cache:
            return cache.append({0: ids})

    def _encode(self, text):
        if self.tokenizer is None:
            raise ValueError("Pass token IDs for a model without a tokenizer")
        return self.tokenizer.encode(text)

    def stream(self, prompt, max_tokens=32, *, draft=None, draft_tokens=3, adaptive=True, **sampling):
        """Stream verified text fragments or IDs, optionally using a draft model or "lookup"."""
        if draft is not None:
            from .speculative import SpeculativeDecoder

            decoder = SpeculativeDecoder(
                self, draft, draft_tokens=draft_tokens, adaptive=adaptive, page_size=sampling.pop("page_size", 16)
            )
            yield from decoder.stream(prompt, max_tokens, **sampling)
            return
        yield from self._stream(prompt, max_tokens, **sampling)

    def _stream(self, prompt, max_tokens, **sampling):
        """Yield complete UTF-8 fragments for text or individual IDs for a token prompt."""
        import codecs
        from .inference import ContinuousBatcher

        text = isinstance(prompt, str)
        ids = self._encode(prompt) if text else list(prompt)
        if type(max_tokens) is not int or max_tokens < 0:
            raise ValueError("Expected nonnegative max_tokens")
        if not max_tokens:
            return
        count = min(self.config.context_length, len(ids) + max_tokens - 1)
        pages = max(1, pages_for(count, 16, self.sliding_window))
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        with ContinuousBatcher(self, max_batch_size=1, num_pages=pages) as batch:
            batch.submit(ids, max_tokens, **sampling)
            while batch:
                for event in batch.step():
                    i = event.token_id
                    if not text:
                        yield i
                    elif self.tokenizer is not None and i not in self.tokenizer.special_ids:
                        if part := decoder.decode(self.tokenizer.token_bytes(i)):
                            yield part
        if text and (tail := decoder.decode(b"", final=True)):
            yield tail

    def generate_batch(self, prompts, max_new_tokens, **options):
        from .inference import generate_batch

        return generate_batch(self, prompts, max_new_tokens, **options)

    def generate(self, prompt, max_new_tokens=32, *, draft=None, draft_tokens=3, adaptive=True, **options):
        """Generate from a single prompt. Pass draft="lookup" or a compatible ParallelLM to speculate."""
        if draft is not None:
            from .speculative import SpeculativeDecoder

            decoder = SpeculativeDecoder(
                self, draft, draft_tokens=draft_tokens, adaptive=adaptive, page_size=options.pop("page_size", 16)
            )
            return decoder.generate(prompt, max_new_tokens, **options)
        text = isinstance(prompt, str)
        ids = self._encode(prompt) if text else list(prompt)
        answer = self.generate_batch([ids], max_new_tokens, **options)[0]
        if text and self.tokenizer is not None:
            return self.tokenizer.decode(answer[len(ids) :], skip_special_tokens=True)
        return answer

    def close(self):
        with self._lock:
            self._closed = True
            for rank in self._ranks:
                rank.close()
            self._ranks.clear()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Closed parallel model")
        return self

    def __exit__(self, *exc):
        self.close()


def tensor_parallel(
    model,
    mesh,
    *,
    dtype=None,
    block_size=64,
    kv_dtype="float32",
    partitions=None,
    memory_budget: int | str | None = None,
    offload: int | Literal["auto"] = 0,
    reserve_tokens: int | None = None,
    sliding_window: int | None = None,
):
    """Partition an existing dense or INT4/INT8 Hemera decoder."""
    if type(model) not in (nn.CausalLM, nn.QuantizedLM) or model.config.moe is not None:
        raise ValueError("Expected a built-in dense decoder without adapters")
    c = model.config
    if isinstance(model, nn.QuantizedLM):
        if dtype is not None and dtype != model.format:
            raise ValueError("Cannot change a packed checkpoint's format")
        dtype = model.format
    spec = DecoderSpec(
        c.vocab_size,
        c.context_length,
        c.width,
        c.layers,
        c.heads,
        c.kv_heads,
        c.hidden,
        c.rope_base,
        c.tie_embeddings,
        c.width // c.heads,
        model.norm.eps,
    )
    weights = {"model.embed_tokens.weight": model.embedding.weight, "model.norm.weight": model.norm.weight}
    if model.head is not None:
        weights["lm_head.weight"] = model.head.weight
    for i, b in enumerate(model.blocks):
        if not isinstance(b.ffn, nn.SwiGLU):
            raise ValueError("Expected SwiGLU")
        base = f"model.layers.{i}."
        weights[base + "input_layernorm.weight"] = b.attn_norm.weight
        weights[base + "post_attention_layernorm.weight"] = b.ffn_norm.weight
        for key, proj in zip(
            ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down"),
            (b.attention.q, b.attention.k, b.attention.v, b.attention.out, b.ffn.gate, b.ffn.up, b.ffn.down),
            strict=True,
        ):
            if proj.bias is not None:
                raise ValueError("Projection biases are unsupported")
            weights[base + key + "_proj.weight"] = proj.weight
    return ParallelLM(
        spec,
        weights,
        mesh,
        dtype if dtype is not None else "float32",
        block_size,
        kv_dtype,
        partitions=partitions,
        memory_budget=memory_budget,
        offload=offload,
        reserve_tokens=reserve_tokens,
        sliding_window=sliding_window,
    )


class _RankState:
    def __init__(self, rank, pages, block, dtype, window):
        half = dtype == "float16"
        self.bits = kv_bits(dtype)
        self.window = window
        self.rank = rank
        c, p = rank.spec, rank.part
        self.pages, self.block, self.half = pages, block, half
        self.capacity = pages * block
        self.layout = array(
            "Q",
            [p.head_dim, c.width, p.heads, p.kv_heads, p.hidden, c.context_length, p.rope_base, pages, block],
        )
        self.vocab_plans = OrderedDict()
        self.plans = OrderedDict()
        self.hits = self.builds = self.submissions = self.input_bytes = self.partial_bytes = 0
        self.logit_bytes = 0
        self.pool: list[Any] = []
        self.nbytes = 0
        self.cpu_words = p.kv_heads * head_bytes(p.head_dim, "float32" if half else dtype) // 4
        for attention, _ in rank.layers:
            if attention.device == CPU:
                cells = self.capacity * self.cpu_words * 2
                _shape((cells,))
                self.pool.append(_native.zeros(cells))
                self.nbytes += 4 * cells
            else:
                cols = self.cpu_words if self.bits else p.kv
                shape = _shape((self.capacity, cols))
                cells = self.capacity * cols
                size = cells * (2 if half else 4)
                self.nbytes += size * 2
                if rank.device == METAL:
                    self.pool.append(
                        tuple(
                            upload(_leaf(shape, _native.zeros(cells)), rank.device, dtype=dtype)
                            for _ in range(2)
                        )
                    )
                else:
                    from .webgpu import GPUTensor, _get_engine

                    engine = _get_engine(rank.device.backend, rank.device.adapter_index)
                    usage = engine.usage.STORAGE | engine.usage.COPY_SRC | engine.usage.COPY_DST
                    with engine.lock:
                        self.pool.append(
                            tuple(
                                GPUTensor._owned(
                                    engine, engine.device.create_buffer(size=size, usage=usage), shape, half
                                )
                                for _ in range(2)
                            )
                        )

    def close(self):
        for plan in self.vocab_plans.values():
            plan.close()
        self.vocab_plans.clear()
        for plan in self.plans.values():
            plan.close()
        self.plans.clear()
        for pair in self.pool:
            if isinstance(pair, tuple):
                for buf in pair:
                    buf.close()
        self.pool.clear()

    def run(self, x, layer, ffn, plan, indices):
        rank = self.rank
        cfg = rank.spec
        stage = rank.layers[layer][ffn]
        n = len(plan.tokens)
        layout = self.layout + array("Q", [n, ffn, cfg.qk_norm])
        if stage.device == CPU:
            pool = self.pool[layer]
            if not ffn:
                stride = 2 * self.cpu_words
                for src, dst, count in plan.copies:
                    pool[dst * stride : (dst + count) * stride] = pool[src * stride : (src + count) * stride]
            return _native.mesh_part(
                layout
                + stage.desc
                + (
                    array("Q", [self.bits, self.window, *(s.base for s in plan.spans)])
                    if not ffn and (self.bits or self.window)
                    else array("Q")
                ),
                x,
                stage.data,
                stage.codes,
                array("Q") if ffn else indices,
                pool,
                cfg.eps,
                len(x),
            )
        old = 0 if ffn else len(indices[3])
        if old:
            old = min(self.capacity, 1 << (old - 1).bit_length())
            if n * (old + n) * rank.part.heads > _LIMIT:
                old = len(indices[3])
        from ._mesh_gpu import MeshMetalPlan, MeshWebPlan

        shared = rank.device == METAL and rank.format == "gguf"
        # Every plan is private to a cache and rank. Metal can reuse the
        # compiled operations while changing weights, gains and KV buffers.
        signature = tuple(p[2:] for p in stage.projections) if shared else layer
        key = signature, ffn, n, old
        executable = self.plans.pop(key, None)
        if executable is None:
            if len(self.plans) >= (16 if shared else 6 * cfg.layers):
                self.plans.popitem(last=False)[1].close()
            factory = MeshMetalPlan if rank.device == METAL else MeshWebPlan
            executable = factory(self, layout, stage, layer, old)
            self.builds += 1
        else:
            self.hits += 1
        self.plans[key] = executable
        if shared:
            assert isinstance(executable, MeshMetalPlan)
            executable.bind(stage, self.pool[layer])
        values, submits, sent = executable.execute(x, plan, indices)
        self.submissions += submits
        self.input_bytes += sent + 4 * len(x)
        self.partial_bytes += 4 * len(values)
        return values

    def packed_vocab(self, proj, batch, values, *, gather=False):
        shared = self.rank.device == METAL
        key = proj[2:] if shared else id(proj), batch, gather
        plan = self.vocab_plans.pop(key, None)
        if plan is None:
            if len(self.vocab_plans) >= (12 if shared else 2 * len(self.rank.vocab) + 4):
                self.vocab_plans.popitem(last=False)[1].close()
            plan = VocabPlan(proj, batch, gather)
            self.builds += 1
        else:
            self.hits += 1
        self.vocab_plans[key] = plan
        if shared:
            plan.bind(proj)
        result = plan.execute(values)
        self.input_bytes += len(values) * 4
        if gather:
            self.partial_bytes += len(result) * 4
        else:
            self.logit_bytes += len(result) * 4
        self.submissions += 1
        return result

    def output(self, x, batch):
        rank = self.rank
        d = rank.spec.width
        results = []
        inp = None
        try:
            for start, stop, _, weight in rank.vocab:
                n = stop - start
                _shape((batch, n))
                if isinstance(weight, Projection):
                    data = self.packed_vocab(weight, batch, x)
                elif rank.device == CPU:
                    l = self.layout[:]
                    l[4] = n
                    l.extend((batch, 2, 0))
                    codes = bytearray()
                    if isinstance(weight, _PackedRows):
                        l.extend((weight.kind, weight.skip))
                        codes = weight.codes
                        weight = array("f")
                    data = _native.mesh_part(l, x, weight, codes, array("Q"), array("f"), 1e-6, batch * n)
                else:
                    if inp is None:
                        inp = upload(_leaf((batch, d), x), rank.device)
                        self.input_bytes += len(x) * 4
                    result = inp.matmul(weight, transpose_right=True)
                    try:
                        data = result.cpu()._read()
                    finally:
                        result.close()
                    self.submissions += 1
                    self.logit_bytes += 4 * len(data)
                results.append((start, stop, data))
        finally:
            if inp is not None:
                inp.close()
        return results


def _release_kv_budget(model, total, device):
    with model._lock:
        model._active_kv -= total
        model._device_kv -= device


class MeshState:
    """Caches own the KV pools. The immutable model owns weights shared by caches."""

    def __init__(self, model, pages, block, dtype):
        self.model = model
        self.groups = []
        self.reductions = self.collective_bytes = self.gathers = 0
        with model._lock:
            if model._closed:
                raise RuntimeError("Closed parallel model")
            per_token, per_gpu = kv_cost(model, dtype)
            self.nbytes = pages * block * per_token
            self.device_kv = pages * block * per_gpu
            cpu_only = all(d == CPU for d in model.mesh.devices)
            needed = (
                model.weight_bytes + model._active_kv + self.nbytes
                if cpu_only
                else model.device_bytes + model._device_kv + self.device_kv
            )
            if model.memory.budget_bytes is not None and needed > model.memory.budget_bytes:
                raise BufferError(
                    f"Live weights and caches need {needed} bytes, budget is {model.memory.budget_bytes}"
                )
            self.ranks = [_RankState(r, pages, block, dtype, model.sliding_window or 0) for r in model._ranks]
            self.decoder = None
            if self.ranks[0].rank.resident:
                from ._mesh_gpu import ResidentWebDecoder

                self.decoder = ResidentWebDecoder(self.ranks)
            model._active_kv += self.nbytes
            model._device_kv += self.device_kv
            self._release = finalize(self, _release_kv_budget, model, self.nbytes, self.device_kv)
            self._closed = False
        n = len(model.mesh)
        self.groups = [self.ranks[i::n] for i in range(n)]
        self.pool = ThreadPoolExecutor(n, thread_name_prefix="hemera-tp") if n > 1 else None
        assert self.nbytes == sum(r.nbytes for r in self.ranks)
        self.has_gpu = any(r.rank.device != CPU for r in self.ranks)

    def close(self):
        with self.model._lock:
            if self._closed:
                return
            self._closed = True
            self._release()
        if self.decoder is not None:
            self.decoder.close()
        if self.pool is not None:
            self.pool.shutdown(wait=True)
        for rank in self.ranks:
            rank.close()

    def backup_pages(self, pages):
        """Save only committed pages at risk during a multi-step window append."""
        saved = []
        if not pages:
            return saved
        for state in self.ranks:
            for pool in state.pool:
                if isinstance(pool, array):
                    width = 2 * state.cpu_words * state.block
                    for p in pages:
                        region = slice(p * width, (p + 1) * width)
                        saved.append((pool, region, pool[region]))
                else:
                    for buf in pool:
                        if state.rank.device == METAL:
                            saved.append((buf, None, buf.cpu()._read()))
                        else:
                            width = buf.nbytes // state.pages
                            with buf._engine.lock:
                                queue = buf._engine.device.queue
                                for p in pages:
                                    data = queue.read_buffer(buf._live(), p * width, width)
                                    saved.append((buf, p * width, bytes(data)))
        return saved

    @staticmethod
    def restore_pages(saved):
        for buf, region, data in saved:
            if isinstance(buf, array):
                buf[region] = data
            elif region is None:
                buf._overwrite(data)
            else:
                with buf._engine.lock:
                    buf._engine.device.queue.write_buffer(buf._live(), region, data)

    def _sum(self, name):
        return sum(getattr(r, name) for r in self.ranks)

    @property
    def transfers(self):
        return dict(
            model_upload_bytes=self.model.device_bytes,
            input_bytes=self.decoder.input_bytes if self.decoder else self._sum("input_bytes"),
            partial_bytes=self._sum("partial_bytes"),
            logit_bytes=self.decoder.output_bytes if self.decoder else self._sum("logit_bytes"),
            token_id_bytes=self.decoder.id_bytes if self.decoder else 0,
            collective_bytes=self.collective_bytes,
        )

    @property
    def execution_stats(self):
        return dict(
            plan_hits=self.decoder.hits if self.decoder else self._sum("hits"),
            plan_builds=self.decoder.builds if self.decoder else self._sum("builds"),
            submissions=self.decoder.submissions if self.decoder else self._sum("submissions"),
            all_reduces=self.reductions,
            vocab_gathers=self.gathers,
            ranks=len(self.groups),
            partitions=len(self.ranks),
            device_reductions=self.decoder.reductions if self.decoder else 0,
            scratch_reuses=self.decoder.scratch_hits if self.decoder else 0,
            scratch_bytes=sum(b.size for b, _ in self.decoder.scratch.values()) if self.decoder else 0,
        )

    def forward(self, plan, greedy=False):
        with self.model._lock:
            if self.model._closed:
                raise RuntimeError("Closed parallel model")
            if self.decoder is not None:
                return self.decoder.forward(plan, greedy)._read()
            if greedy:
                raise ValueError("This mesh requires full logits")
            if not self.has_gpu:
                return self._tile(plan)
            values = array("f")
            limit = min(_MAX_MASK_ENTRIES, _LIMIT // self.model.config.heads)
            for tile, keep in plan.split(limit):
                logits = self._tile(tile)
                if keep:
                    values.extend(logits)
            return values

    def _tile(self, plan):
        model = self.model
        c = model.config
        batch = plan.output_rows
        _shape((batch, c.vocab_size))
        x = _native.zeros(len(plan.tokens) * c.width)
        # Gather only the requested rows, once per touched vocabulary chunk.
        pending = {}
        for j, token in enumerate(plan.tokens):
            for rank in self.ranks:
                for a, b, emb, _ in rank.rank.vocab:
                    if a <= token < b:
                        pos = (token - a) * c.width
                        if isinstance(emb, Projection):
                            _, _, requests = pending.setdefault(a, (rank, emb, []))
                            requests.append((j, token - a))
                        else:
                            row = (
                                emb.row(token - a)
                                if isinstance(emb, _PackedRows)
                                else emb[pos : pos + c.width]
                            )
                            x[j * c.width : (j + 1) * c.width] = row
                        break
                else:
                    continue
                break
            else:
                raise ValueError("Embedding index is out of bounds")
        for owner, emb, requests in pending.values():
            ids = [token for _, token in requests]
            selected = owner.packed_vocab(emb, len(ids), ids, gather=True)
            for i, (j, _) in enumerate(requests):
                x[j * c.width : (j + 1) * c.width] = selected[i * c.width : (i + 1) * c.width]
        req = plan.requests()
        indices = plan.indices() if self.has_gpu else None
        count = len(self.groups)
        for layer, norms in enumerate(model._norms):
            for ffn, norm in enumerate(norms):
                normalized = _native.mesh_norm(x, norm, c.eps)

                def run(i):
                    local = None
                    for rank in self.groups[i]:
                        meta = req if rank.rank.layers[layer][ffn].device == CPU else indices
                        partial = rank.run(normalized, layer, ffn, plan, meta)
                        if local is None:
                            local = partial
                        else:
                            _native.accumulate(local, partial)
                    return local

                # The host publishes the same summed residual to all ranks on
                # the next branch. Never sum the residual once per rank.
                elapsed_bytes = 2 * (count - 1) * len(x) * 4
                with profiler.record_function(
                    "tensor parallel branch",
                    category="inference",
                    layer=layer,
                    operation="ffn" if ffn else "attention",
                    ranks=count,
                    collective_bytes=elapsed_bytes,
                ):
                    partials = _collect(self.pool, run, count)
                    total = partials[0]
                    for part in partials[1:]:
                        _native.accumulate(total, part)
                    _native.accumulate(x, total)
                self.reductions += int(count > 1)
                self.collective_bytes += elapsed_bytes
        if plan.all_rows:
            last = x
        else:
            last = array("f")
            end = 0
            for span in plan.spans:
                end += span.count * c.width
                last.extend(x[end - c.width : end])
        h = _native.mesh_norm(last, model._final, c.eps)
        logits = _native.zeros(batch * c.vocab_size)

        def vocabulary(i):
            return [piece for rank in self.groups[i] for piece in rank.output(h, batch)]

        with profiler.record_function("vocabulary gather", category="inference", ranks=count, rows=batch):
            for chunks in _collect(self.pool, vocabulary, count):
                for start, stop, data in chunks:
                    n = stop - start
                    for j in range(batch):
                        offset = j * c.vocab_size + start
                        logits[offset : offset + n] = data[j * n : (j + 1) * n]
        self.gathers += int(count > 1)
        if not all(map(math.isfinite, logits)):
            raise ValueError("Nonfinite generation logits")
        return logits
