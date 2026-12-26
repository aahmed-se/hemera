"""Persistent inference payloads. All counts include code padding and scale words."""

from dataclasses import asdict, dataclass
from math import gcd
import re

from .devices import CPU, METAL
from .gguf import GGUFTensor, _TYPES
from .mesh import bounds
from .tensor import _LIMIT


def size_bytes(value):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"([1-9][0-9]*)\s*(B|[KMGT]I?B)", value.strip().upper())
        if match:
            number, unit = match.groups()
            base = 1024 if "I" in unit else 1000
            return int(number) * base ** "BKMGT".index(unit[0])
    raise ValueError("Expected positive bytes or a size such as 8GB or 512MiB")


def kv_bits(dtype):
    return {"int8": 8, "int4": 4, "float32": 0, "float16": 0}[dtype]


def head_bytes(dim, dtype):
    bits = kv_bits(dtype)
    return 4 * head_words(dim, bits) if bits else dim * (2 if dtype == "float16" else 4)


def head_words(dim, bits):
    scales = (dim + 15) // 16 if bits == 4 else 1
    return scales + (dim * bits + 31) // 32


def pages_for(length, page_size, window):
    pages = (length + page_size - 1) // page_size
    # Keep W-1 old keys and allow one page to fill before the next eviction.
    return min(pages, 1 + (window + page_size - 2) // page_size) if window else pages


@dataclass(frozen=True)
class InferenceMemory:
    """Planned persistent buffers, excluding temporary workspaces and driver allocations."""

    weight_bytes: int
    device_weight_bytes: int
    kv_bytes: int
    device_kv_bytes: int
    kv_bytes_per_token: int
    device_kv_bytes_per_token: int
    reserved_tokens: int
    cpu_layers: int
    gpu_layers: int
    budget_bytes: int | None
    staging_bytes: int

    def summary(self):
        return dict(
            **asdict(self),
            persistent_bytes=self.weight_bytes + self.kv_bytes,
            device_persistent_bytes=self.device_weight_bytes + self.device_kv_bytes,
        )


def kv_cost(model, dtype):
    c = model.config
    gpu = host = 0
    for p in model.partitions:
        local = 0 if p.device == CPU else c.layers - model.cpu_layers
        gpu += 2 * p.kv_heads * local * head_bytes(c.head_dim, dtype)
        host += (
            2
            * p.kv_heads
            * (c.layers - local)
            * head_bytes(c.head_dim, "float32" if dtype == "float16" else dtype)
        )
    return host + gpu, gpu


def plan_memory(model, weights, budget, offload, reserve_tokens, staging):
    c, parts = model.config, model.partitions
    fmt = model.format
    if budget is not None:
        budget = size_bytes(budget)
    staging = size_bytes(staging)
    if reserve_tokens is None:
        reserve_tokens = pages_for(min(1024, c.context_length), 16, model.sliding_window) * 16
    if type(reserve_tokens) is not int or reserve_tokens <= 0:
        raise ValueError("reserve_tokens must be positive")
    is_cpu = all(p.device == CPU for p in parts)
    automatic = offload == "auto"
    if not automatic and (type(offload) is not int or not 0 <= offload <= c.layers):
        raise ValueError("offload must be 'auto' or a CPU layer count")
    if offload and not is_cpu and len(model.mesh) != 1:
        raise ValueError("Layer offload requires one GPU")
    if is_cpu and offload and not automatic:
        raise ValueError("Cannot offload a CPU model")
    model.cpu_layers = c.layers if is_cpu else 0 if automatic else offload
    layers = [0] * c.layers
    total = norms = 4 * c.width * (2 * c.layers + 1)
    vocab = 0
    for i, p in enumerate(parts):
        gpu = p.device != CPU

        def amount(w, rows, cols, start=0, *, project=True):
            if fmt == "gguf" and isinstance(w, GGUFTensor) and w.quantized:
                _, block, size = _TYPES[w.kind]
                codes = rows * ((start % block + cols + block - 1) // block) * size
                gains = 0
            elif project and fmt in ("int4", "int8"):
                block = gcd(getattr(w, "block_size", model.block_size), start)
                codes = rows * cols if fmt == "int8" else (rows * cols + 1) // 2
                gains = 4 * rows * ((cols + block - 1) // block)
            else:
                return 4 * rows * cols, 4 * rows * cols
            return codes + gains, ((codes + 3) // 4) * 4 + gains

        for j in range(c.layers):
            prefix = f"model.layers.{j}."
            gain = 8 * c.head_dim if c.qk_norm else 0
            total += gain
            if gpu:
                layers[j] += gain
            for key, rows, cols, start in (
                ("self_attn.q", p.width, c.width, 0),
                ("self_attn.k", p.kv, c.width, 0),
                ("self_attn.v", p.kv, c.width, 0),
                ("self_attn.o", c.width, p.width, p.kv_start * (c.heads // c.kv_heads) * c.head_dim),
                ("mlp.gate", p.hidden, c.width, 0),
                ("mlp.up", p.hidden, c.width, 0),
                ("mlp.down", c.width, p.hidden, p.hidden_start),
            ):
                logical, padded = amount(weights[prefix + key + "_proj.weight"], rows, cols, start)
                total += logical
                if gpu:
                    layers[j] += padded
        first, last = bounds(c.vocab_size, len(parts), i)
        step = max(1, (2**21 if fmt == "gguf" and p.device == METAL else _LIMIT) // c.width)
        for start in range(first, last, step):
            for key in ("model.embed_tokens",) if c.tie_embeddings else ("model.embed_tokens", "lm_head"):
                w = weights[key + ".weight"]
                logical, padded = amount(w, min(step, last - start), c.width, project=False)
                total += logical
                if gpu and (
                    key == "lm_head"
                    or c.tie_embeddings
                    or (fmt == "gguf" and isinstance(w, GGUFTensor) and w.quantized)
                ):
                    vocab += padded
                elif gpu and len(model.mesh) == 1 and p.device.backend == "webgpu":
                    # Untied dense input embeddings stay on the host on staged paths.
                    norms += padded

    while True:
        resident = len(model.mesh) == 1 and parts[0].device.backend == "webgpu" and not model.cpu_layers
        device = (
            0
            if model.cpu_layers == c.layers
            else (sum(layers[model.cpu_layers :]) + vocab + (norms if resident else 0))
        )
        per_token, per_gpu = kv_cost(model, model.kv_dtype)
        need = total + per_token * reserve_tokens if is_cpu else device + per_gpu * reserve_tokens
        if budget is None or need <= budget:
            break
        if not automatic or model.cpu_layers == c.layers:
            raise BufferError(f"Persistent buffers need {need} bytes, budget is {budget} bytes")
        model.cpu_layers += 1
    return InferenceMemory(
        total,
        device,
        per_token * reserve_tokens,
        per_gpu * reserve_tokens,
        per_token,
        per_gpu,
        reserve_tokens,
        model.cpu_layers,
        c.layers - model.cpu_layers,
        budget,
        staging,
    )
