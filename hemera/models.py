"""Strict, data-only Hugging Face import. No remote code, pickle or template execution."""

from dataclasses import replace
import math
from pathlib import Path
import re
from typing import Literal

from .gguf import GGUFFile
from .hf_tokenizer import HFTokenizer
from .mesh import DeviceMesh
from .parallel import DecoderSpec, ParallelLM
from .tensor import _LIMIT
from .weights import MappedWeights, read_json


def _config(obj, limit):
    kind = obj.get("model_type")
    if kind not in ("llama", "qwen3"):
        raise ValueError("Supported model types are llama and qwen3")
    arch = "LlamaForCausalLM" if kind == "llama" else "Qwen3ForCausalLM"
    if obj.get("architectures", [arch]) != [arch] or obj.get("hidden_act", "silu") != "silu":
        raise ValueError("Expected a supported SiLU causal decoder")
    for option in (
        "rope_scaling",
        "rope_parameters",
        "attention_bias",
        "mlp_bias",
        "use_sliding_window",
        "sliding_window",
        "rope_interleaved",
        "quantization_config",
        "num_experts",
        "auto_map",
    ):
        if obj.get(option) not in (None, False):
            raise ValueError(f"Unsupported decoder option {option}")
    if obj.get("partial_rotary_factor", 1) != 1 or obj.get("is_encoder_decoder"):
        raise ValueError("Only full unscaled rotary causal attention is supported")

    def integer(key, default=None):
        value = obj.get(key, default)
        if type(value) is not int or not 1 <= value <= _LIMIT:
            raise ValueError(f"Invalid decoder dimension {key}")
        return value

    d = integer("hidden_size")
    heads = integer("num_attention_heads")
    kv = integer("num_key_value_heads", heads)
    dim = integer("head_dim", d // heads)
    context = integer("max_position_embeddings")
    if limit is not None:
        if type(limit) is not int or not 1 <= limit <= context:
            raise ValueError("context_length must be within the original context")
        context = limit
    eps = obj.get("rms_norm_eps", 1e-6)
    base = obj.get("rope_theta", 10000)
    tied = obj.get("tie_word_embeddings", False)
    if (
        type(eps) not in (int, float)
        or not 1e-30 < eps < 1
        or not math.isfinite(eps)
        or type(base) not in (int, float)
        or not 1 <= base < 2**32
        or base != int(base)
        or type(tied) is not bool
        or heads % kv
        or dim % 2
        or ("head_dim" not in obj and heads * dim != d)
    ):
        raise ValueError("Unsupported attention dimensions, RMS epsilon, RoPE base or tying")
    return DecoderSpec(
        integer("vocab_size"),
        context,
        d,
        integer("num_hidden_layers"),
        heads,
        kv,
        integer("intermediate_size"),
        int(base),
        tied,
        dim,
        eps,
        kind == "qwen3",
        True,
    )


def _validate(weights, c):
    if c.layers > len(weights) // 9:
        raise ValueError("Missing decoder layers")
    d, h, q, k = c.width, c.hidden, c.head_dim * c.heads, c.head_dim * c.kv_heads
    expected = {"model.embed_tokens.weight": (c.vocab_size, d), "model.norm.weight": (d,)}
    if not c.tie_embeddings or "lm_head.weight" in weights:
        expected["lm_head.weight"] = (c.vocab_size, d)
    for i in range(c.layers):
        base = f"model.layers.{i}."
        for name, shape in (
            ("input_layernorm", (d,)),
            ("post_attention_layernorm", (d,)),
            ("self_attn.q_proj", (q, d)),
            ("self_attn.k_proj", (k, d)),
            ("self_attn.v_proj", (k, d)),
            ("self_attn.o_proj", (d, q)),
            ("mlp.gate_proj", (h, d)),
            ("mlp.up_proj", (h, d)),
            ("mlp.down_proj", (d, h)),
        ):
            expected[base + name + ".weight"] = shape
        if c.qk_norm:
            for key in ("q_norm", "k_norm"):
                expected[base + "self_attn." + key + ".weight"] = (c.head_dim,)
    if missing := expected.keys() - weights.keys():
        raise ValueError(f"Missing tensor {min(missing)}")
    if extra := weights.keys() - expected.keys():
        raise ValueError(f"Unexpected tensor {min(extra)}")
    for name, shape in expected.items():
        if weights[name].shape != shape:
            raise ValueError(f"{name} expected {shape}, got {weights[name].shape}")
    if c.tie_embeddings and "lm_head.weight" in weights:
        a, b = weights["model.embed_tokens.weight"], weights["lm_head.weight"]
        if a.dtype != b.dtype:
            raise ValueError("Tied embeddings have inconsistent dtypes")
        for i in range(0, a.end - a.offset, 1 << 20):
            n = min(1 << 20, a.end - a.offset - i)
            if a._view[a.offset + i : a.offset + i + n] != b._view[b.offset + i : b.offset + i + n]:
                raise ValueError("Conflicting values for tied embeddings")


def _resolve(source, cache_dir, revision, download):
    root = Path(source).expanduser()
    if root.is_dir():
        return root
    if not isinstance(source, str) or not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", source):
        raise FileNotFoundError(f"Expected a local checkpoint directory or owner/model ID: {source}")
    if not re.fullmatch(r"[\w-][\w.-]*", revision):
        raise ValueError("Invalid revision")
    if cache_dir is None:
        raise FileNotFoundError("For Hub IDs specify cache_dir and use download=True for the first import")
    target = Path(cache_dir) / source / revision
    if not target.is_dir() and download:
        from ._hub import fetch

        fetch(source, revision, target)
    if not target.is_dir():
        raise FileNotFoundError(f"No checkpoint in {target}. Use download=True to fetch public data")
    return target


def _placement(device):
    if device == "auto":
        from .webgpu import _devices

        device = "webgpu" if _devices("webgpu") else "cpu"
    return DeviceMesh([device or "cpu"])


def plan_pretrained(source, **options):
    """Inspect parameter and KV payloads without constructing any model buffers."""
    return from_pretrained(source, _inspect=True, **options).memory


def from_pretrained(
    source,
    *,
    mesh=None,
    device=None,
    parallelism="tensor",
    partitions=None,
    dtype=None,
    kv_dtype="float32",
    block_size=64,
    context_length=None,
    cache_dir=None,
    revision="main",
    download=False,
    memory_budget: int | str | None = None,
    offload: int | Literal["auto"] = 0,
    reserve_tokens: int | None = None,
    staging_bytes: int | str = 4 << 20,
    sliding_window: int | None = None,
    _inspect=False,
) -> ParallelLM:
    """Load a local GGUF file, SafeTensors directory or explicitly cached Hub model."""
    if parallelism != "tensor" or (mesh is not None and device is not None):
        raise ValueError("Use tensor parallelism with either a mesh or a device")
    if mesh is None:
        mesh = _placement(device)
    path = Path(source).expanduser()
    if path.suffix.lower() == ".gguf" and not path.is_dir():
        if download or cache_dir is not None or revision != "main":
            raise ValueError("GGUF requires a local file without Hub options")
        return from_gguf(
            path,
            mesh=mesh,
            dtype=dtype,
            kv_dtype=kv_dtype,
            block_size=block_size,
            context_length=context_length,
            partitions=partitions,
            memory_budget=memory_budget,
            offload=offload,
            reserve_tokens=reserve_tokens,
            staging_bytes=staging_bytes,
            sliding_window=sliding_window,
            _inspect=_inspect,
        )
    if dtype is None:
        dtype = "float32"
    root = _resolve(source, cache_dir, revision, download)
    obj = read_json(root / "config.json")
    cfg = _config(obj, context_length)
    gen = read_json(root / "generation_config.json") if (root / "generation_config.json").exists() else {}
    with MappedWeights(root) as weights:
        _validate(weights, cfg)
        if _inspect:
            return ParallelLM(
                cfg,
                weights,
                mesh,
                dtype,
                block_size,
                kv_dtype,
                partitions=partitions,
                memory_budget=memory_budget,
                offload=offload,
                reserve_tokens=reserve_tokens,
                staging_bytes=staging_bytes,
                sliding_window=sliding_window,
                _inspect=_inspect,
            )
        tok = HFTokenizer(root, vocab_size=cfg.vocab_size)
        eos = gen.get("eos_token_id", obj.get("eos_token_id", tok.eos_token_id))
        if eos is None:
            eos = []
        elif not isinstance(eos, list):
            eos = [eos]
        bos = gen.get("bos_token_id", obj.get("bos_token_id"))
        if any(
            type(i) is not int or not 0 <= i < len(tok._bytes) for i in eos + ([] if bos is None else [bos])
        ):
            raise ValueError("Invalid BOS or EOS token ID")
        if tok.eos_token_id is not None and tok.eos_token_id not in eos:
            raise ValueError("Mismatched tokenizer and model EOS")
        if tok.bos_token_id is not None and bos is not None and tok.bos_token_id != bos:
            raise ValueError("Mismatched tokenizer and model BOS")
        return ParallelLM(
            cfg,
            weights,
            mesh,
            dtype,
            block_size,
            kv_dtype,
            tok,
            eos,
            partitions=partitions,
            memory_budget=memory_budget,
            offload=offload,
            reserve_tokens=reserve_tokens,
            staging_bytes=staging_bytes,
            sliding_window=sliding_window,
            _inspect=_inspect,
        )


_GGUF_LAYERS = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def _gguf_weights(file):
    fixed = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }
    result = {}
    for name, value in file.items():
        if name in fixed:
            dest = fixed[name]
        else:
            match = re.fullmatch(r"blk\.(0|[1-9][0-9]*)\.([a-z_]+)\.weight", name)
            if not match or match[2] not in _GGUF_LAYERS:
                raise ValueError(f"Unsupported GGUF tensor {name}")
            dest = f"model.layers.{match[1]}.{_GGUF_LAYERS[match[2]]}.weight"
        result[dest] = value
    return result


def _gguf_spec(file, limit):
    arch = file.metadata.get("general.architecture")
    if arch not in ("llama", "qwen3"):
        raise ValueError("GGUF requires a Llama or Qwen3 decoder")
    options = {
        key.removeprefix(arch + "."): value
        for key, value in file.metadata.items()
        if key.startswith(arch + ".")
    }
    if (
        "token_embd.weight" not in file
        or len(file["token_embd.weight"].shape) != 2
        or options.get("rope.scaling.type", "none") != "none"
        or options.get("attention.causal", True) is not True
        or any(
            k.startswith(
                (
                    "expert",
                    "attention.sliding_window",
                    "attention.logit_softcap",
                    "final_logit_softcap",
                    "rope.scaling.factor",
                    "rope.scale_linear",
                    "attention.scale",
                    "embedding_scale",
                    "residual_scale",
                )
            )
            for k in options
        )
    ):
        raise ValueError("Unsupported GGUF decoder metadata or rotary scaling")
    obj = dict(
        model_type=arch,
        vocab_size=options.get("vocab_size", file["token_embd.weight"].shape[0]),
        hidden_size=options.get("embedding_length"),
        num_hidden_layers=options.get("block_count"),
        intermediate_size=options.get("feed_forward_length"),
        num_attention_heads=options.get("attention.head_count"),
        max_position_embeddings=options.get("context_length"),
        rms_norm_eps=options.get("attention.layer_norm_rms_epsilon"),
        rope_theta=options.get("rope.freq_base", 10000),
        tie_word_embeddings="output.weight" not in file,
    )
    for key, name in (
        ("attention.head_count_kv", "num_key_value_heads"),
        ("attention.key_length", "head_dim"),
    ):
        if key in options:
            obj[name] = options[key]
    spec = _config(obj, limit)
    for key in ("attention.value_length", "rope.dimension_count"):
        if key in options and (type(options[key]) is not int or options[key] != spec.head_dim):
            raise ValueError(f"Unsupported GGUF {key}")
    # Llama conversion interleaves Q/K rows before quantizing. Qwen3 stores
    # split halves, including Q/K normalization gains, in Transformers order.
    return replace(spec, split_half=arch == "qwen3")


def from_gguf(
    source,
    *,
    mesh=None,
    device=None,
    dtype=None,
    kv_dtype="float32",
    block_size=64,
    context_length=None,
    partitions=None,
    memory_budget: int | str | None = None,
    offload: int | Literal["auto"] = 0,
    reserve_tokens: int | None = None,
    staging_bytes: int | str = 4 << 20,
    sliding_window: int | None = None,
    _inspect=False,
) -> ParallelLM:
    """Load a local GGUF decoder. All devices preserve quantized blocks by default."""
    if mesh is not None and device is not None:
        raise ValueError("Use either a mesh or a device")
    if mesh is None:
        mesh = _placement(device)
    if not isinstance(mesh, DeviceMesh):
        raise TypeError("Expected DeviceMesh")
    if dtype is None:
        dtype = "gguf"
    with GGUFFile(source) as file:
        spec = _gguf_spec(file, context_length)
        weights = _gguf_weights(file)
        _validate(weights, spec)
        if _inspect:
            return ParallelLM(
                spec,
                weights,
                mesh,
                dtype,
                block_size,
                kv_dtype,
                partitions=partitions,
                memory_budget=memory_budget,
                offload=offload,
                reserve_tokens=reserve_tokens,
                staging_bytes=staging_bytes,
                sliding_window=sliding_window,
                _inspect=_inspect,
            )
        tok = HFTokenizer.from_gguf(file.metadata, vocab_size=spec.vocab_size)
        eos = () if tok.eos_token_id is None else (tok.eos_token_id,)
        return ParallelLM(
            spec,
            weights,
            mesh,
            dtype,
            block_size,
            kv_dtype,
            tok,
            eos,
            partitions=partitions,
            memory_budget=memory_budget,
            offload=offload,
            reserve_tokens=reserve_tokens,
            staging_bytes=staging_bytes,
            sliding_window=sliding_window,
            _inspect=_inspect,
        )
