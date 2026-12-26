"""Strict, data-only Hugging Face import. No remote code, pickle or template execution."""

import math
from pathlib import Path
import re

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


def from_pretrained(
    source,
    *,
    mesh=None,
    device=None,
    parallelism="tensor",
    dtype="float32",
    kv_dtype="float32",
    block_size=64,
    context_length=None,
    cache_dir=None,
    revision="main",
    download=False,
) -> ParallelLM:
    """Load local Llama or Qwen3 SafeTensors and a matching byte-level tokenizer."""
    if parallelism != "tensor" or (mesh is not None and device is not None):
        raise ValueError("Use tensor parallelism with either a mesh or a device")
    if mesh is None:
        mesh = DeviceMesh([device or "cpu"])
    root = _resolve(source, cache_dir, revision, download)
    obj = read_json(root / "config.json")
    cfg = _config(obj, context_length)
    gen = read_json(root / "generation_config.json") if (root / "generation_config.json").exists() else {}
    with MappedWeights(root) as weights:
        _validate(weights, cfg)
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
        return ParallelLM(cfg, weights, mesh, dtype, block_size, kv_dtype, tok, eos)
