"""Validate a frozen adapter tree before submitting any device copies."""

from .dtypes import float32, uint8
from .nn import (
    AdapterLM,
    DecoderBlock,
    Dropout,
    Embedding,
    GroupedQueryAttention,
    Linear,
    LoRALinear,
    QuantizedLinear,
    RMSNorm,
    SwiGLU,
)
from .nn.adapters import _TARGETS, _fingerprint_items
from .nn.decoder import _stock
from .quantization import QuantizedWeight
from .tensor import Tensor, from_buffer


def snapshot(model: AdapterLM, owner):
    cfg, spec = model.config, model._spec
    if (
        not _stock(model, AdapterLM)
        or "loss" in vars(model)
        or cfg.moe is not None
        or model.head is not None
        or not cfg.tie_embeddings
        or model.checkpoint_blocks
        or len(model.blocks) != cfg.layers
        or not _stock(model.embedding, Embedding)
        or not _stock(model.norm, RMSNorm)
        or model.norm.eps != 1e-6
    ):
        raise ValueError("Expected a standard tied AdapterLM")
    for layer in model.modules():
        if isinstance(layer, Dropout) and layer.p and layer.training:
            raise ValueError("Resident adapter training requires disabled dropout. Use eval() on the adapter")
    width = cfg.width
    kv = width // cfg.heads * cfg.kv_heads
    sizes = (
        (width, width),
        (kv, width),
        (kv, width),
        (width, width),
        (cfg.hidden, width),
        (cfg.hidden, width),
        (width, cfg.hidden),
    )
    dense = {}
    packed = {}
    named = {}
    # Follow exactly the source decoder's parameter or packed-state order
    # to detect an edited frozen base before attaching its saved fingerprint.
    state = {}

    def fixed(name, t, shape):
        if not isinstance(t, Tensor) or t.requires_grad or t.dtype != float32 or t.shape != shape:
            raise ValueError(f"Expected a frozen FP32 tensor for {name}")
        dense[name] = state[name] = t

    fixed("embedding.weight", model.embedding.weight, (cfg.vocab_size, width))
    if spec.format is not None:
        fixed("norm.weight", model.norm.weight, (width,))
    for i, block in enumerate(model.blocks):
        prefix = f"blocks.{i}."
        if (
            not _stock(block, DecoderBlock)
            or not _stock(block.attention, GroupedQueryAttention)
            or not _stock(block.ffn, SwiGLU)
            or block.attention.config != cfg
            or not _stock(block.dropout, Dropout)
            or any(not _stock(t, RMSNorm) or t.eps != 1e-6 for t in (block.attn_norm, block.ffn_norm))
        ):
            raise ValueError("Expected standard decoder blocks")
        fixed(prefix + "attn_norm.weight", block.attn_norm.weight, (width,))
        if spec.format is not None:
            fixed(prefix + "ffn_norm.weight", block.ffn_norm.weight, (width,))
        for j, (name, shape) in enumerate(zip(_TARGETS, sizes, strict=True)):
            if j == 4 and spec.format is None:
                fixed(prefix + "ffn_norm.weight", block.ffn_norm.weight, (width,))
            group = "attention" if j < 4 else "ffn"
            path = prefix + group + "." + name
            layer = getattr(getattr(block, group), name)
            if name in spec.targets:
                if (
                    not _stock(layer, LoRALinear)
                    or layer.rank != spec.rank
                    or layer.alpha != spec.alpha
                    or not _stock(layer.dropout, Dropout)
                    or layer.dropout.p != spec.dropout
                    or layer.lora_a.shape != (spec.rank, shape[1])
                    or layer.lora_b.shape != (shape[0], spec.rank)
                ):
                    raise ValueError(f"Invalid low-rank projection {path}")
                named[path + ".lora_a"] = layer.lora_a
                named[path + ".lora_b"] = layer.lora_b
                layer = layer.base
            if (
                not _stock(layer, Linear if spec.format is None else QuantizedLinear)
                or layer.bias is not None
            ):
                raise ValueError(f"Unexpected base layer for {path}")
            w = layer.weight
            if spec.format is None:
                fixed(path + ".weight", w, shape)
            else:
                if (
                    not isinstance(w, QuantizedWeight)
                    or w.shape != shape
                    or w.format != spec.format
                    or w.block_size != spec.block_size
                ):
                    raise ValueError(f"Incompatible packed matrix for {path}")
                packed[path] = w
                state[path + ".codes"] = from_buffer(w.codes, dtype=uint8, copy=False)
                state[path + ".scales"] = from_buffer(w.scales, dtype=float32, copy=False)
    if spec.format is None:
        fixed("norm.weight", model.norm.weight, (width,))
    actual = dict(model.named_parameters())
    if (
        list(named) != list(actual)
        or any(actual[k] is not p for k, p in named.items())
        or len(set(named.values())) != len(named)
        or any(p.dtype != float32 or not p.requires_grad for p in named.values())
    ):
        raise ValueError("Expected trainable FP32 adapter matrices only")
    if _fingerprint_items(cfg, state.items()) != spec.base_sha256:
        raise ValueError("Frozen adapter base weights changed")
    frozen = {k: owner(k).upload(t) for k, t in dense.items()}
    projections = {k: owner(k).packed(w) for k, w in packed.items()}
    return frozen, projections
