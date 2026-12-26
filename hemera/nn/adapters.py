"""Frozen projections, adapter-only fine-tuning and dense export."""
from copy import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

from .._files import unique_keys
from ..dtypes import float32, uint8
from ..quantization import QuantFormat, QuantizedWeight, _layout, quantize
from ..safetensors import _load_with_metadata, save_safetensors
from ..tensor import Tensor, _rng, autocast, from_buffer, no_grad, zeros
from .attention import Embedding
from .decoder import CausalLM, DecoderBlock, DecoderConfig, GroupedQueryAttention, RMSNorm, SwiGLU, _stock
from .modules import Dropout, Linear, Module, Parameter

_TARGETS = ("q", "k", "v", "out", "gate", "up", "down")


def _linear(weight, bias=None):
    layer = Linear.__new__(Linear)
    layer.weight = Parameter(weight)
    layer.bias = Parameter(bias) if bias is not None else None
    return layer


class QuantizedLinear(Module):
    """Frozen packed weight with an optional frozen floating-point bias."""
    def __init__(self, weight: QuantizedWeight, bias: Tensor | None = None):
        if not isinstance(weight, QuantizedWeight):
            raise TypeError("Expected a QuantizedWeight")
        if bias is not None and (bias.shape != (weight.shape[0],) or not bias.dtype.is_floating_point):
            raise ValueError("Expected a floating-point bias per output")
        self.weight = weight
        self.bias = bias.detach() if bias is not None else None

    @classmethod
    def from_linear(cls, layer: Linear, format: QuantFormat = "int4", *, block_size: int = 64) -> QuantizedLinear:
        if not _stock(layer, Linear):
            raise TypeError("Expected a standard Linear")
        return cls(quantize(layer.weight, format, block_size=block_size), layer.bias).train(layer.training)

    def forward(self, x):
        y = self.weight.linear(x)
        return y if self.bias is None else y + self.bias

    def merge(self) -> Linear:
        return _linear(self.weight.dequantize(), self.bias).train(self.training)


def _freeze(layer):
    result = copy(layer)
    result.weight = layer.weight.detach()
    if layer.bias is not None:
        result.bias = layer.bias.detach()
    return result


def _check_adapter(rank, alpha, dropout):
    if type(rank) is not int or rank <= 0:
        raise ValueError("Expected a positive integer rank")
    if type(alpha) not in (float, int) or not 0 < alpha <= 3.40282346e38:
        raise ValueError("Expected a positive finite FP32 alpha")
    if type(dropout) not in (float, int) or not 0 <= dropout < 1:
        raise ValueError("Expected adapter dropout in [0, 1)")


class LoRALinear(Module):
    """Train B @ A scaled by alpha/rank. The original projection stays frozen."""
    def __init__(self, layer: Linear | QuantizedLinear, *, rank: int = 4, alpha: float = 8.0,
                 dropout: float = 0.0):
        _check_adapter(rank, alpha, dropout)
        if not (_stock(layer, Linear) or _stock(layer, QuantizedLinear)):
            raise TypeError("Expected Linear or QuantizedLinear")
        out_dim, in_dim = layer.weight.shape
        if rank > min(in_dim, out_dim):
            raise ValueError(f"Rank {rank} exceeds projection dimensions {layer.weight.shape}")
        self.base = _freeze(layer) if isinstance(layer, Linear) else copy(layer)
        self.rank, self.alpha = rank, float(alpha)
        self.dropout = Dropout(dropout)
        limit = 1 / math.sqrt(in_dim)
        self.lora_a = Parameter([[_rng.uniform(-limit, limit) for _ in range(in_dim)] for _ in range(rank)])
        self.lora_b = Parameter(zeros(out_dim, rank))
        self.train(layer.training)

    def forward(self, x):
        base = self.base(x)
        delta = (self.dropout(x) @ self.lora_a.T) @ self.lora_b.T
        return base + delta * (self.alpha / self.rank)

    def merge(self) -> Linear:
        """Return an independent FP32 Linear with the evaluation-time update folded in."""
        w = self.base.weight
        with no_grad(), autocast(enabled=False):
            dense = w.dequantize() if isinstance(w, QuantizedWeight) else w
            return _linear(dense + (self.lora_b @ self.lora_a) * (self.alpha / self.rank),
                           self.base.bias).train(self.training)


def _validate_base(model):
    if (not _stock(model, CausalLM) or "loss" in vars(model) or model.config.moe is not None
            or not model.config.tie_embeddings or model.head is not None or model.checkpoint_blocks):
        raise ValueError("Expected a built-in dense decoder with tied embeddings and block replay disabled")
    params = model._stock_parameters()
    if (params is None or len(set(params)) != len(params) or set(params) != set(model.parameters())
            or any(p.dtype != float32 for p in params)):
        raise ValueError("Expected standard FP32 decoder parameters")


def _fingerprint(model):
    entries = model.state_dict().items() if isinstance(model, QuantizedLM) else model.named_parameters()
    return _fingerprint_items(model.config, entries)


def _fingerprint_items(config, entries):
    digest = hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode())
    for name, param in entries:
        digest.update(json.dumps([name, param.shape]).encode())
        digest.update(param._packed())
    return digest.hexdigest()


def _convert(value, projection, tensor, name=""):
    # Rebuild the standard tree without reinitializing the model or retaining
    # the original projection matrices. Parameters outside Linear are gains
    # and the tied embedding, which remain in FP32.
    if isinstance(value, (Linear, LoRALinear, QuantizedLinear)):
        return projection(name, value)
    if isinstance(value, Tensor):
        return tensor(value)
    if isinstance(value, list):
        return [_convert(child, projection, tensor) for child in value]
    if isinstance(value, Module):
        result = copy(value)
        for key, child in vars(value).items():
            setattr(result, key, _convert(child, projection, tensor, key))
        return result
    return value


def _decoder(dest, source, projection, tensor):
    dest.config = source.config
    dest.checkpoint_blocks = False
    dest.head = None
    dest.embedding = _convert(source.embedding, projection, tensor)
    dest.blocks = _convert(source.blocks, projection, tensor)
    dest.norm = _convert(source.norm, projection, tensor)
    dest.train(source.training)


def _dense(name, layer):
    if isinstance(layer, Linear):
        return _linear(layer.weight, layer.bias)
    return layer.merge()


class _FrozenDecoder(CausalLM):
    def _decoder_parameters(self):
        return None

    def merge(self) -> CausalLM:
        """Materialize an independent, ordinary trainable FP32 decoder."""
        model = CausalLM.__new__(CausalLM)
        _decoder(model, self, _dense, Parameter)
        return model

    def storage_report(self) -> dict[str, int]:
        """Owned tensor payloads only, excluding activations and transient tape buffers."""
        codes = scales = dense = 0
        for module in self.modules():
            for value in vars(module).values():
                if isinstance(value, QuantizedWeight):
                    codes += len(value.codes)
                    scales += value.scales.nbytes
                elif isinstance(value, Tensor) and not isinstance(value, Parameter):
                    dense += value.nbytes
        adapters = sum(p.nbytes for p in self.parameters())
        return dict(code_bytes=codes, scale_bytes=scales, frozen_fp32_bytes=dense,
                    base_bytes=codes + scales + dense, adapter_bytes=adapters,
                    trainable_parameters=adapters // 4, total_bytes=codes + scales + dense + adapters)


class QuantizedLM(_FrozenDecoder):
    """Quantize all seven projections in every dense block for inference."""
    format: QuantFormat
    block_size: int

    def __init__(self, base: CausalLM, format: QuantFormat = "int4", *, block_size: int = 64):
        _validate_base(base)
        self.format, self.block_size = format, block_size
        _decoder(self, base, lambda _, layer: QuantizedLinear.from_linear(layer, format, block_size=block_size),
                 Tensor.detach)
        self.eval()

    def state_dict(self):
        state = {"embedding.weight": self.embedding.weight.detach(), "norm.weight": self.norm.weight.detach()}
        for i, block in enumerate(self.blocks):
            prefix = f"blocks.{i}."
            for name in ("attn_norm", "ffn_norm"):
                state[prefix + name + ".weight"] = getattr(block, name).weight.detach()
            for name in _TARGETS:
                group = "attention" if name in _TARGETS[:4] else "ffn"
                w = getattr(getattr(block, group), name).weight
                key = f"{prefix}{group}.{name}."
                state[key + "codes"] = from_buffer(w.codes, dtype=uint8, copy=False)
                state[key + "scales"] = from_buffer(w.scales, dtype=float32, copy=False)
        return state

    def save(self, path: str | Path):
        spec = dict(version=1, config=self.config.to_dict(), format=self.format, block_size=self.block_size)
        save_safetensors(self.state_dict(), path, metadata={"hemera.packed_decoder": json.dumps(spec)})

    @classmethod
    def load(cls, path: str | Path) -> QuantizedLM:
        state, metadata = _load_with_metadata(path)
        spec = json.loads(metadata.get("hemera.packed_decoder", "null"), object_pairs_hook=unique_keys)
        if (not isinstance(spec, dict) or set(spec) != {"version", "config", "format", "block_size"}
                or spec["version"] != 1 or not isinstance(spec["config"], dict)):
            raise ValueError("Invalid packed decoder metadata")
        try:
            config = DecoderConfig(**spec["config"])
        except TypeError as error:
            raise ValueError("Invalid packed decoder configuration") from error
        return cls._restore(config, spec["format"], spec["block_size"], state)

    def load_state_dict(self, state):
        fresh = self._restore(self.config, self.format, self.block_size, state)
        self.__dict__.update(vars(fresh.train(self.training)))

    @classmethod
    def _restore(cls, cfg, format, block_size, state):
        # Build directly from the packed payload. No random initialization,
        # transient dense projection matrices or dependency on an FP32 model.
        _layout(format, block_size)
        if cfg.moe is not None or cfg.tie_embeddings is not True or len(state) != 2 + 16 * cfg.layers:
            raise ValueError("Expected a packed, tied dense decoder")
        remaining = dict(state)

        def take(key, dtype, shape=None):
            t = remaining.pop(key, None)
            if (not isinstance(t, Tensor) or t.dtype != dtype or
                    (t.ndim != 1 if shape is None else t.shape != shape)):
                raise ValueError(f"Invalid packed decoder tensor {key}")
            if shape is not None and not all(map(math.isfinite, t._packed())):
                raise ValueError(f"Nonfinite weight {key}")
            return t

        def projection(prefix, rows, cols):
            codes = take(prefix + ".codes", uint8)._packed().tobytes()
            scales = take(prefix + ".scales", float32)._packed().tobytes()
            return QuantizedLinear(QuantizedWeight((rows, cols), format, block_size, codes, scales))

        def norm(key):
            result = RMSNorm.__new__(RMSNorm)
            result.eps = 1e-6
            result.weight = take(key + ".weight", float32, (cfg.width,)).detach()
            return result

        result = cls.__new__(cls)
        result.config, result.format, result.block_size = cfg, format, block_size
        result.checkpoint_blocks, result.head = False, None
        result.embedding = Embedding.__new__(Embedding)
        d = cfg.width
        result.embedding.weight = take("embedding.weight", float32, (cfg.vocab_size, d)).detach()
        result.norm = norm("norm")
        result.blocks = []
        for i in range(cfg.layers):
            prefix = f"blocks.{i}."
            block = DecoderBlock.__new__(DecoderBlock)
            block.attn_norm = norm(prefix + "attn_norm")
            block.ffn_norm = norm(prefix + "ffn_norm")
            block.dropout = Dropout(cfg.dropout)
            attn = GroupedQueryAttention.__new__(GroupedQueryAttention)
            attn.config, attn.head_dim = cfg, d // cfg.heads
            for name in _TARGETS[:4]:
                rows = cfg.kv_heads * attn.head_dim if name in ("k", "v") else d
                setattr(attn, name, projection(prefix + "attention." + name, rows, d))
            block.attention = attn
            block.ffn = SwiGLU.__new__(SwiGLU)
            for name in _TARGETS[4:]:
                shape = (d, cfg.hidden) if name == "down" else (cfg.hidden, d)
                setattr(block.ffn, name, projection(prefix + "ffn." + name, *shape))
            result.blocks.append(block)
        return result.eval()


@dataclass(frozen=True, slots=True)
class _Spec:
    base_sha256: str
    rank: int
    alpha: float
    dropout: float
    targets: tuple[str, ...]
    format: QuantFormat | None
    block_size: int
    version: int = 1

    def metadata(self):
        return {**asdict(self), "targets": list(self.targets)}


class AdapterLM(_FrozenDecoder):
    """Independent LoRA or QLoRA decoder. Only the low-rank matrices are parameters."""
    def __init__(self, base: CausalLM, *, rank: int = 4, alpha: float = 8.0, dropout: float = 0.0,
                 targets: tuple[str, ...] = ("q", "v"), format: QuantFormat | None = None, block_size: int | None = None):
        if isinstance(base, QuantizedLM):
            if ((format is not None and format != base.format)
                    or (block_size is not None and block_size != base.block_size)):
                raise ValueError("Requested format or block size differs from packed base")
            format, block_size = base.format, base.block_size
        else:
            _validate_base(base)
            if block_size is None:
                block_size = 64
        _check_adapter(rank, alpha, dropout)
        _layout("int4" if format is None else format, block_size)
        if (not isinstance(targets, (tuple, list)) or not targets or any(t not in _TARGETS for t in targets)
                or len(targets) != len(set(targets))):
            raise ValueError(f"Expected distinct projection targets from {_TARGETS}")
        if format is not None and not isinstance(base, QuantizedLM):
            base = QuantizedLM(base, format, block_size=block_size).train(base.training)
        self._spec = _Spec(_fingerprint(base), rank, float(alpha), float(dropout), tuple(targets), format, block_size)

        def project(name, layer):
            if name in targets:
                return LoRALinear(layer, rank=rank, alpha=alpha, dropout=dropout)
            return _freeze(layer) if isinstance(layer, Linear) else copy(layer)

        _decoder(self, base, project, Tensor.detach)

    def adapter_metadata(self):
        return self._spec.metadata()

    def save_adapter(self, path: str | Path):
        state: dict[str, Tensor] = dict(self.named_parameters())
        _save_adapter(path, state, self.adapter_metadata())

    @classmethod
    def load_adapter(cls, base: CausalLM, path: str | Path) -> AdapterLM:
        """Recreate the frozen base and verify its identity before installing any weights."""
        state, metadata = _load_with_metadata(path)
        spec = json.loads(metadata.get("hemera.adapter", "null"), object_pairs_hook=unique_keys)
        if (not isinstance(spec, dict) or set(spec) != set(_Spec.__dataclass_fields__) or spec.pop("version") != 1):
            raise ValueError("Unsupported Hemera adapter metadata")
        fingerprint = spec.pop("base_sha256")
        expected = dict(**spec, base_sha256=fingerprint, version=1)
        _finite(state)
        rng = _rng.getstate()
        try:
            result = cls(base, **spec)
            if result.adapter_metadata() != expected:
                raise ValueError("Adapter requires matching base weights and decoder configuration")
            result.load_state_dict(state)
            return result
        finally:
            _rng.setstate(rng)


def _save_adapter(path, state, metadata):
    _finite(state)
    save_safetensors(state, path, metadata={"hemera.adapter": json.dumps(metadata)})


def _finite(state):
    if any(t.dtype != float32 or not all(map(math.isfinite, t._packed())) for t in state.values()):
        raise ValueError("Expected finite FP32 adapter parameters")
