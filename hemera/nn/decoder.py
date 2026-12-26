"""Decoder-only model and shared functional operations for host and stream tensors."""
from array import array
from dataclasses import asdict, dataclass
import math
import operator
import random
import struct
from typing import TYPE_CHECKING, Literal, overload

from ..shapes import ShapeError, check_shapes
from ..tensor import (Tensor, _op, _ROPE, _DECODER, _CHECKPOINT_DECODER, _GREEDY, _LIMIT, _leaf, _shape, _mixed, _rng, _record,
                      get_backend, ones, no_grad)
from .modules import Module, Parameter, Linear, Dropout
from .attention import Embedding, scaled_dot_product_attention
from .losses import token_cross_entropy
from .moe import MoE, MoEConfig, Routing

if TYPE_CHECKING:
    from ..streams import StreamTensor


@dataclass(frozen=True, slots=True)
class DecoderConfig:
    vocab_size: int = 256
    context_length: int = 64
    width: int = 64
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    hidden: int = 160
    rope_base: int = 10000
    dropout: float = 0.0
    tie_embeddings: bool = True
    moe: MoEConfig | None = None
    attention: str = "auto"

    def to_dict(self):
        """Keep the original dense checkpoint schema."""
        data = asdict(self)
        if self.moe is None:
            del data["moe"]
        if self.attention == "auto":
            del data["attention"]
        return data

    def __post_init__(self):
        if self.attention not in ("auto", "streaming", "online"):
            raise ValueError("Expected auto, streaming or online decoder attention")
        if isinstance(self.moe, dict):
            object.__setattr__(self, "moe", MoEConfig(**self.moe))
        if self.moe is not None and not isinstance(self.moe, MoEConfig):
            raise TypeError("Expected MoEConfig or None")
        dims = (self.vocab_size, self.context_length, self.width, self.layers, self.heads,
                self.kv_heads, self.hidden, self.rope_base)
        if any(type(n) is not int or n <= 0 for n in dims):
            raise ValueError("Decoder dimensions and RoPE base must be positive integers")
        if self.width % (2 * self.heads) or self.heads % self.kv_heads:
            raise ShapeError("Require even head width and a whole number of query heads per KV head")
        if not 0 <= self.dropout < 1 or self.rope_base >= 2**64:
            raise ValueError("Expected 0 <= dropout < 1 and a uint64 RoPE base")


@overload
def rotary_embedding[*Dims](x: StreamTensor[*Dims], base: int = 10000) -> StreamTensor[*Dims]: ...


@overload
def rotary_embedding[*Dims](x: Tensor[*Dims], base: int = 10000) -> Tensor[*Dims]: ...


def rotary_embedding(x, base=10000):
    from ..streams import StreamTensor
    base = operator.index(base)
    if x.ndim < 2 or x.shape[-1] % 2 or not 0 < base < 2**64:
        raise ShapeError("RoPE expects [..., time, even head width] and a positive uint64 base")
    if isinstance(x, StreamTensor):
        from .._reverse import apply, Op
        return apply(x._stream, Op.ROPE, x.shape, (x,), (x.shape[-2], base, 1.))
    return _op(_ROPE, x.shape, x, axis=base)


@overload
def rms_norm[*Dims](x: StreamTensor[*Dims], weight: StreamTensor | None = None,
                    eps: float = 1e-6) -> StreamTensor[*Dims]: ...


@overload
def rms_norm[*Dims](x: Tensor[*Dims], weight: Tensor | None = None, eps: float = 1e-6) -> Tensor[*Dims]: ...


def rms_norm(x, weight=None, eps=1e-6):
    """Normalize the final axis and optionally apply one learned gain per feature."""
    from ..streams import StreamTensor
    if not x.ndim or (weight is not None and x.shape[-1:] != weight.shape):
        raise ShapeError("RMSNorm needs a feature axis and a matching weight vector")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected positive finite eps")
    if isinstance(x, StreamTensor):
        from .. import _reverse
        return _reverse.rms_norm(x, weight, eps)
    unit = x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    return unit if weight is None else unit * weight


@overload
def swiglu[*Dims](gate: StreamTensor[*Dims], up: StreamTensor[*Dims]) -> StreamTensor[*Dims]: ...


@overload
def swiglu[*Dims](gate: Tensor[*Dims], up: Tensor[*Dims]) -> Tensor[*Dims]: ...


def swiglu(gate, up):
    """Combine two projections with the SiLU gate, preserving their exact shape."""
    from ..devices import require_same_device
    require_same_device(gate, up)
    if gate.shape != up.shape:
        raise ShapeError("SwiGLU needs two matching projections")
    from ..streams import StreamTensor
    if isinstance(gate, StreamTensor):
        from .. import _reverse
        from ..tensor import _compiler
        return _reverse.swiglu(gate, up, _compiler.get())
    return gate.silu() * up


class RMSNorm(Module):
    weight: Tensor

    def __init__(self, width, eps=1e-6):
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected positive finite eps")
        self.weight = Parameter(ones(operator.index(width)))
        self.eps = eps

    def forward(self, x):
        if x.shape[-1:] != self.weight.shape:
            raise ShapeError(f"RMSNorm expected last axis {self.weight.shape[0]}, got {x.shape}")
        return rms_norm(x, self.weight, self.eps)


class SwiGLU(Module):
    def __init__(self, width, hidden):
        self.gate = Linear(width, hidden, bias=False)
        self.up = Linear(width, hidden, bias=False)
        self.down = Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(swiglu(self.gate(x), self.up(x)))


class GroupedQueryAttention(Module):
    """Broadcast one K/V head per group, without explicitly repeating K and V."""
    def __init__(self, config: DecoderConfig):
        self.config = config
        d = config.width
        self.head_dim = d // config.heads
        kv = self.head_dim * config.kv_heads
        self.q = Linear(d, d, bias=False)
        self.k = Linear(d, kv, bias=False)
        self.v = Linear(d, kv, bias=False)
        self.out = Linear(d, d, bias=False)

    def _project(self, x):
        batch, steps, _ = x.shape
        cfg = self.config
        heads = cfg.kv_heads
        d = self.head_dim

        def split(proj, groups):
            return proj(x).reshape(batch, steps, heads * groups, d).transpose(1, 2).reshape(
                batch, heads, groups, steps, d)

        return split(self.q, cfg.heads // heads), split(self.k, 1), split(self.v, 1)

    def _merge(self, attended):
        batch, steps = attended.shape[0], attended.shape[-2]
        merged = attended.reshape(batch, self.config.heads, steps, self.head_dim).transpose(1, 2)
        return self.out(merged.reshape(batch, steps, self.config.width))

    @check_shapes
    def forward[B, T, D](self, x: Tensor[B, T, D], *, key_padding_mask: Tensor[B, T] | None = None
                          ) -> Tensor[B, T, D]:
        cfg = self.config
        q, k, v = self._project(x)
        q = rotary_embedding(q, cfg.rope_base)
        k = rotary_embedding(k, cfg.rope_base)
        attended = scaled_dot_product_attention(q, k, v, is_causal=True, key_padding_mask=key_padding_mask,
                                                implementation=cfg.attention)
        return self._merge(attended)


class DecoderBlock(Module):
    def __init__(self, config: DecoderConfig):
        self.attn_norm = RMSNorm(config.width)
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.width)
        self.ffn = (SwiGLU(config.width, config.hidden) if config.moe is None else
                    MoE(config.width, config.hidden, config.moe))
        self.dropout = Dropout(config.dropout)

    def forward(self, x, *, key_padding_mask=None, routing=None, valid=None):
        y = self.attention(self.attn_norm(x), key_padding_mask=key_padding_mask)
        x = x + self.dropout(y)
        norm = self.ffn_norm(x)
        if routing is not None and isinstance(self.ffn, MoE):
            output, details = self.ffn.forward_with_routing(norm, valid=valid)
            routing.append(details)
        else:
            output = self.ffn(norm)
        return x + self.dropout(output)


def _stock(module, expected):
    return type(module) is expected and "forward" not in vars(module)


class CausalLM(Module):
    """Batch-first decoder. The target at [b,t] is the token following input [b,t]."""
    def __init__(self, config: DecoderConfig, *, checkpoint_blocks: bool = False):
        self.config = config
        if type(checkpoint_blocks) is not bool:
            raise TypeError("checkpoint_blocks must be a bool")
        if config.moe is not None and checkpoint_blocks:
            raise ValueError("Block replay is currently available for dense decoders only")
        self.checkpoint_blocks = checkpoint_blocks
        self.embedding = Embedding(config.vocab_size, config.width, std=0.02)
        self.blocks = [DecoderBlock(config) for _ in range(config.layers)]
        self.norm = RMSNorm(config.width)
        self.head = None if config.tie_embeddings else Linear(config.width, config.vocab_size, bias=False)

    def _decoder_parameters(self):
        """Lower the built-in tied decoder only. Custom modules keep their own forward."""
        if self.config.moe is not None or self.head is not None or get_backend() not in ("reference", "parallel", "accelerate"):
            return None
        return self._stock_parameters()

    def _stock_parameters(self):
        """Check decoder structure independently of the active execution context."""
        cfg = self.config
        if (len(self.blocks) != cfg.layers or not _stock(self.embedding, Embedding)
                or not _stock(self.norm, RMSNorm) or self.norm.eps != 1e-6
                or self.embedding.weight.shape != (cfg.vocab_size, cfg.width)
                or self.norm.weight.shape != (cfg.width,)):
            return None
        d = cfg.width
        kv = (d // cfg.heads) * cfg.kv_heads
        sizes = ((d, d), (kv, d), (kv, d), (d, d), (cfg.hidden, d), (cfg.hidden, d), (d, cfg.hidden))
        params = [self.embedding.weight]
        for block in self.blocks:
            if not _stock(block, DecoderBlock):
                return None
            a, f, drop = block.attention, block.ffn, block.dropout
            if (not _stock(a, GroupedQueryAttention) or a.config != cfg
                    or a.head_dim != cfg.width // cfg.heads or not _stock(f, SwiGLU if cfg.moe is None else MoE)
                    or not _stock(drop, Dropout) or drop.p != cfg.dropout or drop.training != self.training
                    or not _stock(block.attn_norm, RMSNorm) or block.attn_norm.eps != 1e-6
                    or not _stock(block.ffn_norm, RMSNorm) or block.ffn_norm.eps != 1e-6
                    or block.attn_norm.weight.shape != (d,) or block.ffn_norm.weight.shape != (d,)):
                return None
            projections = list(zip((a.q, a.k, a.v, a.out), sizes[:4], strict=True))
            if cfg.moe is not None:
                if (not isinstance(f, MoE) or f.config != cfg.moe or f.width != d or f.hidden != cfg.hidden
                        or len(f.experts) != cfg.moe.experts or len(f.shared) != cfg.moe.shared_experts):
                    return None
                projections.append((f.router, (cfg.moe.experts, d)))
                experts = f.experts + f.shared
            else:
                experts = [f]
            for expert in experts:
                if not isinstance(expert, SwiGLU) or not _stock(expert, SwiGLU):
                    return None
                projections.extend(zip((expert.gate, expert.up, expert.down), sizes[4:], strict=True))
            for proj, size in projections:
                if not _stock(proj, Linear) or proj.bias is not None or proj.weight.shape != size:
                    return None
            params.extend((block.attn_norm.weight, a.q.weight, a.k.weight, a.v.weight, a.out.weight,
                           block.ffn_norm.weight))
            params.extend(proj.weight for proj, _ in projections[4:])
        params.append(self.norm.weight)
        return params

    def _decoder(self, ids):
        params = self._decoder_parameters()
        if params is None:
            return None
        if ids.requires_grad:
            raise ValueError("Expected untracked indices")
        cfg = self.config
        d = cfg.width
        _shape((*ids.shape, max(d, cfg.hidden)))
        p = cfg.dropout if self.training else 0.0
        bits = int.from_bytes(struct.pack("<f", p), "little")
        seeds = tuple(_rng.getrandbits(64) for _ in range(2 * cfg.layers)) if p else (0,) * (2 * cfg.layers)
        precision = {False: 0, "float16": 1, "bfloat16": 2}[_mixed.get()]
        bits |= precision << 32
        bits |= {"auto": 0, "online": 1, "streaming": 2}[cfg.attention] << 34
        code = _CHECKPOINT_DECODER if self.training and self.checkpoint_blocks else _DECODER
        return _op(code, _shape((*ids.shape, cfg.vocab_size)), ids, *params,
                   axis=(cfg.heads, cfg.kv_heads, cfg.rope_base, bits, *seeds))

    @check_shapes
    def forward[B, T](self, ids: Tensor[B, T], *, key_padding_mask: Tensor[B, T] | None = None
                      ) -> Tensor[B, T, int]:
        if ids.shape[1] > self.config.context_length:
            raise ShapeError(f"Sequence length {ids.shape[1]} exceeds context {self.config.context_length}")
        if key_padding_mask is None:
            logits = self._decoder(ids)
            if logits is not None:
                return logits
        if self.training and self.checkpoint_blocks:
            raise ValueError("Checkpointing requires the built-in tied CPU decoder without a padding mask")
        return self._blocks(ids, key_padding_mask)

    def _blocks(self, ids, key_padding_mask, routing=None, valid=None):
        x = self.embedding(ids)
        for block in self.blocks:
            if routing is None:
                x = block(x, key_padding_mask=key_padding_mask)
            else:
                x = block(x, key_padding_mask=key_padding_mask, routing=routing, valid=valid)
        x = self.norm(x)
        return x @ self.embedding.weight.T if self.head is None else self.head(x)

    def forward_with_routing(self, ids: Tensor, *, key_padding_mask: Tensor | None = None,
                             targets: Tensor | None = None) -> tuple[Tensor, tuple[Routing, ...]]:
        """Return logits and per-layer routing tensors without retaining graphs on the model."""
        if self.config.moe is None:
            raise ValueError("Routing requires a decoder configured with MoE")
        if ids.ndim != 2 or ids.shape[1] > self.config.context_length:
            raise ShapeError("Expected [batch, time] inputs within the context length")
        for field in (key_padding_mask, targets):
            if field is not None and (field.shape != ids.shape or field.requires_grad):
                raise ShapeError("Expected untracked masks and targets matching the input shape")
        valid = None
        if key_padding_mask is not None or targets is not None:
            flags = array("f", [1.]) * ids.numel()
            if key_padding_mask is not None:
                for i, value in enumerate(key_padding_mask._read()):
                    if value not in (0, 1):
                        raise ValueError("Expected a binary padding mask")
                    if value:
                        flags[i] = 0.
            if targets is not None:
                for i, label in enumerate(targets._read()):
                    if label == -100:
                        flags[i] = 0.
            valid = _leaf(ids.shape, flags)
        details: list[Routing] = []
        logits = self._blocks(ids, key_padding_mask, details, valid)
        return logits, tuple(details)

    @check_shapes
    def loss[B, T](self, ids: Tensor[B, T], targets: Tensor[B, T], *,
                   key_padding_mask: Tensor[B, T] | None = None) -> Tensor[()]:
        if self.config.moe is not None and not self.training and not _record.get():
            with _record.set(True):
                logits = self(ids, key_padding_mask=key_padding_mask)
            return token_cross_entropy(logits, targets)
        if self.config.moe is not None and self.training:
            logits, routes = self.forward_with_routing(ids, key_padding_mask=key_padding_mask, targets=targets)
            ce = token_cross_entropy(logits, targets)
            auxiliary = routes[0].auxiliary_loss
            for route in routes[1:]:
                auxiliary = auxiliary + route.auxiliary_loss
            return ce + auxiliary / len(routes)
        # Keep logits inside the tape even in no_grad. Materialize only the
        # scalar loss, and preserve custom forward implementations.
        if (not _record.get() and key_padding_mask is None and _stock(self, CausalLM)
                and ids.shape[1] <= self.config.context_length):
            with _record.set(True):
                logits = self._decoder(ids)
            if logits is not None:
                return token_cross_entropy(logits, targets)
        return token_cross_entropy(self(ids, key_padding_mask=key_padding_mask), targets)

    def generate_batch(self, prompts, max_new_tokens, *, temperature=0.0, top_k=None, seed=None,
                       eos_id=None, max_batch_size=8, page_size=16, num_pages=None, max_batch_tokens=None, device=None,
                       share_prefix=True, kv_dtype: Literal["float32", "float16"] = "float32"):
        """Generate in prompt order using one continuously refilled page pool."""
        from ..inference import generate_batch
        return generate_batch(self, prompts, max_new_tokens, temperature=temperature, top_k=top_k,
                              seed=seed, eos_id=eos_id, max_batch_size=max_batch_size, page_size=page_size,
                              num_pages=num_pages, max_batch_tokens=max_batch_tokens, device=device,
                              share_prefix=share_prefix, kv_dtype=kv_dtype)

    def generate(self, prompt, max_new_tokens, *, temperature=0.0, top_k=None, seed=None, eos_id=None, paged=False,
                 device=None, kv_dtype: Literal["float32", "float16"] = "float32"):
        """Return one prompt plus generated IDs. Zero temperature selects the most likely token."""
        tokens = [operator.index(i) for i in prompt]
        steps = operator.index(max_new_tokens)
        vocab = self.config.vocab_size
        if not tokens or any(i < 0 or i >= vocab for i in tokens):
            raise ValueError("Expected nonempty in-vocabulary prompt IDs")
        if steps < 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Expected nonnegative steps and finite nonnegative temperature")
        k = vocab if top_k is None else operator.index(top_k)
        if not 1 <= k <= vocab or (eos_id is not None and not 0 <= eos_id < vocab):
            raise ValueError("Invalid top_k or EOS token")
        if type(paged) is not bool:
            raise TypeError("paged must be a bool")
        if paged or device is not None or kv_dtype != "float32":
            return self.generate_batch([tokens], steps, temperature=temperature, top_k=k, seed=seed, eos_id=eos_id,
                                       device=device, kv_dtype=kv_dtype)[0]
        rng = random.Random(seed)
        modes = [(m, m.training) for m in self.modules()]
        try:
            self.eval()
            with no_grad():
                if (not _mixed.get() and self.config.attention == "auto" and temperature == 0 and 0 < steps <= _LIMIT and _stock(self, CausalLM)
                        and (eos_id is None or type(eos_id) is int)):
                    params = self._decoder_parameters()
                    if params is not None:
                        cfg = self.config
                        window = tokens[-cfg.context_length:]
                        ids = _leaf((1, len(window)), array("f", window))
                        # Only allocate positions that can actually be used.
                        capacity = min(cfg.context_length, len(window) + steps - 1)
                        axis = (cfg.heads, cfg.kv_heads, cfg.rope_base, 0,
                                capacity, steps, vocab if eos_id is None else eos_id)
                        generated = _op(_GREEDY, (steps,), ids, *params, axis=axis)
                        for token in generated._read():
                            if token < 0:  # unused positions after EOS
                                break
                            tokens.append(int(token))
                        return tokens
                for _ in range(steps):
                    window = tokens[-self.config.context_length:]
                    context = _leaf((1, len(window)), array("f", window))
                    scores = self(context)._read()[-vocab:]
                    if not all(map(math.isfinite, scores)):
                        raise ValueError("Nonfinite generation logits")
                    choice = _sample_token(scores, temperature, k, rng)
                    tokens.append(choice)
                    if choice == eos_id:
                        break
        finally:
            for module, mode in modes:
                module.training = mode
        return tokens


def _sample_token(scores, temperature, k, rng):
    vocab = range(len(scores))
    if temperature == 0:
        return max(vocab, key=scores.__getitem__)
    order = sorted(vocab, key=scores.__getitem__, reverse=True)[:k]
    peak = scores[order[0]]
    probs = [math.exp((scores[i] - peak) / temperature) for i in order]
    return rng.choices(order, weights=probs, k=1)[0]
