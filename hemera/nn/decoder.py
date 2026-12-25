"""Decoder-only model for next-token prediction. All tensor math runs in Blood."""
from dataclasses import dataclass
import math
import operator
import random

from ..shapes import ShapeError, check_shapes
from ..tensor import Tensor, _op, _ROPE, ones, tensor, no_grad
from .modules import Module, Parameter, Linear, Dropout
from .attention import Embedding, scaled_dot_product_attention
from .losses import token_cross_entropy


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

    def __post_init__(self):
        dims = (self.vocab_size, self.context_length, self.width, self.layers, self.heads,
                self.kv_heads, self.hidden, self.rope_base)
        if any(type(n) is not int or n <= 0 for n in dims):
            raise ValueError("Decoder dimensions and RoPE base must be positive integers")
        if self.width % (2 * self.heads) or self.heads % self.kv_heads:
            raise ShapeError("Require even head width and a whole number of query heads per KV head")
        if not 0 <= self.dropout < 1 or self.rope_base >= 2**64:
            raise ValueError("Expected 0 <= dropout < 1 and a uint64 RoPE base")


def rotary_embedding(x, base=10000):
    base = operator.index(base)
    if x.ndim < 2 or x.shape[-1] % 2 or not 0 < base < 2**64:
        raise ShapeError("RoPE expects [..., time, even head width] and a positive uint64 base")
    return _op(_ROPE, x.shape, x, axis=base)


class RMSNorm(Module):
    def __init__(self, width, eps=1e-6):
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected positive finite eps")
        self.weight = Parameter(ones(operator.index(width)))
        self.eps = eps

    def forward(self, x):
        if x.shape[-1:] != self.weight.shape:
            raise ShapeError(f"RMSNorm expected last axis {self.weight.shape[0]}, got {x.shape}")
        return x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt() * self.weight


class SwiGLU(Module):
    def __init__(self, width, hidden):
        self.gate = Linear(width, hidden, bias=False)
        self.up = Linear(width, hidden, bias=False)
        self.down = Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(self.gate(x).silu() * self.up(x))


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

    @check_shapes
    def forward[B, T, D](self, x: Tensor[B, T, D], *, key_padding_mask: Tensor[B, T] | None = None
                          ) -> Tensor[B, T, D]:
        batch, steps, width = x.shape
        cfg = self.config
        heads = cfg.kv_heads
        d = self.head_dim

        def split(proj, groups):
            return proj(x).reshape(batch, steps, heads * groups, d).transpose(1, 2).reshape(
                batch, heads, groups, steps, d)

        q = rotary_embedding(split(self.q, cfg.heads // heads), cfg.rope_base)
        k = rotary_embedding(split(self.k, 1), cfg.rope_base)
        v = split(self.v, 1)
        attended = scaled_dot_product_attention(q, k, v, is_causal=True, key_padding_mask=key_padding_mask)
        merged = attended.reshape(batch, cfg.heads, steps, d).transpose(1, 2)
        return self.out(merged.reshape(batch, steps, width))


class DecoderBlock(Module):
    def __init__(self, config: DecoderConfig):
        self.attn_norm = RMSNorm(config.width)
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.width)
        self.ffn = SwiGLU(config.width, config.hidden)
        self.dropout = Dropout(config.dropout)

    def forward(self, x, *, key_padding_mask=None):
        y = self.attention(self.attn_norm(x), key_padding_mask=key_padding_mask)
        x = x + self.dropout(y)
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


class CausalLM(Module):
    """Batch-first decoder. The target at [b,t] is the token following input [b,t]."""
    def __init__(self, config: DecoderConfig):
        self.config = config
        self.embedding = Embedding(config.vocab_size, config.width, std=0.02)
        self.blocks = [DecoderBlock(config) for _ in range(config.layers)]
        self.norm = RMSNorm(config.width)
        self.head = None if config.tie_embeddings else Linear(config.width, config.vocab_size, bias=False)

    @check_shapes
    def forward[B, T](self, ids: Tensor[B, T], *, key_padding_mask: Tensor[B, T] | None = None
                      ) -> Tensor[B, T, int]:
        if ids.shape[1] > self.config.context_length:
            raise ShapeError(f"Sequence length {ids.shape[1]} exceeds context {self.config.context_length}")
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        return x @ self.embedding.weight.T if self.head is None else self.head(x)

    @check_shapes
    def loss[B, T](self, ids: Tensor[B, T], targets: Tensor[B, T], *,
                   key_padding_mask: Tensor[B, T] | None = None) -> Tensor[()]:
        return token_cross_entropy(self(ids, key_padding_mask=key_padding_mask), targets)

    def generate(self, prompt, max_new_tokens, *, temperature=0.0, top_k=None, seed=None, eos_id=None):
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
        rng = random.Random(seed)
        modes = [(m, m.training) for m in self.modules()]
        try:
            self.eval()
            with no_grad():
                for _ in range(steps):
                    context = tensor([tokens[-self.config.context_length:]])
                    scores = self(context)._read()[-vocab:]
                    if not all(map(math.isfinite, scores)):
                        raise ValueError("Nonfinite generation logits")
                    order = sorted(range(vocab), key=scores.__getitem__, reverse=True)[:k]
                    choice = order[0]
                    if temperature > 0:
                        probs = [math.exp((scores[i] - scores[choice]) / temperature) for i in order]
                        choice = rng.choices(order, weights=probs, k=1)[0]
                    tokens.append(choice)
                    if choice == eos_id:
                        break
        finally:
            for module, mode in modes:
                module.training = mode
        return tokens
