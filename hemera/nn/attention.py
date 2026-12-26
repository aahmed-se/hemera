"""Embeddings, normalization and attention."""
import math
import operator

from ..tensor import Tensor, _op, _shape, _as_tensor, zeros, ones, randn, _CAUSAL, _MASK_KEYS, _ATTENTION, _broadcast
from .modules import Linear, Module, Parameter


class Embedding(Module):
    weight: Tensor

    def __init__(self, num_embeddings, embedding_dim, *, std=1.0):
        weights = randn(num_embeddings, embedding_dim)
        self.weight = Parameter(weights if std == 1.0 else weights * std)

    def forward(self, ids):
        return self.weight.gather_rows(ids)


def layer_norm(x, eps=1e-5):
    if x.ndim == 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected a feature dimension and positive finite eps")
    centered = x - x.mean(-1, keepdim=True)
    variance = centered.square().mean(-1, keepdim=True)
    return centered * (variance + eps).rsqrt()


class LayerNorm(Module):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        self.width, = _shape(normalized_shape)
        self.eps = eps
        self.weight = Parameter(ones(self.width)) if elementwise_affine else None
        self.bias = Parameter(zeros(self.width)) if elementwise_affine else None

    def forward(self, x):
        if not x.ndim or x.shape[-1] != self.width:
            raise ValueError("Expected the configured feature width")
        norm = layer_norm(x, self.eps)
        return norm if self.weight is None else norm * self.weight + self.bias


def _attention_weights(q, k, is_causal, key_padding_mask=None):
    if q.ndim < 2 or k.ndim < 2:
        raise ValueError("Expected query and key sequences")
    scores = (q @ k.mT) * (1 / math.sqrt(q.shape[-1]))
    if is_causal:
        scores = _op(_CAUSAL, scores.shape, scores)
    if key_padding_mask is not None:
        mask = _as_tensor(key_padding_mask)
        if (scores.ndim < 3 or mask.requires_grad or
                mask.shape != (scores.shape[0], scores.shape[-1])):
            raise ValueError("Expected an untracked [batch, keys] padding mask")
        scores = _op(_MASK_KEYS, scores.shape, scores, mask)
    return scores.softmax()


def scaled_dot_product_attention(query, key, value, *, is_causal=False, key_padding_mask=None,
                                 implementation="auto"):
    """Auto-select a bounded implementation or request online, streaming or dense.

    Stream inputs use FP32 matrices without a padding mask. The online mode
    bounds both tile axes and auto retains the query-only streaming path.
    """
    from ..streams import StreamTensor
    if any(isinstance(x, StreamTensor) for x in (query, key, value)):
        from .._stream_attention import attention
        if implementation not in ("auto", "streaming", "online") or key_padding_mask is not None:
            raise ValueError("Streams support auto, streaming or online attention without a padding mask")
        return attention(query, key, value, is_causal, implementation)
    if min(query.ndim, key.ndim, value.ndim) < 2:
        raise ValueError("Expected query, key and value sequences")
    if query.shape[-1] != key.shape[-1] or key.shape[-2] != value.shape[-2]:
        raise ValueError("Attention requires matching Q/K widths and K/V sequence lengths")
    if implementation == "dense":
        return _attention_weights(query, key, is_causal, key_padding_mask) @ value
    if implementation not in ("auto", "streaming", "online"):
        raise ValueError("Expected auto, streaming, online or dense attention")
    batch = _broadcast(_broadcast(query.shape[:-2], key.shape[:-2]), value.shape[:-2])
    shape = _shape((*batch, query.shape[-2], value.shape[-1]))
    operands = [query, key, value]
    if key_padding_mask is not None:
        mask = _as_tensor(key_padding_mask)
        if not batch or mask.requires_grad or mask.shape != (batch[0], key.shape[-2]):
            raise ValueError("Expected an untracked [batch, keys] padding mask")
        operands.append(mask)
    code = {"auto": _ATTENTION, "online": 44, "streaming": 45}[implementation]
    return _op(_ATTENTION, shape, *operands, axis=(code, int(bool(is_causal))))


class MultiheadAttention(Module):
    """Batch-first attention with separate learned Q, K, V and output projections."""
    def __init__(self, embed_dim, num_heads, bias=True, batch_first=True):
        self.width = operator.index(embed_dim)
        self.heads = operator.index(num_heads)
        if self.heads <= 0 or self.width <= 0 or self.width % self.heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.batch_first = batch_first
        self.q_proj = Linear(self.width, self.width, bias)
        self.k_proj = Linear(self.width, self.width, bias)
        self.v_proj = Linear(self.width, self.width, bias)
        self.out_proj = Linear(self.width, self.width, bias)

    def _split(self, proj, x):
        if x.ndim != 3 or x.shape[-1] != self.width:
            raise ValueError("Expected rank-three attention input with matching embed_dim")
        if not self.batch_first:
            x = x.transpose(0, 1)
        return proj(x).reshape(*x.shape[:2], self.heads, self.width // self.heads).transpose(1, 2)

    def forward(self, query, key, value, *, need_weights=True, is_causal=False, key_padding_mask=None):
        q, k, v = self._split(self.q_proj, query), self._split(self.k_proj, key), self._split(self.v_proj, value)
        if q.shape[0] != k.shape[0] or k.shape != v.shape:
            raise ValueError("Attention requires matching batch sizes and key/value lengths")
        if need_weights:
            weights = _attention_weights(q, k, is_causal, key_padding_mask)
            attended = weights @ v
        else:
            weights = None
            attended = scaled_dot_product_attention(q, k, v, is_causal=is_causal, key_padding_mask=key_padding_mask)
        merged = attended.transpose(1, 2).reshape(q.shape[0], q.shape[2], self.width)
        out = self.out_proj(merged)
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, weights.mean(1) if weights is not None else None


class TransformerEncoderLayer(Module):
    """Post-norm residual attention and a two-layer ReLU feed-forward block."""
    def __init__(self, d_model, nhead, dim_feedforward=None, batch_first=True):
        hidden = 4 * d_model if dim_feedforward is None else dim_feedforward
        self.self_attn = MultiheadAttention(d_model, nhead, batch_first=batch_first)
        self.linear1, self.linear2 = Linear(d_model, hidden), Linear(hidden, d_model)
        self.norm1, self.norm2 = LayerNorm(d_model), LayerNorm(d_model)

    def forward(self, src, *, is_causal=False, key_padding_mask=None):
        y, _ = self.self_attn(src, src, src, need_weights=False, is_causal=is_causal,
                              key_padding_mask=key_padding_mask)
        x = self.norm1(src + y)
        return self.norm2(x + self.linear2(self.linear1(x).relu()))
