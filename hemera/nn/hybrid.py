"""Trainable state-space and hybrid language models on the host tape."""
from dataclasses import asdict, dataclass

from ..shapes import ShapeError, check_shapes
from ..tensor import Tensor, _CAUSAL_OFFSET, _ROPE_OFFSET, _op
from .attention import Embedding, scaled_dot_product_attention
from .decoder import DecoderConfig, GroupedQueryAttention, RMSNorm, SwiGLU
from .losses import token_cross_entropy
from .modules import Dropout, Linear, Module
from .ssm import Mamba, MambaState, _join_time, _positive


@dataclass(frozen=True, slots=True)
class HybridConfig:
    """Ordered mixers. A layout containing only 'ssm' has no attention cache."""
    layout: tuple[str, ...] = ("ssm", "attention")
    vocab_size: int = 256
    context_length: int = 64
    width: int = 64
    hidden: int = 160
    heads: int = 4
    kv_heads: int = 2
    rope_base: int = 10000
    dropout: float = 0.0
    tie_embeddings: bool = True
    state_size: int = 16
    expand: int = 2
    kernel_size: int = 4
    dt_rank: int | None = None

    def __post_init__(self):
        if isinstance(self.layout, list):
            object.__setattr__(self, "layout", tuple(self.layout))
        if (not isinstance(self.layout, tuple) or "ssm" not in self.layout
                or any(kind not in ("ssm", "attention") for kind in self.layout)):
            raise ValueError("Use at least one ssm layer and optional attention layers")
        _positive(vocab_size=self.vocab_size, context_length=self.context_length, width=self.width,
                  hidden=self.hidden, state_size=self.state_size, expand=self.expand, kernel_size=self.kernel_size,
                  heads=self.heads, kv_heads=self.kv_heads, rope_base=self.rope_base)
        if self.dt_rank is not None:
            _positive(dt_rank=self.dt_rank)
        if type(self.tie_embeddings) is not bool or not 0 <= self.dropout < 1:
            raise ValueError("Expected boolean tie_embeddings and 0 <= dropout < 1")
        if "attention" in self.layout:
            self.attention_config()

    def attention_config(self) -> DecoderConfig:
        return DecoderConfig(vocab_size=self.vocab_size, context_length=self.context_length,
                             width=self.width, layers=len(self.layout), heads=self.heads, kv_heads=self.kv_heads,
                             hidden=self.hidden, rope_base=self.rope_base, dropout=self.dropout,
                             tie_embeddings=self.tie_embeddings)

    def to_dict(self):
        return {**asdict(self), "layout": list(self.layout)}


@dataclass(frozen=True, slots=True)
class AttentionState:
    keys: Tensor
    values: Tensor

    def detach(self) -> AttentionState:
        return AttentionState(self.keys.detach(), self.values.detach())


@dataclass(frozen=True, slots=True)
class HybridState:
    position: int
    layers: tuple[MambaState | AttentionState, ...]

    def detach(self) -> HybridState:
        """Cut gradients at a chunk boundary for truncated backpropagation."""
        return HybridState(self.position, tuple(layer.detach() for layer in self.layers))

    @property
    def nbytes(self) -> int:
        total = 0
        for layer in self.layers:
            if isinstance(layer, AttentionState):
                total += layer.keys.nbytes + layer.values.nbytes
            else:
                total += layer.recurrent.nbytes
                if layer.history is not None:
                    total += layer.history.nbytes
        return total


class _CachedAttention(GroupedQueryAttention):
    def forward_chunk(self, x: Tensor, state: AttentionState | None, offset: int) -> tuple[Tensor, AttentionState]:
        batch, steps, _ = x.shape
        cfg, dim = self.config, self.head_dim
        q, k, v = self._project(x)
        q = _op(_ROPE_OFFSET, q.shape, q, axis=(cfg.rope_base, offset))
        k = _op(_ROPE_OFFSET, k.shape, k, axis=(cfg.rope_base, offset))
        if state is not None:
            expected = (batch, cfg.kv_heads, 1, offset, dim)
            if (not isinstance(state, AttentionState) or not isinstance(state.keys, Tensor)
                    or not isinstance(state.values, Tensor) or state.keys.shape != expected
                    or state.values.shape != expected):
                raise ShapeError("Attention cache does not match batch, heads or position")
            k, v = _join_time(state.keys, k), _join_time(state.values, v)
        if offset and steps > 1:
            # A rectangular chunk can see every prefix key but no future key.
            scores = (q @ k.mT) * (dim ** -0.5)
            y = _op(_CAUSAL_OFFSET, scores.shape, scores, axis=offset).softmax() @ v
        else:
            y = scaled_dot_product_attention(q, k, v, is_causal=not offset)
        return self._merge(y), AttentionState(k, v)


class _HybridBlock(Module):
    def __init__(self, cfg: HybridConfig, kind: str):
        self.norm = RMSNorm(cfg.width)
        self.mixer = (Mamba(cfg.width, cfg.state_size, expand=cfg.expand, kernel_size=cfg.kernel_size,
                            dt_rank=cfg.dt_rank) if kind == "ssm" else _CachedAttention(cfg.attention_config()))
        self.ffn_norm = RMSNorm(cfg.width)
        self.ffn = SwiGLU(cfg.width, cfg.hidden)
        self.dropout = Dropout(cfg.dropout)

    def forward(self, x, state, offset):
        normed = self.norm(x)
        if isinstance(self.mixer, Mamba):
            y, updated = self.mixer.forward_chunk(normed, state)
        else:
            y, updated = self.mixer.forward_chunk(normed, state, offset)
        x = x + self.dropout(y)
        return x + self.dropout(self.ffn(self.ffn_norm(x))), updated


class HybridLM(Module):
    """Batch-first causal decoder. State is returned to the caller and never stored on the model."""

    def __init__(self, config: HybridConfig):
        if not isinstance(config, HybridConfig):
            raise TypeError("HybridLM expects a HybridConfig")
        self.config = config
        self.embedding = Embedding(config.vocab_size, config.width, std=0.02)
        self.blocks = [_HybridBlock(config, kind) for kind in config.layout]
        self.norm = RMSNorm(config.width)
        self.head = None if config.tie_embeddings else Linear(config.width, config.vocab_size, bias=False)

    @check_shapes
    def forward_chunk[B, T](self, ids: Tensor[B, T], state: HybridState | None = None
                            ) -> tuple[Tensor[B, T, int], HybridState]:
        if state is not None and (not isinstance(state, HybridState) or type(state.position) is not int
                                  or state.position <= 0 or len(state.layers) != len(self.blocks)
                                  or any(layer is None for layer in state.layers)):
            raise ShapeError("Invalid decoder state or layer count")
        start = 0 if state is None else state.position
        end = start + ids.shape[1]
        if ids.shape[1] > self.config.context_length or (
                "attention" in self.config.layout and end > self.config.context_length):
            raise ShapeError("Chunk or attention history exceeds the configured context length")
        x = self.embedding(ids)
        updated = []
        for i, block in enumerate(self.blocks):
            x, layer = block(x, None if state is None else state.layers[i], start)
            updated.append(layer)
        x = self.norm(x)
        logits = x @ self.embedding.weight.T if self.head is None else self.head(x)
        return logits, HybridState(end, tuple(updated))

    def forward(self, ids: Tensor) -> Tensor:
        return self.forward_chunk(ids)[0]

    @check_shapes
    def loss[B, T](self, ids: Tensor[B, T], targets: Tensor[B, T]) -> Tensor[()]:
        return token_cross_entropy(self(ids), targets)

    def batcher(self, *, max_sequences: int = 8, max_batch_tokens: int | None = None):
        """Create a continuous batcher with a private state slot per request."""
        from ..inference import ContinuousBatcher
        from .._hybrid_decode import HybridDecodeState
        cache = HybridDecodeState(self, max_sequences)
        return ContinuousBatcher.from_state(cache, max_batch_tokens=max_batch_tokens)

    def generate(self, prompt, max_new_tokens: int, *, temperature=0.0, top_k=None, seed=None, eos_id=None):
        """Sample from cached state, preserving the model's original train/eval mode."""
        from ..inference import _ids
        tokens = _ids(prompt, self.config.vocab_size)
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected nonnegative integer max_new_tokens")
        if not max_new_tokens:
            return tokens
        modes = [(m, m.training) for m in self.modules()]
        try:
            self.eval()
            with self.batcher(max_sequences=1) as batch:
                batch.submit(tokens, max_new_tokens, temperature=temperature, top_k=top_k, seed=seed, eos_id=eos_id)
                while batch:
                    tokens.extend(event.token_id for event in batch.step())
        finally:
            for module, mode in modes:
                module.training = mode
        return tokens
