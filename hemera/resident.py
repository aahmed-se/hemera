"""Dense and low-rank decoder training on a single explicit execution stream."""

from ._grouped_attention import GroupedAttention
from ._reverse import Op, apply, token_loss
from .dtypes import float32, int32
from .nn import AdapterLM, CausalLM, Linear, rms_norm
from .nn.adapters import _save_adapter, _Spec
from .nn.decoder import _stock
from .shapes import ShapeError
from .streams import PackedProjection, Stream, StreamTensor
from .tensor import Tensor, _shape


class ResidentLM:
    """Train a dense CausalLM or only an AdapterLM's A/B matrices on a caller-owned stream.

    Pass integer handles made with stream.tokens(). The logits, loss, gradients
    and optimizer slots stay on that stream. state_dict() explicitly downloads
    trainable weights in the source model's parameter order.
    """

    def __init__(self, model: CausalLM, stream: Stream, *, tile_rows: int = 32):
        if not isinstance(stream, Stream) or type(model) not in (CausalLM, AdapterLM):
            raise TypeError("Expected a CausalLM or AdapterLM and a Stream")
        if type(tile_rows) is not int or tile_rows < 1:
            raise ValueError("Expected a positive attention tile size")
        cfg = model.config
        self.config = cfg
        self.stream = stream
        self._tile_rows = tile_rows
        self._plan: GroupedAttention | None = None
        self._spec: _Spec | None = None
        self._packed: dict[str, PackedProjection] = {}
        self._frozen: dict[str, StreamTensor] = {}
        self._weights: dict[str, StreamTensor]
        if isinstance(model, AdapterLM):
            from ._resident_adapter import snapshot

            if cfg.attention == "online":
                raise ValueError("Resident adapters require tiled attention")
            self._frozen, self._packed = snapshot(model, stream)
            self._spec = model._spec
            self._weights = {name: stream.parameter(p.detach()) for name, p in model.named_parameters()}
            return
        if cfg.moe is not None or cfg.dropout or model.checkpoint_blocks or cfg.attention == "online":
            raise ValueError(
                "Resident training requires a dense decoder with dropout=0, tiled attention and no block checkpointing"
            )
        params = model._stock_parameters()
        head = model.head
        if (
            params is None
            or "forward" in vars(model)
            or cfg.tie_embeddings != (head is None)
            or (
                head is not None
                and (
                    not _stock(head, Linear)
                    or head.bias is not None
                    or head.weight.shape != (cfg.vocab_size, cfg.width)
                )
            )
        ):
            raise ValueError("Expected standard CausalLM layers")
        if head is not None:
            params.append(head.weight)
        named = dict(model.named_parameters())
        if (
            len(named) != len(params)
            or set(named.values()) != set(params)
            or any(p.dtype != float32 for p in params)
        ):
            raise ValueError("Expected distinct FP32 parameters with optional tied embeddings")
        self._weights = {name: stream.parameter(p.detach()) for name, p in named.items()}

    def adapter_metadata(self):
        return self._spec.metadata() if self._spec is not None else None

    def save_adapter(self, path):
        """Export only A and B, using the same base fingerprint as AdapterLM."""
        if self._spec is None:
            raise ValueError("Expected a resident AdapterLM")
        _save_adapter(path, self.state_dict(), self.adapter_metadata())

    def storage_report(self):
        """Persistent model buffers, excluding optimizer slots and temporary allocations."""
        dense = sum(t.nbytes for t in self._frozen.values())
        packed = sum(t.nbytes for t in self._packed.values())
        trainable = sum(t.nbytes for t in self.parameters())
        return dict(
            frozen_fp32_bytes=dense,
            packed_bytes=packed,
            base_bytes=dense + packed,
            trainable_bytes=trainable,
            trainable_parameters=trainable // 4,
            total_bytes=dense + packed + trainable,
        )

    def _project(self, x, path):
        weights = self._frozen or self._weights
        packed = self._packed.get(path)
        if packed is not None:
            base = packed.linear(x)
        else:
            base = x.matmul(weights[path + ".weight"], transpose_right=True)
        if self._spec is None or path + ".lora_a" not in self._weights:
            return base
        low = x.matmul(self._weights[path + ".lora_a"], transpose_right=True)
        delta = low.matmul(self._weights[path + ".lora_b"], transpose_right=True)
        return base + delta * (self._spec.alpha / self._spec.rank)

    def named_parameters(self):
        return iter(self._weights.items())

    def parameters(self):
        return iter(self._weights.values())

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def state_dict(self):
        """Download independent snapshots for export or checkpointing."""
        pending = {name: p.cpu_async() for name, p in self.named_parameters()}
        return {name: event.wait() for name, event in pending.items()}

    def load_state_dict(self, state):
        """Validate every tensor before replacing any live parameter buffer."""
        if set(state) != set(self._weights):
            raise ValueError("State keys must match the model's named parameters")
        for name, p in self.named_parameters():
            p._check_live()
            t = state[name]
            if not isinstance(t, Tensor) or t.shape != p.shape or t.dtype != float32:
                raise ValueError(f"Expected an FP32 host tensor of shape {p.shape} for {name}")
        pending = [(p, self.stream.upload(state[name].detach())) for name, p in self.named_parameters()]
        self.stream.synchronize()
        for p, new in pending:
            p._adopt(new)
            p.zero_grad()

    def _validate(self, x, labels=False):
        if not isinstance(x, StreamTensor) or x._stream is not self.stream or x.dtype != int32:
            raise ValueError("Use stream.tokens() on the model's stream")
        x._check_live()
        if x.ndim != 2 or x.shape[1] > self.config.context_length:
            raise ShapeError("Expected [batch, time] IDs within context length")
        if (
            x._slot.max_id >= self.config.vocab_size
            or not x._slot.valid_tokens
            or (not labels and x._slot.valid_tokens != x.numel())
        ):
            raise ValueError("Expected valid token IDs. Only targets may contain -100")

    def __call__[B, T](self, ids: StreamTensor[B, T]) -> StreamTensor[B, T, int]:
        self._validate(ids)
        batch, time = ids.shape
        cfg = self.config
        for size in (cfg.width, cfg.hidden, cfg.vocab_size):
            _shape((batch, time, size))
        if self._plan is None or (self._plan.batch, self._plan.time) != (batch, time):
            self._plan = GroupedAttention(self.stream, cfg, batch, time, self._tile_rows)
        weights = self._frozen or self._weights
        table = weights["embedding.weight"]
        x = table.gather_rows(ids)
        for i in range(cfg.layers):
            prefix = f"blocks.{i}."

            def project(value, layer):
                return self._project(value, prefix + layer)

            norm = rms_norm(x, weights[prefix + "attn_norm.weight"])
            attention = self._plan(
                project(norm, "attention.q"), project(norm, "attention.k"), project(norm, "attention.v")
            )
            x = x + project(attention, "attention.out")
            norm = rms_norm(x, weights[prefix + "ffn_norm.weight"])
            gate, up = project(norm, "ffn.gate"), project(norm, "ffn.up")
            fused = apply(self.stream, Op.SWIGLU, gate.shape, (gate, up))
            x = x + project(fused, "ffn.down")
        final = rms_norm(x, weights["norm.weight"])
        return final.matmul(weights.get("head.weight", table), transpose_right=True)

    def loss[B, T](self, ids: StreamTensor[B, T], targets: StreamTensor[B, T]) -> StreamTensor[()]:
        self._validate(targets, labels=True)
        self._validate(ids)
        if targets.shape != ids.shape:
            raise ShapeError("Expected one label per input token")
        return token_loss(self(ids), targets)
