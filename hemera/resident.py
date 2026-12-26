"""Dense and low-rank decoder training on a single explicit execution stream."""

from ._activation import _force_fp32, activation_type, expand
from ._grouped_attention import GroupedAttention
from ._reverse import Op, apply, checkpoint_block, embedding, token_loss
from .dtypes import DType, float32, int32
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
    trainable weights in the source model's parameter order. Set checkpoint_blocks
    to recompute each block in backward, or omit it to inherit the source setting.
    A compact activation_dtype enables checkpointing and stores the residual
    stream between blocks in that format. All adjoints accumulate in FP32.
    """

    def __init__(
        self,
        model: CausalLM,
        stream: Stream,
        *,
        tile_rows: int = 32,
        checkpoint_blocks: bool | None = None,
        loss_chunk_size: int | None = None,
        activation_dtype: DType | str = float32,
    ):
        if not isinstance(stream, Stream) or type(model) not in (CausalLM, AdapterLM):
            raise TypeError("Expected a CausalLM or AdapterLM and a Stream")
        cfg = model.config
        if checkpoint_blocks is None and activation_dtype == float32:
            checkpoint_blocks = model.checkpoint_blocks
        self._configure(
            cfg,
            stream,
            tile_rows,
            checkpoint_blocks,
            loss_chunk_size,
            activation_dtype,
        )
        if isinstance(model, AdapterLM):
            from ._resident_adapter import snapshot

            if cfg.attention == "online":
                raise ValueError("Resident adapters require tiled attention")
            self._frozen, self._packed = snapshot(model, self._owner)
            self._spec = model._spec
            self._weights = {
                name: self._owner(name).parameter(p.detach()) for name, p in model.named_parameters()
            }
            return
        if cfg.moe is not None or cfg.dropout or cfg.attention == "online":
            raise ValueError("Resident training requires a dense decoder with dropout=0 and tiled attention")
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
        self._weights = {name: self._owner(name).parameter(p.detach()) for name, p in named.items()}

    def _configure(self, cfg, stream, tile_rows, checkpoint_blocks, loss_chunk_size, activation_dtype):
        self._activation_dtype = activation_type(activation_dtype)
        if checkpoint_blocks is None:
            checkpoint_blocks = self._activation_dtype != float32
        if self._activation_dtype != float32 and checkpoint_blocks is False:
            raise ValueError("Compact activation storage requires block checkpointing")
        if type(tile_rows) is not int or tile_rows < 1:
            raise ValueError("Expected a positive attention tile size")
        if type(checkpoint_blocks) is not bool:
            raise TypeError("checkpoint_blocks must be a bool")
        if loss_chunk_size is not None and (type(loss_chunk_size) is not int or loss_chunk_size < 1):
            raise ValueError("Expected a positive loss chunk size in tokens")
        self.loss_chunk_size = loss_chunk_size
        self.checkpoint_blocks = checkpoint_blocks
        self.config = cfg
        self.stream = stream
        self._tile_rows = tile_rows
        self._plan: GroupedAttention | None = None
        self._spec: _Spec | None = None
        self._packed: dict[str, PackedProjection] = {}
        self._frozen: dict[str, StreamTensor] = {}
        self._weights: dict[str, StreamTensor]
        self._block_buffers: list[tuple[StreamTensor, ...]] | None = None

    @property
    def activation_dtype(self) -> DType:
        """Storage of block boundaries and inter-stage payloads, independent of matmul precision."""
        return self._activation_dtype

    def _storage_dtype(self):
        return float32 if _force_fp32.get() else self.activation_dtype

    def _owner(self, name):
        return self.stream

    @property
    def input_stream(self):
        return self.stream

    @property
    def output_stream(self):
        return self.stream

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
        pending = [(p, p._stream.upload(state[name].detach())) for name, p in self.named_parameters()]
        for stream in {p._stream for p, _ in pending}:
            stream.synchronize()
        for p, new in pending:
            p._adopt(new)
            p.zero_grad()

    def _validate(self, x, labels=False):
        stream = self.output_stream if labels else self.input_stream
        if not isinstance(x, StreamTensor) or x._stream is not stream or x.dtype != int32:
            raise ValueError("Use tokens() on the model's output stream for labels and input stream for IDs")
        x._check_live()
        if x.ndim != 2 or x.shape[1] > self.config.context_length:
            raise ShapeError("Expected [batch, time] IDs within context length")
        if (
            x._slot.max_id >= self.config.vocab_size
            or not x._slot.valid_tokens
            or (not labels and x._slot.valid_tokens != x.numel())
        ):
            raise ValueError("Expected valid token IDs. Only targets may contain -100")

    def _buffers(self, index):
        # Cache references, never copies. Optimizer updates adopt new slots on
        # the same handles, so version checks still see every replacement.
        if self._block_buffers is None:
            groups: list[list[StreamTensor]] = [[] for _ in range(self.config.layers)]
            for weights in (self._weights, self._frozen):
                for name, tensor in weights.items():
                    if name.startswith("blocks."):
                        groups[int(name.split(".")[1])].append(tensor)
            for name, packed in self._packed.items():
                groups[int(name.split(".")[1])].extend((packed._codes, packed._scales))
            self._block_buffers = [tuple(group) for group in groups]
        return self._block_buffers[index]

    def _block(self, i, plan, x):
        weights = self._frozen or self._weights
        prefix = f"blocks.{i}."

        def project(value, layer):
            return self._project(value, prefix + layer)

        norm = rms_norm(x, weights[prefix + "attn_norm.weight"])
        attention = plan(
            project(norm, "attention.q"), project(norm, "attention.k"), project(norm, "attention.v")
        )
        x = x + project(attention, "attention.out")
        norm = rms_norm(x, weights[prefix + "ffn_norm.weight"])
        gate, up = project(norm, "ffn.gate"), project(norm, "ffn.up")
        fused = apply(gate._stream, Op.SWIGLU, gate.shape, (gate, up))
        return x + project(fused, "ffn.down")

    def _hidden(self, ids):
        batch, time = ids.shape
        cfg = self.config
        for size in (cfg.width, cfg.hidden):
            _shape((batch, time, size))
        if self._plan is None or (self._plan.batch, self._plan.time) != (batch, time):
            self._plan = GroupedAttention(self.stream, cfg, batch, time, self._tile_rows)
        weights = self._frozen or self._weights
        table = weights["embedding.weight"]
        x = embedding(table, ids, self._storage_dtype())
        x = self._run_blocks(x, self._plan, range(cfg.layers))
        return rms_norm(expand(x), weights["norm.weight"])

    def _run_blocks(self, x, plan, indices):
        for i in indices:
            if self.checkpoint_blocks:
                x = checkpoint_block(self._block, i, plan, x, self._buffers(i))
            else:
                x = self._block(i, plan, x)
        return x

    def _head(self):
        weights = self._frozen or self._weights
        return weights.get("head.weight", weights["embedding.weight"])

    def __call__[B, T](self, ids: StreamTensor[B, T]) -> StreamTensor[B, T, int]:
        self._validate(ids)
        _shape((*ids.shape, self.config.vocab_size))
        return self._hidden(ids).matmul(self._head(), transpose_right=True)

    def _validate_batch(self, ids, targets):
        self._validate(targets, labels=True)
        self._validate(ids)
        if targets.shape != ids.shape:
            raise ShapeError("Expected one label per input token")
        if self.loss_chunk_size is not None and self.loss_chunk_size < ids.numel():
            _shape((self.loss_chunk_size, self.config.vocab_size))
        else:
            _shape((*ids.shape, self.config.vocab_size))

    def _loss_from_hidden(self, hidden, targets):
        if self.loss_chunk_size is not None and self.loss_chunk_size < targets.numel():
            from ._chunked_loss import chunked_loss

            return chunked_loss(hidden, self._head(), targets, self.loss_chunk_size)
        return token_loss(hidden.matmul(self._head(), transpose_right=True), targets)

    def loss[B, T](self, ids: StreamTensor[B, T], targets: StreamTensor[B, T]) -> StreamTensor[()]:
        self._validate_batch(ids, targets)
        return self._loss_from_hidden(self._hidden(ids), targets)
