"""Single-host, layer-wise model parallelism with stream-local optimizer slots."""

from collections.abc import Sequence
from itertools import accumulate
from typing import TYPE_CHECKING, NotRequired, TypedDict

from . import nn, profiler
from ._activation import activation_type, expand, receive, send
from .dtypes import DType, float32
from ._grouped_attention import GroupedAttention
from ._reverse import embedding, record
from .mesh import DeviceMesh
from .quantization import QuantizedWeight
from .resident import ResidentLM
from .streams import Stream, StreamTensor
from .tensor import _shape

if TYPE_CHECKING:
    from ._pipeline import PipelineResult


class _ShardPlan(TypedDict):
    layer_counts: list[int]
    output_rank: int
    shards: list[dict[str, int]]
    total_bytes: int
    max_rank_bytes: int
    boundary_bytes_per_microbatch: int
    pipeline: NotRequired[dict]


def plan_shards(
    model: nn.DecoderConfig | nn.CausalLM,
    ranks: int,
    *,
    layer_counts=None,
    optimizer="adamw",
    batch_size=1,
    sequence_length=None,
    pipeline_microbatches: int | None = None,
    window_size: int | None = None,
    activation_dtype: DType | str = float32,
) -> _ShardPlan:
    """Plan persistent FP32 training payloads and boundary traffic without opening devices."""
    if type(model) not in (nn.DecoderConfig, nn.CausalLM, nn.AdapterLM):
        raise TypeError("Expected a DecoderConfig, CausalLM or AdapterLM")
    cfg = model if isinstance(model, nn.DecoderConfig) else model.config
    adapter = isinstance(model, nn.AdapterLM)
    if cfg.moe is not None or (cfg.dropout and not adapter):
        raise ValueError("Expected a dense resident decoder with dropout disabled")
    if type(ranks) is not int or not 2 <= ranks <= min(cfg.layers, 64):
        raise ValueError("Expected 2 to 64 ranks with at least one decoder block per rank")
    if optimizer not in ("adamw", "muon") or (adapter and optimizer == "muon"):
        raise ValueError("Expected AdamW, or hybrid Muon for a dense decoder")
    time = cfg.context_length if sequence_length is None else sequence_length
    if (
        type(batch_size) is not int
        or batch_size <= 0
        or type(time) is not int
        or not 1 <= time <= cfg.context_length
    ):
        raise ValueError("Expected positive batch and sequence sizes within the context")
    width = cfg.width
    for dims in (
        (cfg.vocab_size, width),
        (width, cfg.hidden),
        (width, width),
        (batch_size, time, width),
        (batch_size, time, cfg.hidden),
    ):
        _shape(dims)
    output = 0 if cfg.tie_embeddings else ranks - 1
    embedding = 4 * width * cfg.vocab_size
    fixed = [0] * ranks
    fixed[0] = embedding
    fixed[output] += 4 * width + (0 if cfg.tie_embeddings else embedding)
    kv = width // cfg.heads * cfg.kv_heads
    projections = 4 * width * (2 * width + 2 * kv + 3 * cfg.hidden)
    block = projections + 8 * width
    trained = block
    if adapter:
        storage = model.storage_report()
        # The stream transport rounds each packed code buffer to a word.
        padding = sum(
            (-len(t.codes)) % 4
            for layer in model.modules()
            for t in vars(layer).values()
            if isinstance(t, QuantizedWeight)
        )
        block = (storage["total_bytes"] + padding - sum(fixed)) // cfg.layers
        trained = storage["adapter_bytes"] // cfg.layers
    slots = 2 * trained - (projections if optimizer == "muon" else 0)
    if layer_counts is None:
        counts = [1] * ranks
        # All blocks have the same shapes. Give each remaining block to
        # the lightest stage, accounting for the embedding and output head.
        unit = block + trained + slots
        loads = [v * (1 if adapter else 4) + unit for v in fixed]
        for _ in range(cfg.layers - ranks):
            rank = min(range(ranks), key=loads.__getitem__)
            counts[rank] += 1
            loads[rank] += unit
    else:
        counts = list(layer_counts)
        if (
            len(counts) != ranks
            or any(type(n) is not int or n < 1 for n in counts)
            or sum(counts) != cfg.layers
        ):
            raise ValueError("Supply one positive layer count per rank totaling the decoder's layer count")
    parts = []
    start = 0
    for rank, n in enumerate(counts):
        weights = fixed[rank] + n * block
        params = n * trained + (0 if adapter else fixed[rank])
        moments = n * slots + (0 if adapter else 2 * fixed[rank])
        parts.append(
            dict(
                rank=rank,
                start_layer=start,
                end_layer=start + n,
                model_bytes=weights,
                trainable_bytes=params,
                gradient_bytes=params,
                optimizer_bytes=moments,
                total_bytes=weights + params + moments,
            )
        )
        start += n
    dtype = activation_type(activation_dtype)
    hops = ranks - 1 + int(cfg.tie_embeddings)
    plan = _ShardPlan(
        layer_counts=counts,
        output_rank=output,
        shards=parts,
        total_bytes=sum(r["total_bytes"] for r in parts),
        max_rank_bytes=max(r["total_bytes"] for r in parts),
        boundary_bytes_per_microbatch=2 * hops * batch_size * time * width * dtype.itemsize,
    )

    if window_size is not None and (
        type(window_size) is not int or window_size < 2 or pipeline_microbatches is None
    ):
        raise ValueError("Window size requires a pipeline and must be at least two")
    if pipeline_microbatches is not None:
        if type(pipeline_microbatches) is not int or pipeline_microbatches < 1:
            raise ValueError("Expected a positive pipeline microbatch count")
        plan["pipeline"] = dict(
            schedule="1f1b",
            microbatches=pipeline_microbatches,
            peak_saved=[
                min(
                    pipeline_microbatches,
                    window_size or pipeline_microbatches,
                    ranks - r + int(cfg.tie_embeddings),
                )
                for r in range(ranks)
            ],
            boundary_bytes_per_update=plan["boundary_bytes_per_microbatch"] * pipeline_microbatches,
        )
    return plan


def _parameters(cfg):
    # Preserve the CausalLM initialization and parameter order without
    # building a host copy of the whole decoder.
    def named(prefix, layer):
        for name, p in layer.named_parameters():
            yield prefix + name, p

    yield from named("embedding.", nn.Embedding(cfg.vocab_size, cfg.width, std=0.02))
    for i in range(cfg.layers):
        yield from named(f"blocks.{i}.", nn.DecoderBlock(cfg))
    yield from named("norm.", nn.RMSNorm(cfg.width))
    if not cfg.tie_embeddings:
        yield from named("head.", nn.Linear(cfg.width, cfg.vocab_size, bias=False))


def _slot_bytes(optimizer, p):
    if optimizer is None:
        return 0
    if hasattr(optimizer, "muon"):
        return _slot_bytes(optimizer.muon, p) + _slot_bytes(optimizer.adamw, p)
    if hasattr(optimizer, "moments"):
        pair = optimizer.moments.get(p)
        slots = pair[:2] if pair else ()
    else:
        slots = (optimizer.velocity[p],) if p in optimizer.velocity else ()
    if any(t._stream is not p._stream for t in slots):
        raise RuntimeError("Optimizer slot is on the wrong stream")
    return sum(t.nbytes for t in slots)


class _MultiStreamLM(ResidentLM):
    """Shared placement and differentiable, host-staged activation transfers."""
    streams: tuple[Stream, ...]
    forward_bytes: int
    backward_bytes: int

    _stage_groups: tuple[tuple[Stream, ...], ...]

    def pipeline_backward[B, T](
        self,
        microbatches: Sequence[tuple[StreamTensor[B, T], StreamTensor[B, T]]],
        *,
        window_size: int | None = None,
    ) -> PipelineResult:
        """Accumulate gradients of the valid-token mean using a bounded 1F1B schedule.

        Supply (IDs, labels) on the input and output streams. Use the model and
        streams exclusively until this returns. Call optimizer.step() once after.
        """
        from ._pipeline import pipeline_backward

        if len(self._stage_groups) < 2:
            raise ValueError("Pipeline training requires at least two stages")
        return pipeline_backward(self, microbatches, window_size)

    def _move(self, x, destination, *, backward=False, dtype=None):
        if x._stream is destination:
            return x
        dtype = x.dtype if dtype is None else dtype
        size = x.numel() * dtype.itemsize
        with profiler.record_function(
            "stage gradient" if backward else "stage activation",
            category="stream",
            source_rank=self.streams.index(x._stream),
            destination_rank=self.streams.index(destination),
            payload_bytes=size,
            storage_dtype=str(dtype),
        ):
            y = receive(destination, send(x, dtype).wait(), backward=backward)
        if backward:
            self.backward_bytes += size
        else:
            self.forward_bytes += size
        return record(y, "stage_transfer", (x,), (self._move,))

    def synchronize(self):
        for stream in self.streams:
            stream.synchronize()


class ShardedLM(_MultiStreamLM):
    """Split decoder layers across caller-owned streams in one process.

    Upload IDs on input_stream and labels on output_stream. Hidden states
    and their gradients cross boundaries through explicit host staging.
    activation_dtype controls the stored checkpoint and both transfer directions.
    The receiver widens gradient seeds before accumulating with local gradients.
    """

    def __init__(
        self,
        model: nn.CausalLM | nn.DecoderConfig,
        streams: Sequence[Stream],
        *,
        layer_counts=None,
        tile_rows: int = 32,
        checkpoint_blocks: bool | None = None,
        loss_chunk_size: int | None = None,
        activation_dtype: DType | str = float32,
    ):
        self.streams = tuple(streams)
        if any(not isinstance(s, Stream) or s.closed for s in self.streams) or len(set(self.streams)) != len(
            self.streams
        ):
            raise ValueError("Pass distinct open streams for each rank")
        if type(model) not in (nn.DecoderConfig, nn.CausalLM, nn.AdapterLM):
            raise TypeError("Expected a DecoderConfig, CausalLM or AdapterLM")
        placement = plan_shards(model, len(self.streams), layer_counts=layer_counts)
        self.mesh = DeviceMesh([s.device for s in self.streams])
        self._stage_groups = tuple((s,) for s in self.streams)
        self.layer_counts = tuple(placement["layer_counts"])
        self._output_rank = placement["output_rank"]
        self._ranks = tuple(r for r, n in enumerate(self.layer_counts) for _ in range(n))
        self._stops = tuple(accumulate(self.layer_counts))
        self._plans: dict[Stream, GroupedAttention] = {}
        self.forward_bytes = 0
        self.backward_bytes = 0
        if isinstance(model, nn.DecoderConfig):
            self._configure(
                model,
                self.streams[0],
                tile_rows,
                checkpoint_blocks,
                loss_chunk_size,
                activation_dtype,
            )
            self._weights = {name: self._owner(name).parameter(p.detach()) for name, p in _parameters(model)}
        else:
            super().__init__(
                model,
                self.streams[0],
                tile_rows=tile_rows,
                checkpoint_blocks=checkpoint_blocks,
                loss_chunk_size=loss_chunk_size,
                activation_dtype=activation_dtype,
            )
        group = object()
        for param in self.parameters():
            param._shard_group = group

    @property
    def output_stream(self):
        return self.streams[self._output_rank]

    def _owner(self, name):
        if name.startswith("blocks."):
            return self.streams[self._ranks[int(name.split(".")[1])]]
        return self.streams[0] if name == "embedding.weight" else self.output_stream

    def _embed(self, ids):
        weights = self._frozen or self._weights
        return embedding(weights["embedding.weight"], ids, self._storage_dtype())

    def _hidden(self, ids):
        batch, time = ids.shape
        for size in (self.config.width, self.config.hidden):
            _shape((batch, time, size))
        weights = self._frozen or self._weights
        x = self._embed(ids)
        for rank, stream in enumerate(self.streams):
            x = self._stage_blocks(rank, self._move(x, stream))
        return nn.rms_norm(expand(self._move(x, self.output_stream)), weights["norm.weight"])

    def _stage_blocks(self, rank, x):
        batch, time, _ = x.shape
        stream = self.streams[rank]
        plan = self._plans.get(stream)
        if plan is None or (plan.batch, plan.time) != (batch, time):
            plan = GroupedAttention(stream, self.config, batch, time, self._tile_rows)
            self._plans[stream] = plan
        first = self._stops[rank - 1] if rank else 0
        return self._run_blocks(x, plan, range(first, self._stops[rank]))

    def shard_report(self, optimizer=None):
        """Actual persistent payload and stream high-water mark for each rank."""
        if optimizer is not None and set(optimizer.params) != set(self.parameters()):
            raise ValueError("Expected an optimizer for this model")
        result = []
        for rank, stream in enumerate(self.streams):
            params = [p for p in self.parameters() if p._stream is stream]
            trainable = sum(p.nbytes for p in params)
            frozen = sum(p.nbytes for p in self._frozen.values() if p._stream is stream)
            packed = sum(p.nbytes for name, p in self._packed.items() if self._owner(name) is stream)
            weights = trainable + frozen + packed
            grads = sum(p.grad.nbytes for p in params if p.grad is not None)
            slots = sum(_slot_bytes(optimizer, p) for p in params)
            stats = stream.stats
            result.append(
                dict(
                    rank=rank,
                    device=str(stream.device),
                    start_layer=self._stops[rank] - self.layer_counts[rank],
                    end_layer=self._stops[rank],
                    model_bytes=weights,
                    trainable_bytes=trainable,
                    gradient_bytes=grads,
                    optimizer_bytes=slots,
                    total_bytes=weights + grads + slots,
                    packed_bytes=packed,
                    live_bytes=stats.live_bytes,
                    peak_live_bytes=stats.peak_live_bytes,
                )
            )
        return result
