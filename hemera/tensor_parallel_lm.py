"""Single-host tensor-parallel training on stream-owned FP32 weight shards."""
from array import array
from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate

from . import nn, profiler
from ._activation import _cast, expand
from ._grouped_attention import GroupedAttention
from ._reverse import Op, apply, embedding, record
from ._tensor_layout import join_features, partitions, plan_tensor_parallel, weights
from ._vocab_parallel import gather_logits, vocab_loss
from .dtypes import DType, float32, int32
from .mesh import DeviceMesh
from .resident import _dense_parameters
from .sharded import _MultiStreamLM, _slot_bytes
from .streams import Stream, StreamTensor
from .tensor import _LIMIT, _leaf, _shape


class TensorParallelLM(_MultiStreamLM):
    """Split every projection over streams. Rank zero owns residuals and normalization.

    Supply a DecoderConfig for direct initialization or a stock CausalLM to split.
    Group streams by stage with layer_counts. Upload labels on output_stream. Use loss() to avoid
    gathering logits. State dictionaries and checkpoints retain physical shards.
    """

    def __init__(self, model: nn.CausalLM | nn.DecoderConfig, streams: Sequence[Stream], *,
                 layer_counts: Sequence[int] | None = None,
                 tile_rows: int = 32, checkpoint_blocks: bool | None = None,
                 loss_chunk_size: int | None = None, activation_dtype: DType | str = float32):
        if type(model) not in (nn.DecoderConfig, nn.CausalLM):
            raise TypeError("Expected a dense CausalLM or DecoderConfig")
        self.streams = tuple(streams)
        if (any(not isinstance(s, Stream) or s.closed for s in self.streams)
                or len(set(self.streams)) != len(self.streams)):
            raise ValueError("Pass distinct open streams for each rank")
        cfg = model.config if isinstance(model, nn.CausalLM) else model
        self.layer_counts = (cfg.layers,) if layer_counts is None else tuple(layer_counts)
        stages = len(self.layer_counts)
        if (not stages or any(type(n) is not int or n < 1 for n in self.layer_counts)
                or sum(self.layer_counts) != cfg.layers or len(self.streams) % stages):
            raise ValueError("Split all layers into positive stages with equal tensor ranks per stage")
        ranks = len(self.streams) // stages
        self._stops = tuple(accumulate(self.layer_counts))
        self._ranks = tuple(i for i, n in enumerate(self.layer_counts) for _ in range(n))
        self._output_rank = 0 if cfg.tie_embeddings else stages - 1
        self._stage_groups = tuple(self.streams[i*ranks:(i+1)*ranks] for i in range(stages))
        self._groups = {stage[0]: stage for stage in self._stage_groups if stage}
        plan_tensor_parallel(cfg, ranks, sequence_length=1)
        self.mesh = DeviceMesh([s.device for s in self.streams])
        self.parts = tuple(partitions(cfg, ranks))
        self._layout = tuple(weights(cfg, self.parts))
        self.forward_bytes = self.backward_bytes = 0
        self._plans: dict[int, tuple[GroupedAttention, ...]] = {}
        self._spans = tuple(p.vocab for p in self.parts)
        self._tile_limit = _LIMIT // max(b-a for a, b in self._spans)
        if isinstance(model, nn.CausalLM) and checkpoint_blocks is None and activation_dtype == float32:
            checkpoint_blocks = model.checkpoint_blocks
        self._configure(cfg, self.streams[0], tile_rows, checkpoint_blocks, loss_chunk_size, activation_dtype)
        named = _dense_parameters(model) if isinstance(model, nn.CausalLM) else None
        self._weights = {}
        group = object()
        for spec in self._layout:
            if spec.name.startswith("blocks."):
                stage = self._ranks[int(spec.name.split(".")[1])]
            else:
                stage = 0 if spec.name == "embedding.weight" else self._output_rank
            values = spec.initialize() if named is None else spec.split(named[spec.name])
            for (rank, name, _), t in zip(spec.pieces(), values, strict=True):
                param = self._stage_groups[stage][rank].parameter(t)
                param._shard_group = group
                self._weights[name] = param

    @property
    def output_stream(self):
        return self._stage_groups[self._output_rank][0]

    def _broadcast(self, x):
        group = self._groups[x._stream]
        # A single read of the source feeds all receivers. The reverse
        # edges send their input adjoints back to the original stream.
        with profiler.record_function("tensor broadcast", category="stream", ranks=len(group),
                                      payload_bytes=x.nbytes * (len(group)-1)):
            data = x.cpu()
            result = [x]
            for stream in group[1:]:
                y = stream.upload(data)
                self.forward_bytes += x.nbytes
                result.append(record(y, "stage_transfer", (x,), (self._move,)))
            return result

    def _sum(self, values):
        with profiler.record_function("tensor sum", category="stream", ranks=len(values)):
            total = values[0]
            for value in values[1:]:
                total = total + self._move(value, total._stream)
            return total

    def _embed(self, ids):
        data = ids.cpu()._read()
        partials = []
        shape = (*ids.shape, self.config.width)
        for i, (a, b) in enumerate(self._spans):
            s = self.streams[i]
            local = array("i", (j-a if a <= j < b else 0 for j in data))
            valid = array("f", (float(a <= j < b) for j in data))
            index = s.tokens(_leaf(ids.shape, local, dtype=int32))
            mask = s.upload(_leaf((len(data), 1), valid))
            table = self._weights[f"embedding.weight.rank{i}"]
            partials.append(embedding(table, index) * apply(s, Op.EXPAND, shape, (mask,)))
        result = self._sum(partials)
        dtype = self._storage_dtype()
        if dtype != float32:
            result = record(_cast(result, dtype), "expand_activation", (result,), ())
        return result

    def _block(self, i, plan, x):
        prefix = f"blocks.{i}."

        def project(value, name, rank):
            w = self._weights[f"{prefix}{name}.weight.rank{rank}"]
            return value.matmul(w, transpose_right=True)

        norm = nn.rms_norm(x, self._weights[prefix + "attn_norm.weight"])
        outputs = []
        for r, z in enumerate(self._broadcast(norm)):
            q, k, v = (project(z, "attention." + key, r) for key in ("q", "k", "v"))
            outputs.append(project(plan[r](q, k, v), "attention.out", r))
        x = x + self._sum(outputs)
        norm = nn.rms_norm(x, self._weights[prefix + "ffn_norm.weight"])
        outputs = []
        for r, z in enumerate(self._broadcast(norm)):
            gate, up = project(z, "ffn.gate", r), project(z, "ffn.up", r)
            fused = apply(z._stream, Op.SWIGLU, gate.shape, (gate, up))
            outputs.append(project(fused, "ffn.down", r))
        return x + self._sum(outputs)

    def _hidden(self, ids):
        x = self._embed(ids)
        for stage, group in enumerate(self._stage_groups):
            x = self._stage_blocks(stage, self._move(x, group[0]))
        return nn.rms_norm(expand(self._move(x, self.output_stream)), self._weights["norm.weight"])

    def _stage_blocks(self, stage, x):
        batch, time, _ = x.shape
        cfg = self.config
        _shape((batch, time, cfg.width))
        for part in self.parts:
            _shape((batch, time, part.hidden[1] - part.hidden[0]))
        cached = self._plans.get(stage)
        if not cached or (cached[0].batch, cached[0].time) != (batch, time):
            plans = []
            head = cfg.width // cfg.heads
            for s, part in zip(self._stage_groups[stage], self.parts, strict=True):
                width = part.queries[1] - part.queries[0]
                local = replace(cfg, width=width, heads=width // head,
                                kv_heads=(part.keys[1] - part.keys[0]) // head)
                plans.append(GroupedAttention(s, local, batch, time, self._tile_rows))
            cached = self._plans[stage] = tuple(plans)
        start = self._stops[stage - 1] if stage else 0
        return self._run_blocks(x, cached, range(start, self._stops[stage]))

    def _heads(self):
        name = "embedding" if self.config.tie_embeddings else "head"
        return [self._weights[f"{name}.weight.rank{i}"] for i in range(len(self.parts))]

    def logits_shards(self, ids: StreamTensor) -> tuple[StreamTensor, ...]:
        """Return local vocabulary intervals in ascending token ID order."""
        self._validate(ids)
        for a, b in self._spans:
            _shape((*ids.shape, b-a))
        inputs = self._broadcast(self._hidden(ids))
        return tuple(x.matmul(w, transpose_right=True) for x, w in zip(inputs, self._heads(), strict=True))

    def __call__[B, T](self, ids: StreamTensor[B, T]) -> StreamTensor[B, T, int]:
        self._validate(ids)
        _shape((*ids.shape, self.config.vocab_size))
        return gather_logits(self.logits_shards(ids), self.config.vocab_size)

    def _validate_batch(self, ids, targets):
        self._validate(ids)
        self._validate(targets, labels=True)
        if ids.shape != targets.shape:
            raise ValueError("Expected one label per input token")

    def _loss_from_hidden(self, hidden, targets):
        tile = min(self.loss_chunk_size or targets.numel(), self._tile_limit)
        return vocab_loss(self._broadcast(hidden), self._heads(), targets, self._spans, tile)

    def dense_state_dict(self, *, gradients=False):
        """Explicitly reconstruct small dense weights or gradients for comparison."""
        for spec in self._layout:
            _shape(spec.shape)
        result = {}
        for spec in self._layout:
            buffers = [self._weights[name] for _, name, _ in spec.pieces()]
            parts = []
            for param in buffers:
                value = param.grad if gradients else param
                if value is None:
                    raise ValueError("Run backward before gathering gradients")
                parts.append(value.cpu())
            if spec.axis is None:
                result[spec.name] = parts[0]
            elif spec.axis == 0:
                data = array("f")
                for t in parts:
                    data.extend(t._read())
                result[spec.name] = _leaf(spec.shape, data)
            else:
                result[spec.name] = join_features(parts, spec.shape)
        return result

    def shard_report(self, optimizer=None):
        if optimizer is not None and set(optimizer.params) != set(self.parameters()):
            raise ValueError("Expected an optimizer for this model")
        result = []
        for i, stream in enumerate(self.streams):
            params = [p for p in self.parameters() if p._stream is stream]
            size = sum(p.nbytes for p in params)
            grads = sum(p.grad.nbytes for p in params if p.grad is not None)
            slots = sum(_slot_bytes(optimizer, p) for p in params)
            stats = stream.stats
            result.append(dict(rank=i, stage=i // len(self.parts), tensor_rank=i % len(self.parts),
                               device=str(stream.device), model_bytes=size, gradient_bytes=grads,
                               optimizer_bytes=slots, total_bytes=size+grads+slots, live_bytes=stats.live_bytes,
                               peak_live_bytes=stats.peak_live_bytes, largest_weight_elements=max(p.numel() for p in params)))
        return result
