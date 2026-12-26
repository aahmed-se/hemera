"""Training partitions. Logical shapes may exceed the physical tensor size limit."""
from array import array
from dataclasses import dataclass
import math

from . import nn
from .mesh import bounds
from .tensor import _LIMIT, _leaf, _rng, _shape, ones, randn


@dataclass(frozen=True, slots=True)
class Partition:
    rank: int
    vocab: tuple[int, int]
    queries: tuple[int, int]
    keys: tuple[int, int]
    hidden: tuple[int, int]


def partitions(cfg, ranks):
    if type(cfg) is not nn.DecoderConfig or cfg.moe is not None or cfg.dropout:
        raise ValueError("Tensor-parallel training requires a dense DecoderConfig with dropout disabled")
    if type(ranks) is not int or not 2 <= ranks <= min(64, cfg.kv_heads, cfg.hidden, cfg.vocab_size):
        raise ValueError("Use 2 to 64 ranks with at least one KV head, hidden channel and vocabulary row per rank")
    if cfg.vocab_size > _LIMIT:
        raise ValueError("Vocabulary exceeds the 24-bit stream token range")
    d = cfg.width // cfg.heads
    group = cfg.width // cfg.kv_heads
    for rank in range(ranks):
        lo, hi = bounds(cfg.kv_heads, ranks, rank)
        yield Partition(rank, bounds(cfg.vocab_size, ranks, rank), (lo * group, hi * group),
                        (lo * d, hi * d), bounds(cfg.hidden, ranks, rank))


@dataclass(frozen=True, slots=True)
class Weight:
    name: str
    shape: tuple[int, ...]
    axis: int | None = None
    spans: tuple[tuple[int, int], ...] = ()

    def pieces(self):
        if self.axis is None:
            yield 0, self.name, _shape(self.shape)
        else:
            for rank, (first, stop) in enumerate(self.spans):
                shape = list(self.shape)
                shape[self.axis] = stop - first
                yield rank, f"{self.name}.rank{rank}", _shape(shape)

    def split(self, value):
        if self.axis is None:
            yield value.detach()
            return
        data = value._read()
        stride = self.shape[1]
        for (_, _, shape), (a, b) in zip(self.pieces(), self.spans, strict=True):
            if self.axis == 0:
                part = data[a*stride:b*stride]
            else:
                part = array("f")
                for base in range(0, len(data), stride):
                    part.extend(data[base+a:base+b])
            yield _leaf(shape, part)

    def initialize(self):
        # Iterate the same random sequence as Embedding / Linear. For a
        # column split consume successive slices of each logical row.
        if self.axis is None:
            yield ones(*self.shape)
            return
        pieces = list(self.pieces())
        if self.name == "embedding.weight":
            for _, _, shape in pieces:
                yield randn(*shape) * 0.02
            return
        bound = math.sqrt(6 / sum(self.shape))
        if self.axis == 0:
            for _, _, shape in pieces:
                yield _leaf(shape, array("f", (_rng.uniform(-bound, bound) for _ in range(math.prod(shape)))))
        else:
            values = [array("f") for _ in pieces]
            for _ in range(self.shape[0]):
                for dest, (_, _, shape) in zip(values, pieces, strict=True):
                    dest.extend(_rng.uniform(-bound, bound) for _ in range(shape[1]))
            for data, (_, _, shape) in zip(values, pieces, strict=True):
                yield _leaf(shape, data)


def weights(cfg, parts):
    d, h, v = cfg.width, cfg.hidden, cfg.vocab_size
    k = d // cfg.heads * cfg.kv_heads
    vocab = tuple(p.vocab for p in parts)
    queries = tuple(p.queries for p in parts)
    keys = tuple(p.keys for p in parts)
    hidden = tuple(p.hidden for p in parts)
    yield Weight("embedding.weight", (v, d), 0, vocab)
    for i in range(cfg.layers):
        prefix = f"blocks.{i}."
        yield Weight(prefix + "attn_norm.weight", (d,))
        yield Weight(prefix + "attention.q.weight", (d, d), 0, queries)
        yield Weight(prefix + "attention.k.weight", (k, d), 0, keys)
        yield Weight(prefix + "attention.v.weight", (k, d), 0, keys)
        yield Weight(prefix + "attention.out.weight", (d, d), 1, queries)
        yield Weight(prefix + "ffn_norm.weight", (d,))
        yield Weight(prefix + "ffn.gate.weight", (h, d), 0, hidden)
        yield Weight(prefix + "ffn.up.weight", (h, d), 0, hidden)
        yield Weight(prefix + "ffn.down.weight", (d, h), 1, hidden)
    yield Weight("norm.weight", (d,))
    if not cfg.tie_embeddings:
        yield Weight("head.weight", (v, d), 0, vocab)


def join_features(parts, shape):
    """Explicit diagnostic gather along the last axis, including batched logits."""
    _shape(shape)
    data = [(p._read(), p.shape[-1]) for p in parts]
    result = array("f")
    for row in range(math.prod(shape[:-1])):
        for values, width in data:
            result.extend(values[row*width:(row+1)*width])
    return _leaf(shape, result)


def plan_tensor_parallel(config: nn.DecoderConfig, ranks: int, *, batch_size=1, sequence_length=None,
                         loss_chunk_size=None, optimizer="adamw", checkpoint_blocks=False) -> dict:
    """Estimate persistent FP32 training storage and the largest local logit tile."""
    parts = tuple(partitions(config, ranks))
    if type(checkpoint_blocks) is not bool:
        raise ValueError("Expected boolean checkpoint_blocks")
    steps = config.context_length if sequence_length is None else sequence_length
    if type(steps) is not int or not 1 <= steps <= config.context_length:
        raise ValueError("Expected a positive sequence length within the decoder context")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive batch size")
    if loss_chunk_size is not None and (type(loss_chunk_size) is not int or loss_chunk_size < 1):
        raise ValueError("Expected a positive loss chunk size")
    if optimizer not in ("adamw", "sgd"):
        raise ValueError("Plan AdamW or SGD without momentum")
    _shape((batch_size, steps, config.width))
    rows = batch_size * steps
    tile = min(rows, loss_chunk_size or rows, _LIMIT // max(b-a for a, b in (p.vocab for p in parts)))
    sizes, largest = [0] * ranks, [0] * ranks
    logical = 0
    for weight in weights(config, parts):
        logical = max(logical, math.prod(weight.shape))
        for rank, _, shape in weight.pieces():
            sizes[rank] += 4 * math.prod(shape)
            largest[rank] = max(largest[rank], math.prod(shape))
    shards = []
    for part, size, count in zip(parts, sizes, largest, strict=True):
        _shape((rows, part.hidden[1] - part.hidden[0]))
        moments = 2 * size if optimizer == "adamw" else 0
        shards.append(dict(rank=part.rank, vocabulary=list(part.vocab), query_features=list(part.queries),
                           kv_features=list(part.keys), hidden_features=list(part.hidden),
                           model_bytes=size, gradient_bytes=size, optimizer_bytes=moments,
                           total_bytes=2*size + moments, largest_weight_elements=count,
                           logits_tile_bytes=4 * tile * (part.vocab[1] - part.vocab[0])))
    # Each branch broadcasts one normalized residual (one host read, R-1
    # uploads) and returns R-1 partial outputs. Both reverse transfers are
    # point-to-point. Replay repeats the forward communication.
    payload = rows * config.width * 4
    peers = ranks - 1
    branches = 2 * config.layers
    passes = 1 + int(checkpoint_blocks)
    forward = payload * peers * (2 + 2 * branches * passes)
    backward = payload * peers * (2 + 2 * branches)
    # Include input IDs and labels, routing maps and masks, local targets,
    # three returned row statistics, two replay statistics, loss and seed.
    up = forward + backward + 4 * (2 * rows + 5 * rows * ranks + 1)
    down = up - payload * (peers - 1) * (1 + branches * passes) - 8 * rows * ranks
    transfers = dict(activation_forward_bytes=forward, activation_backward_bytes=backward,
                     upload_bytes=up, download_bytes=down)
    return dict(transfers_per_microbatch=transfers, shards=shards, total_bytes=sum(p["total_bytes"] for p in shards),
                max_rank_bytes=max(p["total_bytes"] for p in shards), loss_chunk_size=tile,
                largest_logical_weight_elements=logical, physical_tensor_limit=_LIMIT)
