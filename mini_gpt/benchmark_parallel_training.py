"""Compare a three-replica AdamW step and its measured traffic with a one-replica reference."""

from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import hemera as hm
from hemera.distributed import _CHUNK, _HEADER


def _traffic(trace, group, expected):
    if trace.dropped:
        raise AssertionError("Incomplete trace")
    event, = [e["args"] for e in trace.trace()["traceEvents"] if e["name"] == "resident gradients"]
    ranks = group.all_gather(event, tag="gradient traffic")
    sent = sum(r["sent_bytes"] for r in ranks)
    received = sum(r["received_bytes"] for r in ranks)
    # Each peer sends a sequence header and receives a one-byte acknowledgement.
    framing = (_HEADER.size + 1) * (group.world_size - 1)
    if sent != received or sent - framing != expected:
        raise AssertionError("Payload or framing disagrees with collective counters")
    return dict(payload_bytes=expected, framing_bytes=framing, wire_bytes=sent, ranks=ranks)


def _step(group, root):
    hm.manual_seed(967 + (group.rank if group else 0))
    with ExitStack() as stack:
        # One of the feed-forward shards crosses the 65,536-value chunk boundary.
        cfg = hm.nn.DecoderConfig(layers=2, width=16, heads=4, kv_heads=2, hidden=8193,
                                  context_length=6, attention="online", tie_embeddings=False)
        streams = [stack.enter_context(hm.Stream("cpu")) for _ in range(4)]
        model = hm.TensorParallelLM(cfg, streams, layer_counts=(1, 1), loss_chunk_size=4)
        data = hm.TokenDataset(root / "tokens", batch_size=1, context_length=6)
        opt = hm.optim.AdamW(model.parameters(), eps=1e-5)
        trainer = hm.ResidentTrainer(
            model, opt, data, tokenizer_sha256=hashlib.sha256(b"bytes").hexdigest(), group=group,
            pipeline=True, window_size=2, max_grad_norm=0.3, accumulation_steps=7,
            schedule=hm.LRSchedule(0.001, 10, 1),
        )
        with hm.profiler.profile(rank=group.rank if group else 0) as trace:
            row = trainer.update()
        traffic = None
        if group:
            traffic = _traffic(trace, group, row["data_parallel"]["gradient_bytes"])
            trainer.save(root / "snapshot")
            if group.rank:
                return
        values = [value.cpu()._read() for p in opt.params for value in (p, p.grad, *opt.moments[p][:2])]
        return row, traffic, values


def _error(left, right):
    maximum = 0.
    for a, b in zip(left, right, strict=True):
        for x, y in zip(a, b, strict=True):
            error = abs(x - y)
            if not math.isfinite(error):
                raise AssertionError("Nonfinite comparison")
            maximum = max(maximum, error)
    return maximum


def compare():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        hm.prepare_tokens(root / "tokens", ["abc", "abcd", "abcdefgh", "klmno", "0123456", "7A"])
        result = hm.distributed.run(_step, root, world_size=3, timeout=120.)
        reference = _step(None, root)
        if result is None or reference is None:
            raise AssertionError("Missing coordinator or reference result")
        row, traffic, actual = result
        expected, _, values = reference
        counts = row["data_parallel"]["valid_tokens"]
        if row["order_hash"] != expected["order_hash"] or sum(counts) != expected["tokens"]:
            raise AssertionError("The replicas trained on different data")
        errors = {name: _error(actual[i::4], values[i::4]) for i, name in
                  enumerate(("weight", "gradient", "first_moment", "second_moment"))}
        errors["loss"] = abs(row["loss"] - expected["loss"])
        if max(errors.values()) > 5e-6 or max(map(len, values)) <= _CHUNK:
            raise AssertionError("Update mismatch or insufficient coverage of large parameters")
        return dict(version=hm.__version__, parameters=sum(map(len, values[::4])),
                    largest_shard_elements=max(map(len, values)), chunk_elements=_CHUNK,
                    valid_targets=counts, gradient_traffic=traffic, max_abs_error=errors)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
