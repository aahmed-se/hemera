"""Compare one CPU worker with replicated and partitioned AdamW on identical token windows."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import hemera as hm

from .model import CONFIG, TRAIN


def _worker(group, path, batch, steps, rounds, sharded) -> dict:
    rank = group.rank if group else 0
    size = group.world_size if group else 1
    hm.manual_seed(7 + rank)
    cfg = replace(CONFIG, dropout=0.)
    model = hm.nn.CausalLM(cfg)
    dataset = hm.TokenDataset(path, context_length=cfg.context_length, batch_size=batch,
                              shuffle=True, seed=13, pack=True, rank=rank, world_size=size)
    opt = hm.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.95))
    trainer = hm.Trainer(model, opt, dataset, group=group, shard_optimizer=sharded)
    trainer.train(3)
    rates, losses = [], []
    for _ in range(rounds):
        before = trainer.tokens
        if group:
            group.barrier()
        start = perf_counter()
        losses.extend(trainer.train(steps))
        seconds = perf_counter() - start
        if group:
            seconds = max(group.all_gather(seconds, tag="seconds"))
        rates.append((trainer.tokens - before) / seconds)
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p._read())
    slots = sum((len(m) + len(v)) * 4 for m, v, _ in opt.moments.values())
    if trainer.memory_plan().optimizer_bytes != slots:
        raise AssertionError("Unexpected AdamW state size")
    if group and len(set(group.all_gather(digest.hexdigest(), tag="weights"))) != 1:
        raise AssertionError("Worker weights differ")
    return dict(transport=group.transport if group else "single process",
                optimizer_bytes=group.all_gather(slots, tag="slots") if group else [slots],
                tokens_per_second=median(rates), rounds_tokens_per_second=rates,
                mean_training_loss=sum(losses) / len(losses), weight_sha256=digest.hexdigest())


def compare(world_size=2, batch=2, steps=50, rounds=3):
    if world_size < 2 or min(batch, steps, rounds) < 1:
        raise ValueError("Use at least two workers and positive batch, step and round counts")
    with TemporaryDirectory() as tmp, hm.backend("reference"):
        path = Path(tmp) / "train.hmt"
        hm.prepare_tokens(path, [TRAIN.read_text(encoding="utf-8")])
        single = _worker(None, path, batch * world_size, steps, rounds, False)
        replicated, sharded = [hm.distributed.run(_worker, path, batch, steps, rounds, flag,
                                                  world_size=world_size) for flag in (False, True)]
    if replicated["weight_sha256"] != sharded["weight_sha256"]:
        raise AssertionError("Sharding changed the model weights")
    if sum(sharded["optimizer_bytes"]) != single["optimizer_bytes"][0]:
        raise AssertionError("Optimizer slots are missing or duplicated")
    return dict(hemera=hm.__version__, backend="reference", system=platform.system(),
                machine=platform.machine(), python=platform.python_version(), world_size=world_size,
                global_batch=batch * world_size, context=CONFIG.context_length, warmup_steps=3,
                steps_per_round=steps, rounds=rounds, single=single, replicated=replicated, sharded=sharded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2, help="Sequences per worker")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(compare(args.world_size, args.batch_size, args.steps, args.rounds),
                     allow_nan=False, indent=2))
