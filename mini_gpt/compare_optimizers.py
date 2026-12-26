"""Paired AdamW and hybrid Muon runs on the bundled byte-level mini-GPT."""
import argparse
import json
import math
import platform
from statistics import median
from time import perf_counter

import hemera as hm
from .model import CONFIG, TRAIN, VALIDATION

BATCH_SIZE = 4
PEAK = 0.003
MUON_PEAK = 0.02


def validation_batches(raw: bytes):
    """Score every next byte once, with the same context resets in both arms."""
    width = CONFIG.context_length
    for start in range(0, len(raw) - 1, 8 * width):
        block = raw[start:start + 8 * width + 1]
        count = len(block) - 1
        pad = -count % width
        shape = ((count + pad) // width, width)
        x = hm.tensor(list(block[:-1]) + [0] * pad, dtype=hm.int32).reshape(shape)
        y = hm.tensor(list(block[1:]) + [-100] * pad, dtype=hm.int32).reshape(shape)
        yield x, y, count


def evaluate(model, batches):
    model.eval()
    with hm.no_grad():
        total = sum(model.loss(x, y).item() * count for x, y, count in batches)
    model.train()
    return total / sum(count for _, _, count in batches)


def run(name, seed, batches, validation):
    hm.manual_seed(seed)
    model = hm.nn.CausalLM(CONFIG)
    schedule = hm.LRSchedule(PEAK, len(batches), min(5, len(batches) - 1), minimum=0.0003)
    if name == "muon":
        opt = hm.optim.MuonWithAdamW.for_decoder(model, lr=PEAK, muon_lr=MUON_PEAK)
    else:
        opt = hm.optim.AdamW(model.parameters(), lr=PEAK, betas=(0.9, 0.95), weight_decay=0.01)
    state = hm.plan(model, optimizer=opt, batch_size=BATCH_SIZE).optimizer_bytes
    initial = evaluate(model, validation)
    start = perf_counter()
    for step, (x, y) in enumerate(batches):
        opt.lr = schedule(step)
        opt.zero_grad()
        model.loss(x, y).backward_and_item()
        hm.optim.clip_grad_norm_(opt.params, 1.0)
        opt.step()
    elapsed = perf_counter() - start
    final = evaluate(model, validation)
    if not math.isfinite(final):
        raise ArithmeticError(f"{name} diverged on seed {seed}")
    return dict(optimizer=name, seed=seed, initial_loss=initial, final_loss=final,
                optimizer_bytes=state, seconds=elapsed,
                tokens_per_second=len(batches) * BATCH_SIZE * CONFIG.context_length / elapsed)


def compare(steps, seeds):
    validation = tuple(validation_batches(VALIDATION.read_bytes()))
    names = ("adamw", "muon")
    runs = []
    for i, seed in enumerate(seeds):
        train = hm.ByteCorpus(TRAIN.read_bytes(), batch_size=BATCH_SIZE,
                              context_length=CONFIG.context_length, seed=seed * 1_000_003)
        batches = tuple(train.batch(step) for step in range(steps))
        for name in (names if i % 2 == 0 else names[::-1]):
            runs.append(run(name, seed, batches, validation))
        if runs[-1]["initial_loss"] != runs[-2]["initial_loss"]:
            raise AssertionError("Paired runs did not start from the same validation loss")
    summary = {}
    for name in names:
        summary[name] = {key: median(r[key] for r in runs if r["optimizer"] == name)
                         for key in ("final_loss", "tokens_per_second", "optimizer_bytes")}
    return dict(hemera=hm.__version__, backend=hm.get_backend(), machine=platform.machine(),
                system=platform.system(), python=platform.python_version(), steps=steps, seeds=seeds,
                batch_size=BATCH_SIZE, context=CONFIG.context_length, lr=PEAK, muon_lr=MUON_PEAK,
                validation_targets=sum(n for _, _, n in validation), runs=runs, medians=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 23])
    parser.add_argument("--backend", choices=("reference", "parallel", "accelerate"), default="reference")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive step count and distinct seeds")
    with hm.backend(args.backend):
        result = compare(args.steps, args.seeds)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(f"Medians for {len(args.seeds)} seeds, {args.steps} updates on {args.backend}")
        for label, data in result["medians"].items():
            print(f"{label:6}  {data['final_loss']:.4f} nats/byte   "
                  f"{data['tokens_per_second']:,.0f} tokens/s   {data['optimizer_bytes']:,} state bytes")
