"""Compare dense and sparse decoders, or benchmark ragged matrix products."""
import argparse
from dataclasses import replace
import json
import math
import platform
from statistics import median
from time import perf_counter

import hemera as hm
from .compare_optimizers import BATCH_SIZE, PEAK, evaluate, validation_batches
from .model import CONFIG, TRAIN, VALIDATION


def products(repeats):
    """Compare one grouped operation with pre-split inputs in one ordinary tape."""
    hm.manual_seed(29)
    counts = (25, 29, 17, 19, 27, 18, 30, 21)
    inputs = hm.randn(sum(counts), 32, requires_grad=True)
    weights = [hm.randn(64, 32, requires_grad=True) for _ in counts]
    pieces = []
    start = 0
    for count in counts:
        pieces.append(hm.tensor(inputs[start:start+count], requires_grad=True))
        start += count
    grouped = hm.nn.grouped_matmul(inputs, weights, counts, transpose_right=True).square().mean()
    separate = [(x @ w.T).square().sum() for x, w in zip(pieces, weights, strict=True)]
    loss = separate[0]
    for value in separate[1:]:
        loss = loss + value
    separate_loss = loss / (sum(counts) * 64)
    jobs = (("grouped", grouped, [inputs]), ("separate", separate_loss, pieces))
    times = {"grouped": [], "separate": []}
    for i in range(repeats + 2):
        values = []
        for name, objective, params in (jobs if i % 2 == 0 else jobs[::-1]):
            for p in [*params, *weights]:
                p.zero_grad()
            start_time = perf_counter()
            values.append(objective.backward_and_item())
            elapsed = perf_counter() - start_time
            if i >= 2:
                times[name].append(elapsed * 1000)
        if not math.isclose(*values, rel_tol=5e-5):
            raise AssertionError(f"Grouped loss differs from independent products {values}")
    return dict(backend=hm.get_backend(), group_rows=counts, shape=[32, 64], repeats=repeats,
                grouped_ms=median(times["grouped"]), separate_ms=median(times["separate"]),
                speedup=median(times["separate"]) / median(times["grouped"]))


def train(cfg, name, seed, batches, validation):
    hm.manual_seed(seed)
    model = hm.nn.CausalLM(cfg)
    opt = hm.optim.AdamW(model.parameters(), lr=PEAK, betas=(0.9, 0.95))
    plan = hm.plan(model, optimizer=opt, batch_size=BATCH_SIZE)
    schedule = hm.LRSchedule(PEAK, len(batches), min(5, len(batches) - 1), minimum=0.0003)
    before = evaluate(model, validation)
    hm.manual_seed(seed + 505)  # align dropout after different initializations
    start_time = perf_counter()
    for step, (x, y) in enumerate(batches):
        opt.lr = schedule(step)
        opt.zero_grad()
        model.loss(x, y).backward_and_item()
        hm.optim.clip_grad_norm_(opt.params, 1.0)
        opt.step()
    seconds = perf_counter() - start_time
    after = evaluate(model, validation)
    model.eval()
    counts = []
    if cfg.moe:
        with hm.no_grad():
            _, routes = model.forward_with_routing(validation[0][0], targets=validation[0][1])
            counts = [list(map(int, r.counts._read())) for r in routes]
    return dict(model=name, seed=seed, parameters=plan.parameter_count, active=plan.active_parameter_count,
                initial_loss=before, final_loss=after, seconds=seconds, first_validation_batch_counts=counts,
                tokens_per_second=len(batches) * BATCH_SIZE * cfg.context_length / seconds)


def compare(steps, seeds):
    validation = list(validation_batches(VALIDATION.read_bytes()))
    sparse = replace(CONFIG, hidden=CONFIG.hidden // 2, moe=hm.nn.MoEConfig())
    models = ((CONFIG, "dense"), (sparse, "moe"))
    runs = []
    for i, seed in enumerate(seeds):
        train_data = hm.ByteCorpus(TRAIN.read_bytes(), batch_size=BATCH_SIZE,
                                   context_length=CONFIG.context_length, seed=seed * 1_000_003)
        batches = [train_data.batch(step) for step in range(steps)]
        for cfg, name in (models if i % 2 == 0 else models[::-1]):
            runs.append(train(cfg, name, seed, batches, validation))
    medians = {name: {k: median(r[k] for r in runs if r["model"] == name)
                      for k in ("final_loss", "tokens_per_second", "parameters", "active")}
               for _, name in models}
    return dict(hemera=hm.__version__, backend=hm.get_backend(), machine=platform.machine(),
                system=platform.system(), python=platform.python_version(), steps=steps, seeds=seeds,
                batch_size=BATCH_SIZE, context=CONFIG.context_length, validation_targets=sum(n for _, _, n in validation),
                runs=runs, medians=medians)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="reference")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 23])
    parser.add_argument("--products", action="store_true")
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive counts and distinct seeds")
    with hm.backend(args.backend):
        if args.products:
            print(json.dumps(products(args.repeats), indent=2, allow_nan=False))
        else:
            result = compare(args.steps, args.seeds)
            print(json.dumps(result if args.json else result["medians"], indent=2, allow_nan=False))
