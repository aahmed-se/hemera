"""Paired precision runs and isolated causal attention measurements."""
import argparse
from dataclasses import replace
import json
import math
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter

import hemera as hm
from .compare_optimizers import BATCH_SIZE, PEAK, evaluate, validation_batches
from .model import CONFIG, TRAIN, VALIDATION


def training(dtype, seed, batches, validation):
    hm.manual_seed(seed)
    model = hm.nn.CausalLM(CONFIG)
    opt = hm.optim.AdamW(model.parameters(), lr=PEAK, betas=(0.9, 0.95))
    scaler = hm.GradScaler() if dtype == "float16" else None
    schedule = hm.LRSchedule(PEAK, len(batches), min(5, len(batches) - 1), minimum=0.0003)
    start = perf_counter()
    for i, (x, y) in enumerate(batches):
        opt.lr = schedule(i)
        opt.zero_grad()
        with hm.autocast(dtype if dtype != "float32" else "float16", enabled=dtype != "float32"):
            loss = model.loss(x, y)
        if scaler is not None:
            scaler.backward(loss)
            if not scaler.step(opt, max_grad_norm=1.):
                raise FloatingPointError("Overflow in timed step. Use the trainer for automatic retries")
        else:
            loss.backward_and_item()
            hm.optim.clip_grad_norm_(opt.params, 1.)
            opt.step()
    seconds = perf_counter() - start
    # Evaluate all learned weights at the same precision.
    return dict(precision=dtype, seed=seed, final_loss=evaluate(model, validation),
                seconds=seconds, tokens_per_second=len(batches) * BATCH_SIZE * CONFIG.context_length / seconds)


def compare(steps, seeds):
    validation = list(validation_batches(VALIDATION.read_bytes()))
    modes = ["float32", "float16", "bfloat16"]
    runs = []
    for i, seed in enumerate(seeds):
        data = hm.ByteCorpus(TRAIN.read_bytes(), batch_size=BATCH_SIZE,
                             context_length=CONFIG.context_length, seed=seed * 1_000_003)
        batches = [data.batch(step) for step in range(steps)]
        pos = i % len(modes)
        for dtype in modes[pos:] + modes[:pos]:
            runs.append(training(dtype, seed, batches, validation))
    medians = {mode: {key: median(r[key] for r in runs if r["precision"] == mode)
                      for key in ("tokens_per_second", "final_loss")} for mode in modes}
    return dict(steps=steps, seeds=seeds, batch_size=BATCH_SIZE, context=CONFIG.context_length,
                validation_targets=sum(n for _, _, n in validation), runs=runs, medians=medians)


def attention(method, length, repeats):
    hm.manual_seed(7)
    q, k, v = [hm.randn(length, 32, requires_grad=True) for _ in range(3)]
    objective = hm.nn.scaled_dot_product_attention(q, k, v, implementation=method, is_causal=True).square().mean()
    timings = []
    value = math.nan
    for _ in range(repeats + 1):
        for p in (q, k, v):
            p.zero_grad()
        start = perf_counter()
        value = objective.backward_and_item()
        timings.append(1000 * (perf_counter() - start))
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    except ImportError:
        peak = None
    if method == "dense":
        scores = 8 * length**2
    else:
        cfg = replace(CONFIG, attention=method, heads=1, kv_heads=1, context_length=length)
        scores = hm.plan(cfg).attention_score_bytes
    return dict(implementation=method, length=length, head_width=32, repeats=repeats,
                score_pair_bytes=scores, peak_process_bytes=peak, objective=value,
                median_ms=median(timings[1:]))


def memory_runs(length, repeats, backend):
    results = []
    for method in ("dense", "streaming", "online"):
        if method == "dense" and length > 4096:
            continue
        data = subprocess.check_output([sys.executable, "-m", "mini_gpt.compare_precision",
                                        "--worker", method, "--length", str(length),
                                        "--repeats", str(repeats), "--backend", backend], text=True)
        results.append(json.loads(data))
        if not math.isclose(results[0]["objective"], results[-1]["objective"], abs_tol=2e-6, rel_tol=1e-5):
            raise AssertionError("Attention objectives differ")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 23])
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--backend", default="reference", choices=("reference", "parallel", "accelerate"))
    parser.add_argument("--worker", choices=("dense", "streaming", "online"), help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if (min(args.steps, args.repeats) < 1 or not 32 <= args.length <= 65536 or
            len(set(args.seeds)) != len(args.seeds)):
        parser.error("Use positive counts, a length in [32, 65536] and distinct seeds")
    with hm.backend(args.backend):
        if args.worker:
            print(json.dumps(attention(args.worker, args.length, args.repeats), allow_nan=False))
        else:
            results = compare(args.steps, args.seeds)
            if not args.json:
                del results["runs"]
            report = dict(hemera=hm.__version__, backend=hm.get_backend(), system=platform.system(),
                          machine=platform.machine(), python=platform.python_version(),
                          training=results,
                          attention=memory_runs(args.length, args.repeats, args.backend))
            print(json.dumps(report, indent=2, allow_nan=False))
