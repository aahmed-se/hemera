"""Interleave ordinary and compiled FP32 training passes on identical tensors."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from typing import Any

import hemera as hm
from .model import CONFIG, TRAIN


def _measure(fn, parameters, repeats) -> dict[str, Any]:
    compiled = hm.compile(fn)
    paths = {"eager": fn, "compiled": compiled}
    durations: dict[str, list[float]] = {name: [] for name in paths}
    warmup = {}
    max_error = 0.
    losses: dict[str, float] = {}
    for i in range(repeats + 1):
        snapshots = {}
        order = list(paths) if i % 2 == 0 else list(reversed(paths))
        for name in order:
            for p in parameters:
                p.zero_grad()
            start = perf_counter()
            losses[name] = paths[name]().backward_and_item()
            elapsed = perf_counter() - start
            if i:
                durations[name].append(elapsed)
            else:
                warmup[name] = elapsed
            snapshots[name] = [p.grad._read()[:] for p in parameters]
        if not math.isclose(losses["compiled"], losses["eager"], rel_tol=3e-5, abs_tol=2e-5):
            raise AssertionError(losses)
        for x, y in zip(snapshots["compiled"], snapshots["eager"], strict=True):
            for a, b in zip(x, y, strict=True):
                if not math.isclose(a, b, abs_tol=2e-5, rel_tol=3e-5):
                    raise AssertionError(f"Gradient mismatch {a} vs {b}")
                max_error = max(max_error, abs(a - b))
    medians = {name: median(values)*1000 for name, values in durations.items()}
    return dict(losses=losses, max_gradient_error=max_error, seconds=durations, first_seconds=warmup,
                median_ms=medians, speedup=medians["eager"] / medians["compiled"],
                compiler=asdict(compiled.stats))


def compare(workload, devices, repeats):
    hm.manual_seed(7)
    if workload == "pointwise":
        x, y = [hm.randn(256, 256, requires_grad=True) for _ in range(2)]
        w = hm.ones(256, requires_grad=True)
        return _measure(lambda: hm.nn.rms_norm(hm.nn.swiglu(x, y), w).square().mean(), [x, y, w], repeats)
    cfg = replace(CONFIG, hidden=32, dropout=0., moe=hm.nn.MoEConfig())
    model = hm.nn.CausalLM(cfg)
    tokens = 2 * cfg.context_length
    ids = list(TRAIN.read_bytes()[:tokens+1])
    data = hm.tensor(ids[:-1]).reshape(2, cfg.context_length)
    targets = hm.tensor(ids[1:]).reshape(2, cfg.context_length)
    parallel = workload == "experts"
    with hm.ExpertParallel(model, devices) if parallel else nullcontext():
        return _measure(lambda: model.loss(data, targets), list(model.parameters()), repeats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=11)
    p.add_argument("--workload", choices=("all", "pointwise", "grouped", "experts"), default="all")
    p.add_argument("--expert-devices", nargs="+", default=["cpu", "cpu"])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("Expected positive repeats")
    workloads = ["pointwise", "grouped", "experts"] if args.workload == "all" else [args.workload]
    runs = {}
    for mode in workloads:
        run = compare(mode, args.expert_devices, args.repeats)
        runs[mode] = run
        ms = run["median_ms"]
        print(f"{mode}   Eager {ms['eager']:.3f} ms   Compiled {ms['compiled']:.3f} ms   "
              f"{run['speedup']:.2f}x   Max gradient error {run['max_gradient_error']:.3g}", flush=True)
    if args.out:
        result = dict(version=hm.__version__, python=platform.python_version(), platform=platform.platform(),
                      repeats=args.repeats, devices=args.expert_devices, runs=runs)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
