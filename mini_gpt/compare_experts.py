"""Compare grouped and expert-parallel mini-GPT losses, gradients and warm timings."""
import argparse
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


def compare(devices, repeats):
    cfg = replace(CONFIG, hidden=32, dropout=0., moe=hm.nn.MoEConfig())
    hm.manual_seed(7)
    grouped, parallel = hm.nn.CausalLM(cfg), hm.nn.CausalLM(cfg)
    parallel.load_state_dict(grouped.state_dict())
    batch = 2
    tokens = batch * cfg.context_length
    ids = list(TRAIN.read_bytes()[:tokens + 1])
    x = hm.tensor(ids[:-1]).reshape(batch, cfg.context_length)
    y = hm.tensor(ids[1:]).reshape(batch, cfg.context_length)

    def run(model):
        model.zero_grad()
        return model.loss(x, y).backward_and_item()

    times: dict[str, list[float]] = {"grouped": [], "parallel": []}
    runners = (("grouped", grouped), ("parallel", parallel))
    worst = 0.
    losses: dict[str, float] = {}
    with hm.ExpertParallel(parallel, devices) as ep:
        for i in range(repeats + 1):
            for name, model in runners[::1 if i % 2 == 0 else -1]:
                start = perf_counter()
                losses[name] = run(model)
                elapsed = perf_counter() - start
                if i:
                    times[name].append(elapsed)
            if not math.isclose(losses["parallel"], losses["grouped"], abs_tol=2e-5, rel_tol=3e-5):
                raise AssertionError(losses)
            for (name, left), (_, right) in zip(grouped.named_parameters(), parallel.named_parameters(), strict=True):
                if left.grad is None or right.grad is None:
                    raise AssertionError(f"Missing gradient for {name}")
                for a, b in zip(left.grad._read(), right.grad._read(), strict=True):
                    if not math.isclose(a, b, abs_tol=2e-5, rel_tol=3e-5):
                        raise AssertionError((name, a, b))
                    worst = max(worst, abs(a - b))
    return dict(devices=devices, tokens=tokens, repeats=repeats, warmups=1,
                parameters=sum(p.numel() for p in parallel.parameters()), losses=losses,
                max_gradient_error=worst, seconds=times,
                median_ms={k: 1000 * median(t) for k, t in times.items()},
                stats_including_warmup=[asdict(s) for s in ep.stats])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-devices", nargs="+", default=["cpu", "cpu"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected positive repeats")
    data: dict[str, Any] = dict(version=hm.__version__, python=platform.python_version(), platform=platform.platform(),
                **compare(args.expert_devices, args.repeats))
    print(f"Grouped {data['median_ms']['grouped']:.3f} ms   Expert parallel {data['median_ms']['parallel']:.3f} ms")
    print(f"Max absolute gradient error {data['max_gradient_error']:.3g}")
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
