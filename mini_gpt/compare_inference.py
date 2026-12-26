"""Compare existing generate(), one paged slot and a continuously refilled pool."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import hemera as hm
from .finetune import read_base
from .model import DEMO

# Deliberately uneven lengths. Keep below the 24-byte context so no path
# needs a window rebuild. Each request emits a fixed number of greedy tokens.
WORK = [(hm.ByteTokenizer.encode(p), n) for p, n in (
    ("The model ", 12), ("Use ", 5), ("A ", 9), ("Weights ", 6),
    ("Batch ", 12), ("How ", 3), ("Data ", 11), ("An ", 6),
    ("The ", 4), ("Parameters ", 8), ("Tensor ", 9), ("A model ", 10),
    ("Train ", 6), ("Input ", 11), ("Step ", 7), ("Test ", 9),
)]


def _serial(model):
    return [model.generate(ids, n)[len(ids):] for ids, n in WORK], {}


def _scheduled(model, slots):
    batch = hm.ContinuousBatcher(model, page_size=4, max_batch_size=slots, max_batch_tokens=64)
    outputs: list[list[int]] = []
    for ids, n in WORK:
        batch.submit(ids, n)
        outputs.append([])
    while batch:
        for event in batch.step():
            outputs[event.request_id].append(event.token_id)
    counters = dict(**asdict(batch.stats), kv_pool_bytes=batch.cache.nbytes, weight_bytes=batch.cache.weight_bytes)
    return outputs, counters


def compare(model, repeats=5):
    runners = {"generate": _serial, "paged_1": lambda m: _scheduled(m, 1), "paged_8": lambda m: _scheduled(m, 8)}
    expected, _ = _serial(model)
    for slots in (1, 8):
        if _scheduled(model, slots)[0] != expected:
            raise AssertionError("Paged warmup disagrees with generate()")
    times: dict[str, list[float]] = {name: [] for name in runners}
    counters = {}
    for i in range(repeats):
        order = list(runners)
        offset = i % len(order)
        for name in order[offset:] + order[:offset]:
            start = perf_counter()
            actual, details = runners[name](model)
            times[name].append(perf_counter() - start)
            if actual != expected:
                raise AssertionError(f"Token mismatch for {name}")
            counters[name] = details
    tokens = sum(n for _, n in WORK)
    return {name: dict(median_seconds=median(t), tokens_per_second=tokens/median(t), seconds=t,
                       **counters[name]) for name, t in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    base = read_base(DEMO).eval()
    data = dict(version=hm.__version__, python=platform.python_version(), platform=platform.platform(),
                backend=hm.get_backend(), requests=len(WORK), prompt_tokens=sum(len(p) for p, _ in WORK),
                generated_tokens=sum(n for _, n in WORK), repeats=args.repeats, page_size=4,
                max_batch_tokens=64, tokens_match=True, float32=compare(base, args.repeats),
                nf4=compare(hm.nn.QuantizedLM(base, "nf4"), args.repeats))
    output = json.dumps(data, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
