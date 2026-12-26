"""Compare independent and shared live prefixes on one device using the same four requests."""
import argparse
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns
from typing import Literal

import hemera as hm
from .finetune import read_base
from .model import DEMO


def compare(device="cpu", fmt: Literal["dense","int4","int8"] = "int4",
            kv_dtype: Literal["float32","float16"] = "float32", repeats=7):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Expected at least one repetition")
    model = read_base(DEMO).eval()
    if fmt != "dense":
        model = hm.nn.QuantizedLM(model, fmt).eval()
    prompts = [hm.ByteTokenizer.encode("The model trains"+tail) for tail in " ab!"]
    expected = [model.generate(ids, 4)[-4:] for ids in prompts]
    results = []
    for share in (False, True):
        with hm.ContinuousBatcher(model, device=device, kv_dtype=kv_dtype, max_batch_size=4,
                                  page_size=4, max_batch_tokens=68, share_prefix=share) as batch:
            cache = batch.cache
            assert isinstance(cache, hm.PagedKVCache)

            def run():
                start = perf_counter_ns()
                answers = {batch.submit(ids,4):[] for ids in prompts}
                while batch:
                    for event in batch.step():
                        answers[event.request_id].append(event.token_id)
                elapsed = (perf_counter_ns()-start)/1e6
                if list(answers.values()) != expected:
                    raise AssertionError("Greedy outputs differ from the matching CPU model")
                if batch.stats.used_pages or batch.stats.reserved_pages:
                    raise AssertionError("Page leak after the batch")
                return elapsed

            cold = run()
            times = [run() for _ in range(repeats-1)]
            old, transfers, plans = batch.stats, cache.transfers, cache.execution_stats
            times.append(run())
            stats = batch.stats
            results.append(dict(share_prefix=share, warmup_ms=cold, median_ms=median(times),
                                generated_tokens_s=16000/median(times), samples_ms=times,
                                forwarded_tokens=stats.forwarded_tokens-old.forwarded_tokens,
                                peak_pages=stats.peak_pages, pool_bytes=cache.nbytes, weight_bytes=cache.weight_bytes,
                                transfers={k:v-transfers[k] for k,v in cache.transfers.items()},
                                execution={k:v-plans[k] for k,v in cache.execution_stats.items()}))
    return dict(version=hm.__version__, python=platform.python_version(), platform=platform.platform(),
                device=device, format=fmt, kv_dtype=kv_dtype, requests=4, shared_prompt_tokens=16,
                generated_tokens=16, cpu_token_ids=expected, runs=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--format", choices=("dense","int4","int8"), default="int4")
    p.add_argument("--kv-dtype", choices=("float32","float16"), default="float32")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("Expected at least one repetition")
    data = compare(args.device, args.format, args.kv_dtype, args.repeats)
    print(json.dumps(data, indent=2))
    if args.out:
        args.out.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
