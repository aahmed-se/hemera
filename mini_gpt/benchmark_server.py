"""Measure loopback streaming latency and check every answer against direct generation."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from typing import Any

import hemera as hm
from hemera.server import InferenceServer
from .client import complete
from .finetune import read_base
from .model import DEMO

PROMPTS = ("The model ", "A tensor ", "Compute ", "Batch ", "Step ", "We train ", "Loss ", "Tokens ")


async def measure(model, expected, requests, concurrency, tokens, device="cpu", **options):
    async with InferenceServer(model, device=device, max_batch_size=8, max_requests=concurrency, **options).listen() as server:
        await asyncio.to_thread(complete, PROMPTS[0], port=server.port, tokens=tokens, stream=True)
        before: dict[str, Any] = server.metrics()
        queue = iter(range(requests))

        async def client():
            samples = []
            for i in queue:
                text = PROMPTS[i % len(PROMPTS)]
                result = await asyncio.to_thread(complete, text, port=server.port, tokens=tokens, stream=True)
                if result["text"] != expected[text] or result["usage"]["completion_tokens"] != tokens:
                    raise AssertionError(f"Incorrect completion for request {i}")
                samples.append(result)
            return samples

        start = perf_counter()
        results = await asyncio.gather(*(client() for _ in range(concurrency)))
        elapsed = perf_counter() - start
        after: dict[str, Any] = server.metrics()
        if (after["completed"] - before["completed"] != requests or after["outstanding"]
                or after["batch"]["used_pages"] or after["batch"]["reserved_pages"]):
            raise AssertionError("Incomplete requests or unreleased cache pages")
    samples = [s for group in results for s in group]
    first = [t * 1000 for r in samples if (t := r["first_seconds"]) is not None]
    latencies = sorted(r["seconds"] * 1000 for r in samples)
    return dict(device=after["device"], transfers={k: after["transfers"][k]-before["transfers"][k]
                for k in ("input_bytes", "logit_bytes", "token_id_bytes")}, concurrency=concurrency, requests=requests, tokens=tokens * requests,
                tokens_per_second=tokens * requests / elapsed, elapsed_seconds=elapsed,
                first_text_p50_ms=median(first), latency_p50_ms=median(latencies),
                latency_p95_ms=latencies[math.ceil(.95 * requests) - 1],
                peak_batch_size=after["batch"]["peak_batch_size"],
                ticks=after["batch"]["steps"] - before["batch"]["steps"],
                remaining_pages=after["batch"]["used_pages"], latency_ms=latencies)


async def benchmark(requests=64, concurrency=8, tokens=12, device="cpu", fmt=None, **options):
    model = read_base(DEMO).eval()
    if fmt:
        model = hm.nn.QuantizedLM(model, fmt).eval()
    expected = {}
    for text in PROMPTS:
        ids = hm.ByteTokenizer.encode(text)
        output = model.generate(ids, tokens)
        expected[text] = hm.ByteTokenizer.decode(output[len(ids):])
    return [await measure(model, expected, requests, c, tokens, device, **options) for c in (1, concurrency)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kv-dtype", choices=("float32", "float16"), default="float32")
    p.add_argument("--no-share-prefix", dest="share_prefix", action="store_false")
    p.add_argument("--device", default="cpu", help="cpu, metal, webgpu, vulkan:N or nvidia:N")
    p.add_argument("--format", choices=("int4", "int8"))
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--tokens", type=int, default=12)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not 2 <= args.concurrency <= min(32, args.requests) or not 1 <= args.tokens <= 256:
        p.error("Use 2 to 32 clients, at least one request per client and 1 to 256 tokens")
    runs = asyncio.run(benchmark(args.requests, args.concurrency, args.tokens, args.device, args.format,
                                 share_prefix=args.share_prefix, kv_dtype=args.kv_dtype))
    for run in runs:
        label = "client" if run["concurrency"] == 1 else "clients"
        print(f"{run['concurrency']} {label}   {run['tokens_per_second']:.0f} tokens/s   "
              f"First text {run['first_text_p50_ms']:.2f} ms median   "
              f"Latency {run['latency_p95_ms']:.2f} ms p95   Peak batch {run['peak_batch_size']}")
    if args.out:
        args.out.write_text(json.dumps(dict(version=hm.__version__, python=platform.python_version(),
                                            platform=platform.platform(), format=args.format, kv_dtype=args.kv_dtype,
                                            share_prefix=args.share_prefix, runs=runs), indent=2) + "\n")


if __name__ == "__main__":
    main()
