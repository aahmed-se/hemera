"""Continuously batch local mini-GPT requests, optionally recording a trace."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path

import hemera as hm
from .finetune import read_base
from .model import DEMO


def generate(args):
    packed = args.adapter / "base.safetensors" if args.adapter else None
    model = read_base(args.base or (packed if packed and packed.is_file() else DEMO))
    if args.adapter:
        model = hm.nn.AdapterLM.load_adapter(model, args.adapter / "adapter.safetensors")
    elif args.format:
        model = hm.nn.QuantizedLM(model, args.format)
    batch = hm.ContinuousBatcher(model, device=args.device, page_size=args.page_size, num_pages=args.pages,
                                 max_batch_size=args.batch_size, max_batch_tokens=args.batch_tokens,
                                 share_prefix=args.share_prefix, kv_dtype=args.kv_dtype)
    prompts = args.prompt or ["The model ", "We train ", "A tensor "]
    sequences = [hm.ByteTokenizer.encode(p) for p in prompts]
    for i, tokens in enumerate(sequences):
        batch.submit(tokens, args.tokens, temperature=args.temperature, top_k=args.top_k, seed=args.seed + i)
    with hm.profiler.profile() if args.profile else nullcontext() as trace:
        while batch:
            for event in batch.step():
                sequences[event.request_id].append(event.token_id)
                if args.stream:
                    print(json.dumps(asdict(event)), flush=True)
            if trace is not None:
                trace.step()
    if trace is not None:
        trace.save(args.profile)
        hm.profiler.merge(args.profile, 1)
    batch.close()
    assert isinstance(batch.cache, hm.PagedKVCache)
    return dict(prefix=batch.cache.prefix_stats, execution=batch.cache.execution_stats, kv_dtype=args.kv_dtype,
                device=str(batch.cache.device), transfers=batch.cache.transfers, text=[hm.ByteTokenizer.decode(ids) for ids in sequences],
                stats=asdict(batch.stats), pool_bytes=batch.cache.nbytes, weight_bytes=batch.cache.weight_bytes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kv-dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--no-share-prefix", dest="share_prefix", action="store_false")
    parser.add_argument("--device", default="cpu", help="cpu, metal, webgpu, vulkan:N or nvidia:N")
    parser.add_argument("--base", type=Path, help="Dense or packed mini-GPT checkpoint")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--adapter", type=Path, help="Fine-tuning run directory")
    group.add_argument("--format", choices=("int8", "int4", "nf4"), help="Pack a dense model before decoding")
    parser.add_argument("--prompt", action="append", help="Repeat to submit more requests")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-tokens", type=int, default=32, help="Maximum input tokens per tick")
    parser.add_argument("--page-size", type=int, default=4)
    parser.add_argument("--pages", type=int)
    parser.add_argument("--tokens", type=int, default=12, help="New tokens per request")
    parser.add_argument("--temperature", type=float, default=0.)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stream", action="store_true", help="Emit one JSON line per token before the final result")
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args(argv)
    try:
        result = generate(args)
    except (BufferError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=None if args.stream else 2))


if __name__ == "__main__":
    main()
