"""Time prompt prefill and incremental decoding at fixed context lengths."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import hemera as hm
from ._memory import memory_args, memory_options


def measure(model, size, steps, repeats):
    tok = model.tokenizer
    if tok is None:
        raise ValueError("Expected an embedded tokenizer")
    seed = tok.encode("The sun rises in the east and sets in the west. ")
    if not seed or size < 1 or steps < 1 or repeats < 1 or size + steps > model.config.context_length:
        raise ValueError("Use a positive length, decode count and repeat count within the model context")
    prompt = (seed * ((size + len(seed) - 1) // len(seed)))[:size]
    first, decode = [], []
    reference = None
    pages = model.cache_pages(size + steps)
    with model.cache(max_sequences=1, page_size=16, num_pages=pages, share_prefix=False) as cache:
        for trial in range(1 + repeats):
            output = []
            start = perf_counter()
            scores = cache.append({0: prompt})._read()
            output.append(scores.index(max(scores)))
            ready = perf_counter()
            for _ in range(steps):
                scores = cache.append({0: [output[-1]]})._read()
                output.append(scores.index(max(scores)))
            done = perf_counter()
            cache.release(0)
            if trial:
                if output != reference:
                    raise ValueError("Inconsistent greedy token IDs")
                first.append(ready - start)
                decode.append(done - ready)
            else:
                reference = output
        return dict(
            prompt_tokens=size,
            decode_steps=steps,
            generated_ids=reference,
            prefill_seconds=first,
            decode_seconds=decode,
            median_prefill_tokens_s=size / median(first),
            median_decode_tokens_s=steps / median(decode),
            execution=cache.execution_stats,
            transfers=cache.transfers,
            kv_bytes=cache.nbytes,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", default="webgpu")
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--partitions", type=int)
    memory_args(parser)
    args = parser.parse_args()
    options = {} if args.partitions is None else {"partitions": args.partitions}
    try:
        with hm.from_pretrained(
            args.path, device=args.device, kv_dtype=args.kv_dtype, **options, **memory_options(args)
        ) as model:
            runs = [measure(model, size, args.steps, args.repeats) for size in args.lengths]
            print(
                json.dumps(
                    dict(
                        version=hm.__version__,
                        model=args.path.name,
                        device=str(model.mesh.devices[0]),
                        format=model.format,
                        kv_dtype=args.kv_dtype,
                        partitions=len(model.partitions),
                        repeats=args.repeats,
                        runs=runs,
                        memory=model.memory_summary(),
                    ),
                    indent=2,
                )
            )
    except (TypeError, ValueError, BufferError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
