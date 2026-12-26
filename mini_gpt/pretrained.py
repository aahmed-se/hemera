"""Generate from local GGUF or SafeTensors weights, or explicitly cache a public Hub model."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

import hemera as hm
from ._memory import MemoryOptions, memory_args, memory_options


class _LoadOptions(MemoryOptions):
    mesh: hm.DeviceMesh | None
    device: str | None
    dtype: str | None
    kv_dtype: str
    context_length: int | None
    partitions: int | None
    revision: str
    cache_dir: Path | None
    download: bool


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="GGUF file, SafeTensors directory or public owner/model ID")
    p.add_argument(
        "--download", action="store_true", help="Enable a first public Hub download into --cache-dir"
    )
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--revision", default="main")
    placement = p.add_mutually_exclusive_group()
    placement.add_argument("--mesh", nargs="+")
    placement.add_argument("--device", help="auto, cpu, metal, webgpu, nvidia:N or vulkan:N")
    p.add_argument(
        "--plan-only", action="store_true", help="Print buffer sizes without loading model weights"
    )
    p.add_argument(
        "--format",
        choices=("gguf", "float32", "int8", "int4"),
        help="Keep GGUF blocks by default on all devices. SafeTensors default to float32.",
    )
    memory_args(p)
    p.add_argument("--context-length", type=int)
    p.add_argument("--partitions", type=int, help="Exact projection partition count, default automatic")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--profile", type=Path)
    args = p.parse_args(argv)
    if args.tokens < 1:
        p.error("Expected a positive number of tokens")
    start = perf_counter()
    try:
        options = _LoadOptions(
            mesh=hm.DeviceMesh(args.mesh) if args.mesh else None,
            device=args.device,
            dtype=args.format,
            kv_dtype=args.kv_dtype,
            context_length=args.context_length,
            partitions=args.partitions,
            revision=args.revision,
            cache_dir=args.cache_dir,
            download=args.download,
            **memory_options(args),
        )
        if args.plan_only:
            print(json.dumps(hm.plan_pretrained(args.source, **options).summary(), indent=2))
            return
        with hm.from_pretrained(args.source, **options) as model:
            elapsed = perf_counter() - start
            tok = model.tokenizer
            if tok is None:
                raise ValueError("Missing tokenizer")
            ids = (
                tok.apply_chat_template([{"role": "user", "content": args.prompt}])
                if args.chat
                else tok.encode(args.prompt)
            )
            assert isinstance(ids, list)
            pages = model.cache_pages(len(ids) + args.tokens - 1)
            with (
                hm.ContinuousBatcher(model, max_batch_size=1, num_pages=max(1, pages)) as batch,
                hm.profiler.profile() if args.profile else nullcontext() as trace,
            ):
                generated = []
                first = None
                t = perf_counter()
                batch.submit(ids, args.tokens)
                while batch:
                    for event in batch.step():
                        if first is None:
                            first = perf_counter() - t
                        generated.append(event.token_id)
                    if trace is not None:
                        trace.step()
                seconds = perf_counter() - t
                cache = batch.cache
                assert isinstance(cache, hm.PagedKVCache)
                result = dict(
                    text=tok.decode(generated, skip_special_tokens=True),
                    token_ids=generated,
                    mesh=model.mesh.devices,
                    load_seconds=elapsed,
                    first_token_seconds=first,
                    seconds=seconds,
                    prompt_tokens=len(ids),
                    format=model.format,
                    weight_bytes=model.weight_bytes,
                    memory=model.memory_summary(),
                    device_weight_bytes=model.device_bytes,
                    kv_bytes=cache.nbytes,
                    transfers=cache.transfers,
                    execution=cache.execution_stats,
                )
            if trace is not None:
                trace.save(args.profile)
                hm.profiler.merge(args.profile, 1)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, TypeError, BufferError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
