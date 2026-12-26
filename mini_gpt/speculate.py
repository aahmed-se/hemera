"""Generate with a local draft checkpoint or prompt lookup. Compare against ordinary decoding."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import hemera as hm
from ._memory import memory_args, memory_options


def _compare(ordinary, speculative, repeats):
    """One warm-up each, then alternate the first method in each timed pair."""
    reference = ordinary()
    matches = speculative() == reference
    times = {"ordinary": [], "speculative": []}
    runs = (("ordinary", ordinary), ("speculative", speculative))
    result = []
    for i in range(repeats):
        for name, fn in runs[::-1] if i % 2 else runs:
            start = perf_counter()
            ids = fn()
            times[name].append(perf_counter() - start)
            matches &= ids == reference
            if name == "speculative":
                result = ids
    seconds = {key: median(samples) for key, samples in times.items()}
    return result, dict(
        warmups=1,
        repeats=repeats,
        same_tokens=matches,
        ordinary_ids=reference,
        seconds=times,
        median_seconds=seconds,
        tokens_per_second={k: len(reference) / t for k, t in seconds.items()} if matches else None,
        speedup=seconds["ordinary"] / seconds["speculative"] if matches else None,
    )


def run(args):
    with ExitStack() as stack:
        target = stack.enter_context(
            hm.from_pretrained(
                args.source, device=args.device, kv_dtype=args.kv_dtype, **memory_options(args)
            )
        )
        tok = target.tokenizer
        if tok is None:
            raise ValueError("Missing tokenizer")
        ids = (
            tok.apply_chat_template([{"role": "user", "content": args.prompt}])
            if args.chat
            else tok.encode(args.prompt)
        )
        assert isinstance(ids, list)
        draft = "lookup"
        if args.draft != "lookup":
            draft = stack.enter_context(
                hm.from_pretrained(
                    args.draft,
                    device=args.draft_device or args.device,
                    kv_dtype=args.kv_dtype,
                    staging_bytes=memory_options(args)["staging_bytes"],
                )
            )
        decoder = hm.SpeculativeDecoder(
            target, draft, draft_tokens=args.draft_tokens, adaptive=not args.fixed, page_size=args.page_size
        )
        samples = dict(temperature=args.temperature, top_k=args.top_k, seed=args.seed)

        def ordinary():
            return target.generate(ids, args.tokens, page_size=args.page_size, **samples)[len(ids) :]

        def speculative():
            return decoder.generate(ids, args.tokens, **samples)[len(ids) :]

        if args.repeats:
            generated, benchmark = _compare(ordinary, speculative, args.repeats)
        else:
            generated, benchmark = speculative(), None
        stats = decoder.stats.summary()
        if args.profile:
            with hm.profiler.profile() as trace:
                captured = speculative()
            trace.save(args.profile)
            hm.profiler.merge(args.profile, 1)
            if captured != generated:
                raise RuntimeError("Profile replay changed token IDs")
        return dict(
            text=tok.decode(generated, skip_special_tokens=True),
            token_ids=generated,
            prompt=args.prompt,
            chat=args.chat,
            prompt_ids=ids,
            seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            max_tokens=args.tokens,
            target=Path(args.source).name,
            devices=target.mesh.devices,
            target_weight_bytes=target.weight_bytes,
            kv_dtype=args.kv_dtype,
            draft=Path(args.draft).name,
            draft_tokens=args.draft_tokens,
            draft_devices=[] if isinstance(draft, str) else draft.mesh.devices,
            draft_weight_bytes=0 if isinstance(draft, str) else draft.weight_bytes,
            adaptive=not args.fixed,
            page_size=args.page_size,
            sliding_window=args.sliding_window,
            stats=stats,
            benchmark=benchmark,
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="Target GGUF or SafeTensors directory")
    p.add_argument("--draft", default="lookup", help="Local draft model with matching IDs, or lookup")
    p.add_argument("--device", default="cpu")
    p.add_argument("--draft-device", help="Draft placement, defaults to the target device")
    p.add_argument("--draft-tokens", type=int, default=3)
    p.add_argument("--fixed", action="store_true", help="Disable adaptive width and cooldown")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--page-size", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int)
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--profile", type=Path, help="Record a separate speculative run")
    p.add_argument("--repeats", type=int, default=0, help="Number of timed pairs after warm-up")
    memory_args(p)
    args = p.parse_args(argv)
    if args.tokens < 1 or args.repeats < 0:
        p.error("Expected positive tokens and nonnegative repeats")
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
    except (ValueError, TypeError, BufferError, OSError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
