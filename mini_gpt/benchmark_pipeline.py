"""Paired sharded training comparison with one warmup update per schedule."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from statistics import median
from time import perf_counter

import hemera as hm
from .model import TRAIN, VALIDATION


def _digest(net):
    digest = hashlib.sha256()
    for name, p in net.named_parameters():
        digest.update(name.encode())
        digest.update(p.cpu()._packed())
    return digest.hexdigest()


def _run(cfg, data, validation, args, pipeline):
    hm.manual_seed(args.seed)
    count = args.accumulation
    with ExitStack() as stack:
        streams = [stack.enter_context(hm.Stream(d, webgpu_batch_size=16)) for d in args.devices]
        model = hm.ShardedLM(
            cfg, streams, checkpoint_blocks=args.checkpoint_blocks, loss_chunk_size=args.loss_chunk_size
        )
        opt = hm.optim.AdamW(model.parameters(), lr=0.003)

        def inputs(pair):
            x, y = pair
            return model.input_stream.tokens(x), model.output_stream.tokens(y)

        def update(step):
            opt.zero_grad()
            batches = [inputs(data.batch(step * count + i)) for i in range(count)]
            window = None
            if pipeline:
                window = model.pipeline_backward(batches).summary()
            else:
                for ids, labels in batches:
                    (model.loss(ids, labels) * (1 / count)).backward()
            opt.step()
            return window

        update(0)
        model.synchronize()
        for s in streams:
            s.reset_peak_memory_stats()
        start_stats = [s.stats for s in streams]
        start = perf_counter()
        measured = [update(i + 1) for i in range(args.steps)]
        model.synchronize()
        elapsed = perf_counter() - start
        windows = [w for w in measured if w is not None]
        stats = [s.stats for s in streams]
        tokens = args.steps * count * args.batch_size * args.length
        uploads = sum(s.upload_bytes - t.upload_bytes for s, t in zip(stats, start_stats, strict=True))
        downloads = sum(s.download_bytes - t.download_bytes for s, t in zip(stats, start_stats, strict=True))
        expected = 8 * tokens * cfg.width * (len(streams) - 1 + int(cfg.tie_embeddings))
        if downloads != expected or uploads != expected + 8 * tokens:
            raise RuntimeError("Unexpected transfer volume in timed training")
        with hm.no_grad():
            loss = model.loss(*inputs(validation.batch(0))).cpu().item()
        if not math.isfinite(loss):
            raise RuntimeError("Nonfinite validation loss")
        return dict(
            devices=[str(s.device) for s in streams],
            seconds=elapsed,
            tokens=tokens,
            tokens_per_second=tokens / elapsed,
            peak_live_bytes=max(s.peak_live_bytes for s in stats),
            training_upload_bytes=uploads,
            training_download_bytes=downloads,
            validation_loss=loss,
            parameter_sha256=_digest(model),
            overlap_fraction=(
                sum(w["overlap_ns"] for w in windows) / sum(w["elapsed_ns"] for w in windows)
                if pipeline
                else None
            ),
            windows=windows,
        )


def compare(args):
    if min(args.steps, args.repeats, args.batch_size, args.length) < 1 or args.accumulation < 2:
        raise ValueError("Expected positive run sizes and at least two microbatches")
    cfg = hm.nn.DecoderConfig(
        width=args.width,
        hidden=args.hidden,
        layers=args.layers,
        heads=4,
        kv_heads=2,
        context_length=args.length,
        tie_embeddings=not args.untied,
        dropout=0.0,
    )
    plan = hm.plan_shards(
        cfg, len(args.devices), batch_size=args.batch_size, pipeline_microbatches=args.accumulation
    )
    data, validation = [
        hm.ByteCorpus(path, context_length=args.length, batch_size=args.batch_size, seed=args.seed)
        for path in (TRAIN, VALIDATION)
    ]
    runs = {"sequential": [], "pipeline": []}
    for i in range(args.repeats):
        for mode in reversed(runs) if i % 2 else runs:
            runs[mode].append(_run(cfg, data, validation, args, mode == "pipeline"))
    summary = {
        label: {
            key: median(r[key] for r in rows)
            for key in ("tokens_per_second", "peak_live_bytes", "validation_loss")
        }
        for label, rows in runs.items()
    }
    speedup = summary["pipeline"]["tokens_per_second"] / summary["sequential"]["tokens_per_second"]
    return dict(
        version=hm.__version__,
        config=cfg.to_dict(),
        settings=vars(args),
        warmup_updates=1,
        plan=plan,
        summary=summary,
        speedup=speedup,
        median_host_overlap=median(w["overlap_fraction"] for w in runs["pipeline"]),
        identical_parameters=len({r["parameter_sha256"] for rows in runs.values() for r in rows}) == 1,
        runs=runs,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cpu"])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint-blocks", action="store_true")
    parser.add_argument("--loss-chunk-size", type=int)
    parser.add_argument("--untied", action="store_true")
    try:
        print(json.dumps(compare(parser.parse_args(argv)), indent=2, allow_nan=False))
    except (RuntimeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
