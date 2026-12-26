"""Compare activation retention and training throughput on identical Mini-GPT batches."""

import argparse
import json
import math
from statistics import median
from time import perf_counter

import hemera as hm
from .model import TRAIN


def _run(source, data: hm.ByteCorpus, args, replay, chunk):
    with hm.Stream(args.device, webgpu_batch_size=16) as stream:
        net = hm.ResidentLM(
            source, stream, tile_rows=args.tile_rows, checkpoint_blocks=replay, loss_chunk_size=chunk
        )
        opt = hm.optim.AdamW(net.parameters(), lr=0.003)

        def upload_batch(index):
            x, y = data.batch(index)
            return stream.tokens(x), stream.tokens(y)

        def update(index):
            opt.zero_grad()
            ids, labels = upload_batch(index)
            net.loss(ids, labels).backward()
            opt.step()

        # Warm kernels, attention maps, pools and AdamW state. Use a separate
        # synchronized probe to keep forward memory sampling outside the timer.
        update(0)
        opt.zero_grad()
        probe = upload_batch(1)
        stream.synchronize()
        base = stream.stats.live_bytes
        loss = net.loss(*probe)
        stream.synchronize()
        retained = stream.stats.live_bytes - base
        del loss
        stream.synchronize()
        stream.reset_peak_memory_stats()
        before = stream.stats
        start = perf_counter()
        for step in range(1, args.steps + 1):
            update(step)
        stream.synchronize()
        elapsed = perf_counter() - start
        after = stream.stats
        tokens = args.steps * args.length * args.batch_size
        if after.downloads != before.downloads or after.upload_bytes - before.upload_bytes != 8 * tokens:
            raise RuntimeError("Unexpected transfers in measured updates")
        with hm.no_grad():
            final = net.loss(*probe).cpu().item()
        if not math.isfinite(final):
            raise RuntimeError("Nonfinite probe loss")
        return dict(
            device=str(stream.device),
            checkpoint_blocks=replay,
            loss_chunk_size=chunk,
            retained_forward_bytes=retained,
            peak_live_bytes=after.peak_live_bytes,
            training_upload_bytes=after.upload_bytes - before.upload_bytes,
            training_download_bytes=after.download_bytes - before.download_bytes,
            seconds=elapsed,
            tokens_per_second=tokens / elapsed,
            probe_loss=final,
        )


def compare(args):
    if min(args.steps, args.repeats, args.batch_size, args.length, args.loss_chunk_size) < 1:
        raise ValueError("Expected positive sizes, steps and repeats")
    if args.loss_chunk_size >= args.batch_size * args.length:
        raise ValueError("Use a loss chunk smaller than the number of tokens per batch")
    cfg = hm.nn.DecoderConfig(
        width=args.width,
        heads=4,
        kv_heads=2,
        hidden=args.hidden,
        layers=args.layers,
        context_length=args.length,
    )
    hm.manual_seed(args.seed)
    source = hm.nn.CausalLM(cfg)
    data = hm.ByteCorpus(TRAIN, context_length=args.length, batch_size=args.batch_size, seed=args.seed)
    modes = [
        ("baseline", False, None),
        ("replay", True, None),
        ("replay_and_chunks", True, args.loss_chunk_size),
    ]
    runs = {name: [] for name, _, _ in modes}
    for trial in range(args.repeats):
        start = trial % len(modes)
        for name, replay, chunk in modes[start:] + modes[:start]:
            runs[name].append(_run(source, data, args, replay, chunk))
    summary = {}
    for name, rows in runs.items():
        summary[name] = {
            k: median(r[k] for r in rows)
            for k in ("retained_forward_bytes", "peak_live_bytes", "tokens_per_second", "probe_loss")
        }
    return dict(
        version=hm.__version__,
        config=cfg.to_dict(),
        settings=vars(args),
        warmup_updates=1,
        summary=summary,
        runs=runs,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--hidden", type=int, default=160)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--tile-rows", type=int, default=32)
    p.add_argument("--loss-chunk-size", type=int, default=48)
    try:
        print(json.dumps(compare(p.parse_args(argv)), indent=2, allow_nan=False))
    except (TypeError, ValueError, RuntimeError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
