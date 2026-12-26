"""Train a dense byte-level decoder on changing batches on one CPU, Metal or WebGPU stream."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import hemera as hm
from .model import CONFIG, TRAIN, VALIDATION


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def train(args):
    if min(args.batch_size, args.accumulation, args.steps, args.tile_rows) < 1:
        raise ValueError("Expected positive batch size, accumulation, steps and tile size")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected a positive finite learning rate")
    if args.resume and not args.checkpoint:
        raise ValueError("--resume requires --checkpoint")
    if args.checkpoint and args.checkpoint.suffix.lower() == ".safetensors":
        raise ValueError("Use a JSON checkpoint for training and --export for weights")
    if args.export and args.export.suffix.lower() != ".safetensors":
        raise ValueError("Use .safetensors for weight export")
    destinations = [p.resolve() for p in (args.export, args.checkpoint) if p]
    if set(destinations) & {args.text.resolve(), args.validation.resolve()} or len(set(destinations)) != len(
        destinations
    ):
        raise ValueError("Training data, checkpoint and weight destinations must be distinct")
    cfg = hm.nn.DecoderConfig(
        width=args.width,
        hidden=args.hidden,
        heads=args.heads,
        kv_heads=args.kv_heads,
        layers=args.layers,
        context_length=args.length,
        dropout=0.0,
    )
    train_data = hm.ByteCorpus(
        args.text, context_length=args.length, batch_size=args.batch_size, seed=args.seed
    )
    validation = hm.ByteCorpus(
        args.validation, context_length=args.length, batch_size=args.batch_size, seed=args.seed
    )
    run = dict(
        recipe="resident-byte-v1",
        batch_size=args.batch_size,
        accumulation=args.accumulation,
        seed=args.seed,
        precision=args.precision,
        tile_rows=args.tile_rows,
        lr=args.lr,
        text_sha256=_digest(args.text),
        validation_sha256=_digest(args.validation),
    )
    hm.manual_seed(args.seed)
    tokens_per_step = args.batch_size * args.length * args.accumulation
    with (
        hm.Stream(args.device, webgpu_batch_size=args.webgpu_batch_size) as stream,
        hm.autocast(
            args.precision if args.precision != "float32" else "float16", enabled=args.precision != "float32"
        ),
    ):
        net = hm.ResidentLM(hm.nn.CausalLM(cfg), stream, tile_rows=args.tile_rows)
        optimizer = (
            hm.optim.MuonWithAdamW.for_decoder(net, lr=args.lr)
            if args.optimizer == "muon"
            else hm.optim.AdamW(net.parameters(), lr=args.lr)
        )
        first = 0
        if args.resume:
            first = hm.load_checkpoint(args.checkpoint, net, optimizer, expected_metadata=run)
        probe = tuple(stream.tokens(t) for t in validation.batch(0))
        with hm.no_grad():
            initial = net.loss(*probe)
        stream.synchronize()
        before = stream.stats
        with hm.profiler.profile() if args.profile else nullcontext() as trace:
            start = perf_counter()
            for step in range(first, first + args.steps):
                prev = stream.stats
                with hm.profiler.record_function(
                    "resident update",
                    category="training",
                    step=step + 1,
                    tokens=tokens_per_step,
                    precision=args.precision,
                    device=str(stream.device),
                    resident=True,
                    microbatches=args.accumulation,
                ) as fields:
                    optimizer.zero_grad()
                    for micro in range(args.accumulation):
                        with hm.profiler.record_function("batch", category="data"):
                            x, y = train_data.batch(step * args.accumulation + micro)
                            ids, targets = stream.tokens(x), stream.tokens(y)
                        with hm.profiler.record_function("forward", category="compute"):
                            loss = net.loss(ids, targets)
                        with hm.profiler.record_function("backward", category="compute"):
                            (loss * (1.0 / args.accumulation)).backward()
                            del loss
                    with hm.profiler.record_function("step", category="optimizer"):
                        optimizer.step()
                    if fields is not None:
                        stream.synchronize()
                        current = stream.stats
                        fields.update(
                            upload_bytes=current.upload_bytes - prev.upload_bytes,
                            download_bytes=current.download_bytes - prev.download_bytes,
                        )
                if trace is not None:
                    trace.step()
            stream.synchronize()
            elapsed = perf_counter() - start
        after = stream.stats
        if (
            after.downloads != before.downloads
            or after.upload_bytes - before.upload_bytes != 8 * tokens_per_step * args.steps
        ):
            raise RuntimeError("Unexpected data transfer in resident updates")
        with hm.no_grad():
            final = net.loss(*probe)
        losses = [initial.cpu().item(), final.cpu().item()]
        if not all(map(math.isfinite, losses)):
            raise ValueError("Nonfinite validation loss")
        evaluated = stream.stats
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            hm.save_checkpoint(args.checkpoint, net, optimizer, epoch=first + args.steps, metadata=run)
        if args.export:
            args.export.parent.mkdir(parents=True, exist_ok=True)
            hm.save(net.state_dict(), args.export)
        if trace is not None:
            trace.save(args.profile)
            hm.profiler.merge(args.profile, 1)
        return dict(
            version=hm.__version__,
            device=stream.device,
            config=cfg.to_dict(),
            parameters=sum(p.numel() for p in net.parameters()),
            optimizer=args.optimizer,
            run=run,
            start_step=first,
            completed_steps=first + args.steps,
            tokens=tokens_per_step * args.steps,
            seconds=elapsed,
            tokens_per_second=tokens_per_step * args.steps / elapsed,
            profiled=bool(args.profile),
            validation_before=losses[0],
            validation_after=losses[1],
            webgpu_batch_size=args.webgpu_batch_size if stream.device.backend == "webgpu" else None,
            webgpu_submissions=after.webgpu_submissions-before.webgpu_submissions,
            setup_upload_bytes=before.upload_bytes,
            training_upload_bytes=after.upload_bytes - before.upload_bytes,
            training_download_bytes=after.download_bytes - before.download_bytes,
            evaluation_download_bytes=evaluated.download_bytes - after.download_bytes,
            save_download_bytes=stream.stats.download_bytes - evaluated.download_bytes,
            buffer_reuses=after.reuses - before.reuses,
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", help="cpu, metal, webgpu, vulkan:0 or nvidia:0")
    p.add_argument("--text", type=Path, default=TRAIN)
    p.add_argument("--validation", type=Path, default=VALIDATION)
    p.add_argument("--steps", type=int, default=8, help="Additional optimizer updates")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument("--tile-rows", type=int, default=32)
    p.add_argument("--webgpu-batch-size", type=int, default=16, help="Maximum compute passes per submission")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--length", type=int, default=CONFIG.context_length)
    for name in ("width", "hidden", "heads", "kv_heads", "layers"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(CONFIG, name))
    p.add_argument("--profile", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--export", type=Path)
    args = p.parse_args(argv)
    try:
        print(json.dumps(train(args), indent=2, allow_nan=False))
    except (TypeError, ValueError, RuntimeError, OSError, BufferError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
