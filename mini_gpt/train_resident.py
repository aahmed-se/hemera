"""Train a byte decoder or fine-tune its adapters on one CPU, Metal or WebGPU stream."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import hemera as hm
from .model import CONFIG, DEMO, TRAIN, VALIDATION, read_base


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _source(args, cfg):
    if not args.adapter:
        return hm.nn.CausalLM(cfg)
    if args.optimizer != "adamw":
        raise ValueError("Use AdamW when training adapters")
    if args.length > CONFIG.context_length or any(
        getattr(cfg, name) != getattr(CONFIG, name)
        for name in ("width", "hidden", "heads", "kv_heads", "layers")
    ):
        raise ValueError("Adapter mode expects the bundled mini-GPT architecture")
    base = read_base(args.base or DEMO)
    if args.adapter == "float32" and (isinstance(base, hm.nn.QuantizedLM) or args.block_size is not None):
        raise ValueError("FP32 LoRA requires a dense base without a block size")
    hm.manual_seed(args.seed)
    return hm.nn.AdapterLM(
        base,
        rank=4 if args.rank is None else args.rank,
        alpha=8.0 if args.alpha is None else args.alpha,
        targets=tuple(args.targets or ("q", "v")),
        format=None if args.adapter == "float32" else args.adapter,
        block_size=args.block_size,
    ).eval()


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
    if not args.adapter and any(
        v is not None for v in (args.base, args.rank, args.alpha, args.targets, args.block_size)
    ):
        raise ValueError("Base and low-rank options require --adapter")
    destinations = [p.resolve() for p in (args.export, args.checkpoint) if p]
    inputs = {args.text.resolve(), args.validation.resolve(), (args.base or DEMO).resolve()}
    if any(
        p in inputs or any(p.exists() and p.samefile(src) for src in inputs if src.exists())
        for p in destinations
    ) or len(set(destinations)) != len(destinations):
        raise ValueError("Training data, base, checkpoint and weight destinations must be distinct")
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
        net = hm.ResidentLM(
            _source(args, cfg),
            stream,
            tile_rows=args.tile_rows,
            checkpoint_blocks=args.checkpoint_blocks,
            loss_chunk_size=args.loss_chunk_size,
        )
        adapter = net.adapter_metadata()
        storage = net.storage_report()
        details = {}
        if adapter:
            run.update(recipe="resident-adapter-v1", length=args.length)
            details = dict(
                adapter_format=args.adapter,
                adapter_rank=adapter["rank"],
                trainable_parameters=storage["trainable_parameters"],
                adapter_bytes=storage["trainable_bytes"],
                base_bytes=storage["base_bytes"],
            )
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
        stream.reset_peak_memory_stats()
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
                    checkpoint_blocks=net.checkpoint_blocks,
                    loss_chunk_size=net.loss_chunk_size,
                    microbatches=args.accumulation,
                    **details,
                ) as fields:
                    optimizer.zero_grad()
                    retained = 0
                    for micro in range(args.accumulation):
                        with hm.profiler.record_function("batch", category="data"):
                            x, y = train_data.batch(step * args.accumulation + micro)
                            ids, targets = stream.tokens(x), stream.tokens(y)
                        # Isolate live forward buffers only in profiling mode.
                        baseline = 0
                        if fields is not None:
                            stream.synchronize()
                            baseline = stream.stats.live_bytes
                        with hm.profiler.record_function("forward", category="compute"):
                            loss = net.loss(ids, targets)
                            if fields is not None:
                                stream.synchronize()
                                retained = max(retained, stream.stats.live_bytes - baseline)
                        with hm.profiler.record_function("backward", category="compute"):
                            (loss * (1.0 / args.accumulation)).backward()
                            del loss
                    with hm.profiler.record_function("step", category="optimizer"):
                        optimizer.step()
                    if fields is not None:
                        stream.synchronize()
                        current = stream.stats
                        fields.update(
                            retained_forward_bytes=retained,
                            peak_live_bytes=current.peak_live_bytes,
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
            if adapter:
                net.save_adapter(args.export)
            else:
                hm.save(net.state_dict(), args.export)
        if trace is not None:
            trace.save(args.profile)
            hm.profiler.merge(args.profile, 1)
        return dict(
            version=hm.__version__,
            device=stream.device,
            config=net.config.to_dict(),
            adapter=adapter,
            storage=storage,
            checkpoint_blocks=net.checkpoint_blocks,
            loss_chunk_size=net.loss_chunk_size,
            peak_live_bytes=after.peak_live_bytes,
            setup_live_bytes=before.live_bytes,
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
            webgpu_submissions=after.webgpu_submissions - before.webgpu_submissions,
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
    p.add_argument(
        "--adapter", choices=("nf4", "int4", "int8", "float32"), help="Fine-tune only LoRA matrices"
    )
    p.add_argument(
        "--base", type=Path, help="Base JSON or SafeTensors model (defaults to bundled checkpoint)"
    )
    p.add_argument("--rank", type=int, help="Low-rank dimension (default 4)")
    p.add_argument("--alpha", type=float, help="LoRA alpha (default 8)")
    p.add_argument("--targets", nargs="+", help="Projection names (default q v)")
    p.add_argument("--block-size", type=int, help="Elements per quantization block (default 64 or from base)")
    p.add_argument("--text", type=Path, default=TRAIN)
    p.add_argument("--validation", type=Path, default=VALIDATION)
    p.add_argument("--steps", type=int, default=8, help="Additional optimizer updates")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument(
        "--checkpoint-blocks", action="store_true", help="Recompute decoder blocks during backward"
    )
    p.add_argument("--loss-chunk-size", type=int, help="Project at most this many tokens per loss chunk")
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
