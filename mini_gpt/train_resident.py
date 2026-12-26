"""Train a byte decoder or fine-tune its adapters on one or more CPU, Metal or WebGPU streams."""

import argparse
from contextlib import ExitStack, nullcontext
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
    if args.attention is not None and args.attention != base.config.attention:
        raise ValueError("Adapter mode inherits attention from its base checkpoint")
    hm.manual_seed(args.seed)
    return hm.nn.AdapterLM(
        base,
        rank=4 if args.rank is None else args.rank,
        alpha=8.0 if args.alpha is None else args.alpha,
        targets=tuple(args.targets or ("q", "v")),
        format=None if args.adapter == "float32" else args.adapter,
        block_size=args.block_size,
    ).eval()


class _Streams:
    """Aggregate transfers while keeping the peak specific to the busiest rank."""

    def __init__(self, stack, args):
        self.ranks = tuple(
            stack.enter_context(
                hm.Stream(
                    device,
                    webgpu_batch_size=args.webgpu_batch_size,
                    live_budget_bytes=args.live_budget_bytes,
                    timing=bool(args.profile),
                )
            )
            for device in (args.devices or [args.device])
        )
        self.device = " / ".join(str(s.device) for s in self.ranks)

    def synchronize(self):
        for s in self.ranks:
            s.synchronize()

    def reset_peak_memory_stats(self):
        for s in self.ranks:
            s.reset_peak_memory_stats()

    @property
    def stats(self):
        rows = [s.stats for s in self.ranks]
        if len(rows) == 1:
            return rows[0]
        return hm.StreamStats(
            **{
                field: (max if field.startswith("peak_") else sum)(getattr(row, field) for row in rows)
                for field in hm.StreamStats.__dataclass_fields__
            }
        )


def _placement(args, source):
    if args.tensor_parallel:
        plan = hm.plan_tensor_parallel(
            source, len(args.devices), batch_size=args.batch_size, sequence_length=args.length,
            loss_chunk_size=args.loss_chunk_size,
            checkpoint_blocks=bool(args.checkpoint_blocks or args.activation_dtype != "float32"),
        )
    else:
        plan = hm.plan_shards(
            source,
            len(args.devices),
            layer_counts=args.layer_counts,
            optimizer=args.optimizer,
            batch_size=args.batch_size,
            sequence_length=args.length,
            pipeline_microbatches=args.accumulation if args.pipeline else None,
            window_size=args.window_size,
            activation_dtype=args.activation_dtype,
        )

    if args.live_budget_bytes is not None and plan["max_rank_bytes"] > args.live_budget_bytes:
        raise MemoryError("Persistent training buffers exceed the per-stream budget")
    return plan


def _build(args, cfg, streams):
    options = dict(
        tile_rows=args.tile_rows,
        checkpoint_blocks=args.checkpoint_blocks,
        activation_dtype=args.activation_dtype,
        loss_chunk_size=args.loss_chunk_size,
    )
    if args.devices:
        source = _source(args, cfg) if args.adapter else cfg
        placement = _placement(args, source)
        if args.tensor_parallel:
            return hm.TensorParallelLM(source, streams, **options), placement
        return hm.ShardedLM(source, streams, layer_counts=placement["layer_counts"], **options), placement
    return hm.ResidentLM(_source(args, cfg), streams[0], **options), None


def train(args):
    if args.tensor_parallel and (not args.devices or args.layer_counts or args.pipeline or args.adapter
                                 or args.optimizer != "adamw"):
        raise ValueError("Use tensor parallelism with --devices, dense AdamW and no layer or pipeline split")
    if min(args.batch_size, args.accumulation, args.steps, args.tile_rows) < 1:
        raise ValueError("Expected positive batch size, accumulation, steps and tile size")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected a positive finite learning rate")
    if args.resume and not (args.checkpoint or args.checkpoint_dir):
        raise ValueError("--resume requires --checkpoint or --checkpoint-dir")
    if args.window_size is not None and (not args.pipeline or args.window_size < 2):
        raise ValueError("Use --window-size of at least two with --pipeline")
    if args.live_budget_bytes is not None and args.live_budget_bytes < 1:
        raise ValueError("Expected a positive --live-budget-bytes")
    if args.pipeline and (not args.devices or args.accumulation < 2):
        raise ValueError("Use --pipeline with --devices and --accumulation of at least 2")
    if (args.layer_counts or args.plan_only) and not args.devices:
        raise ValueError("Use --devices for layer placement and sharding plans")
    if args.devices:
        if not 2 <= len(args.devices) <= 64:
            raise ValueError("Expected 2 to 64 devices")
        gpus = [hm.Device(d) for d in args.devices if d != "cpu"]
        if len(set(gpus)) != len(gpus):
            raise ValueError("A GPU may appear only once")
        if args.tile_rows < 1 or (args.loss_chunk_size is not None and args.loss_chunk_size < 1):
            raise ValueError("Expected positive tile and loss chunk sizes")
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
    if args.checkpoint_dir:
        directory = args.checkpoint_dir.resolve()
        for path in inputs.union(destinations):
            if path.parent == directory and (
                path.name == "index.json" or path.match("resident-*-*.safetensors")
            ):
                raise ValueError("Keep input and export files distinct from the shard files")
    cfg = hm.nn.DecoderConfig(
        width=args.width,
        hidden=args.hidden,
        heads=args.heads,
        kv_heads=args.kv_heads,
        layers=args.layers,
        context_length=args.length,
        dropout=0.0,
        attention=args.attention or "auto",
    )
    if args.plan_only:
        source = _source(args, cfg) if args.adapter else cfg
        return dict(
            version=hm.__version__,
            devices=args.devices,
            optimizer=args.optimizer,
            config=source.config.to_dict() if isinstance(source, hm.nn.CausalLM) else cfg.to_dict(),
            placement=_placement(args, source),
        )
    train_data = hm.ByteCorpus(
        args.text, context_length=args.length, batch_size=args.batch_size, seed=args.seed
    )
    validation = hm.ByteCorpus(
        args.validation, context_length=args.length, batch_size=args.batch_size, seed=args.seed
    )
    run: dict = dict(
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
    if args.tensor_parallel:
        run["tensor_ranks"] = len(args.devices)
    if args.activation_dtype != "float32":
        run["activation_dtype"] = args.activation_dtype
    hm.manual_seed(args.seed)
    tokens_per_step = args.batch_size * args.length * args.accumulation
    with (
        ExitStack() as stack,
        hm.autocast(
            args.precision if args.precision != "float32" else "float16", enabled=args.precision != "float32"
        ),
    ):
        stream = _Streams(stack, args)
        net, placement = _build(args, cfg, stream.ranks)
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
            if args.checkpoint_dir:
                first = hm.load_sharded_checkpoint(args.checkpoint_dir, net, optimizer, expected_metadata=run)
            else:
                first = hm.load_checkpoint(args.checkpoint, net, optimizer, expected_metadata=run)
        x0, y0 = validation.batch(0)
        probe = net.input_stream.tokens(x0), net.output_stream.tokens(y0)
        with hm.no_grad():
            initial = net.loss(*probe)
        stream.synchronize()
        stream.reset_peak_memory_stats()
        before = stream.stats
        forward_start = net.forward_bytes if isinstance(net, (hm.ShardedLM, hm.TensorParallelLM)) else 0
        pipeline = None
        with hm.profiler.profile() if args.profile else nullcontext() as trace:
            start = perf_counter()
            for step in range(first, first + args.steps):
                prev = stream.stats
                stage_start = [s.stats for s in stream.ranks] if trace is not None else []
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
                    batches = []
                    for micro in range(args.accumulation):
                        with hm.profiler.record_function("batch", category="data"):
                            x, y = train_data.batch(step * args.accumulation + micro)
                            ids, targets = net.input_stream.tokens(x), net.output_stream.tokens(y)
                        if args.pipeline:
                            batches.append((ids, targets))
                            continue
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
                    if args.pipeline:
                        assert isinstance(net, hm.ShardedLM)
                        stats = net.pipeline_backward(batches, window_size=args.window_size).summary()
                        batches.clear()
                        if fields is not None:
                            fields["pipeline"] = stats
                        if pipeline is None:
                            pipeline = dict(stats)
                        else:
                            for key in ("elapsed_ns", "overlap_ns"):
                                pipeline[key] += stats[key]
                            pipeline["peak_concurrency"] = max(
                                pipeline["peak_concurrency"], stats["peak_concurrency"]
                            )
                            for key in ("busy_ns", "stage_wait_ns", "payload_wait_ns", "drain_ns"):
                                pipeline[key] = tuple(
                                    a + b for a, b in zip(pipeline[key], stats[key], strict=True)
                                )
                            pipeline["slowest_stage"] = max(
                                range(len(stream.ranks)), key=pipeline["busy_ns"].__getitem__
                            )
                    with hm.profiler.record_function("step", category="optimizer"):
                        optimizer.step()
                    if fields is not None:
                        stream.synchronize()
                        current = stream.stats
                        fields["stage_times"] = [
                            s.stats.timing_since(start_stats)
                            for s, start_stats in zip(stream.ranks, stage_start, strict=True)
                        ]
                        if not args.pipeline:
                            fields["retained_forward_bytes"] = retained
                        fields.update(
                            shards=net.shard_report(optimizer) if isinstance(net, hm.ShardedLM) else None,
                            peak_live_bytes=current.peak_live_bytes,
                            upload_bytes=current.upload_bytes - prev.upload_bytes,
                            download_bytes=current.download_bytes - prev.download_bytes,
                        )
                if trace is not None:
                    trace.step()
            stream.synchronize()
            elapsed = perf_counter() - start
        after = stream.stats
        shards = None
        forward = backward = down = 0
        up = 8 * tokens_per_step * args.steps
        micros = args.accumulation * args.steps
        if isinstance(net, (hm.ShardedLM, hm.TensorParallelLM)) and placement is not None:
            shards = net.shard_report(optimizer)
            forward = net.forward_bytes - forward_start
            backward = net.backward_bytes
            if isinstance(net, hm.TensorParallelLM):
                traffic = dict(placement)["transfers_per_microbatch"]
                assert isinstance(traffic, dict)
                up, down = traffic["upload_bytes"] * micros, traffic["download_bytes"] * micros
                if (forward != traffic["activation_forward_bytes"] * micros
                        or backward != traffic["activation_backward_bytes"] * micros):
                    raise RuntimeError("Unexpected tensor-parallel activation transfer")
            else:
                down = placement["boundary_bytes_per_microbatch"] * micros
                up += down
                if forward + backward != down or forward != backward:
                    raise RuntimeError("Unexpected pipeline transfer")
        if (after.download_bytes - before.download_bytes != down
                or after.upload_bytes - before.upload_bytes != up):
            raise RuntimeError("Unexpected data transfer in resident updates")
        with hm.no_grad():
            final = net.loss(*probe)
        losses = [initial.cpu().item(), final.cpu().item()]
        if not all(map(math.isfinite, losses)):
            raise ValueError("Nonfinite validation loss")
        evaluated = stream.stats
        if args.checkpoint_dir:
            hm.save_sharded_checkpoint(
                args.checkpoint_dir, net, optimizer, epoch=first + args.steps, metadata=run
            )
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            hm.save_checkpoint(args.checkpoint, net, optimizer, epoch=first + args.steps, metadata=run)
        if args.export:
            args.export.parent.mkdir(parents=True, exist_ok=True)
            if adapter:
                net.save_adapter(args.export)
            elif isinstance(net, hm.TensorParallelLM):
                hm.save(net.dense_state_dict(), args.export)
            else:
                hm.save(net.state_dict(), args.export)
        if trace is not None:
            trace.save(args.profile)
            hm.profiler.merge(args.profile, 1)
        return dict(
            version=hm.__version__,
            device=stream.device,
            shards=shards,
            pipeline=pipeline,
            placement=placement,
            stage_forward_bytes=forward,
            stage_backward_bytes=backward,
            config=net.config.to_dict(),
            adapter=adapter,
            storage=storage,
            checkpoint_blocks=net.checkpoint_blocks,
            activation_dtype=str(net.activation_dtype),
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
            webgpu_batch_size=args.webgpu_batch_size
            if any(s.device.backend == "webgpu" for s in stream.ranks)
            else None,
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
    devices = p.add_mutually_exclusive_group()
    devices.add_argument("--device", default="cpu", help="cpu, metal, webgpu, vulkan:0 or nvidia:0")
    devices.add_argument("--devices", nargs="+", help="Ordered layer stages, e.g. cpu webgpu")
    p.add_argument("--tensor-parallel", action="store_true", help="Split each layer across --devices")
    p.add_argument("--layer-counts", nargs="+", type=int, help="Decoder blocks per stage")
    p.add_argument("--plan-only", action="store_true", help="Estimate stage payloads without opening devices")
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
    p.add_argument("--accumulation", type=int, default=1, help="Microbatches per optimizer update")
    p.add_argument("--pipeline", action="store_true", help="Overlap microbatches across --devices with 1F1B")
    p.add_argument("--window-size", type=int, help="Maximum saved forward graphs per stage")
    p.add_argument("--live-budget-bytes", type=int, help="Logical live buffer limit for each stream")
    p.add_argument(
        "--checkpoint-blocks", action="store_true", default=None, help="Recompute decoder blocks during backward"
    )
    p.add_argument("--loss-chunk-size", type=int, help="Project at most this many tokens per loss chunk")
    p.add_argument("--attention", choices=("auto", "streaming", "online"))
    p.add_argument("--tile-rows", type=int, default=32)
    p.add_argument("--webgpu-batch-size", type=int, default=16, help="Maximum compute passes per submission")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--activation-dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    p.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--length", type=int, default=CONFIG.context_length)
    for name in ("width", "hidden", "heads", "kv_heads", "layers"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(CONFIG, name))
    p.add_argument("--profile", type=Path)
    saves = p.add_mutually_exclusive_group()
    saves.add_argument("--checkpoint", type=Path)
    saves.add_argument(
        "--checkpoint-dir", type=Path, help="Write rank-local SafeTensors and a shared manifest"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--export", type=Path)
    args = p.parse_args(argv)
    try:
        print(json.dumps(train(args), indent=2, allow_nan=False))
    except (TypeError, ValueError, RuntimeError, OSError, BufferError, MemoryError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
