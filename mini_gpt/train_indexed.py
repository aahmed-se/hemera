"""Pretrain a resident decoder from a fingerprinted, indexed BPE corpus."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import hemera as hm
from hemera._files import atomic_write, unique_keys
from .model import TRAIN, VALIDATION
from .pretrain import decoder, documents


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, record):
    with atomic_write(path, binary=False) as f:
        json.dump(record, f, indent=2, allow_nan=False)


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def _prepare(args) -> dict:
    root = args.out
    files = {"train": args.text, "validation": args.validation}
    sources = {k: digest(p) for k, p in files.items()}
    if sources["train"] == sources["validation"]:
        raise ValueError("Require separate training and validation splits")
    if args.resume:
        plan = read(root / "plan.json")
        if plan["sources"] != sources or plan["tokenizer_sha256"] != digest(root / "tokenizer.json"):
            raise ValueError("Corpus or tokenizer differs from the saved run")
        for key in _DEFAULTS:
            if getattr(args, key) is not None and getattr(args, key) != plan["settings"].get(key, _DEFAULTS[key]):
                raise ValueError(f"Resume cannot change {key}")
        return plan
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use an empty run directory or --resume")
    settings: dict = {
        key: default if getattr(args, key) is None else getattr(args, key)
        for key, default in _DEFAULTS.items()
    }
    if min(settings[k] for k in ("length", "batch_size", "accumulation", "eval_batches")) < 1:
        raise ValueError("Positive sizes required")
    if not 256 <= settings["vocab_size"] <= 8192:
        raise ValueError("Expected 256 to 8192 tokens")
    if settings["preset"] == "10m" and settings["length"] > 512:
        raise ValueError("The 10m preset supports up to 512 tokens")
    if not 0 < settings["clip"] <= 3.40282346e38 or settings["total_steps"] < args.steps:
        raise ValueError("Expected a positive finite clip limit and enough schedule steps")
    if args.pipeline and (len(args.devices) < 2 or settings["accumulation"] < 2):
        raise ValueError("Use at least two devices and microbatches with --pipeline")
    schedule = hm.LRSchedule(
        settings["lr"], settings["total_steps"], settings["warmup"], minimum=settings["lr"] / 10
    )
    tok = hm.BPETokenizer.train(
        documents(args.text, None, None), vocab_size=settings["vocab_size"], max_bytes=65536
    )
    cfg = replace(decoder(tok.vocab_size, settings["preset"]), dropout=0.0,
                  context_length=settings["length"], attention=settings["attention"])
    if args.tensor_parallel:
        hm.plan_tensor_parallel(cfg, len(args.devices), batch_size=settings["batch_size"],
                                loss_chunk_size=args.loss_chunk_size)
    root.mkdir(parents=True, exist_ok=True)
    tok.save(root / "tokenizer.json")
    for split, path in files.items():
        hm.prepare_tokens(
            root / (split + ".hmt"), documents(path, None, None), tokenizer=tok, workers=args.workers
        )
    plan: dict = dict(
        sources=sources,
        settings=settings,
        config=cfg.to_dict(),
        schedule=asdict(schedule),
        tokenizer_sha256=digest(root / "tokenizer.json"),
        cache={k: digest(root / (k + ".hmt")) for k in files},
    )
    if args.tensor_parallel:
        plan["tensor_ranks"] = len(args.devices)
    write(root / "plan.json", plan)
    return plan


def _probe(model, data):
    x, _ = next(data.iter_from(0))
    with hm.no_grad():
        logits = model(model.input_stream.tokens(x)).cpu()
    return hashlib.sha256(logits._packed()).hexdigest()


def train(args):
    if args.tensor_parallel and (args.layer_counts or args.pipeline or len(args.devices) < 2):
        raise ValueError("Tensor parallelism requires multiple devices without layer splits or pipeline")
    if args.window_size is not None and (not args.pipeline or args.window_size < 2):
        raise ValueError("A window of two or more requires --pipeline")
    if (
        min(args.steps, args.eval_every, args.save_every) < 1
        or not 0 <= args.workers <= 64
        or args.retries < 0
    ):
        raise ValueError("Expected positive step intervals and 0..64 workers")
    root = args.out
    plan = _prepare(args)
    ranks = plan.get("tensor_ranks")
    if ranks is not None:
        if len(args.devices) != ranks or args.pipeline or args.layer_counts:
            raise ValueError("Resume tensor-parallel runs with the same rank count and no pipeline")
    elif args.tensor_parallel:
        raise ValueError("Cannot switch an existing checkpoint to tensor parallelism")
    settings = plan["settings"]
    cfg = hm.nn.DecoderConfig(**plan["config"])
    if hm.BPETokenizer.load(root / "tokenizer.json").vocab_size != cfg.vocab_size:
        raise ValueError("Wrong vocabulary size")
    datasets = []
    for split in ("train", "validation"):
        path = root / (split + ".hmt")
        if digest(path) != plan["cache"][split]:
            raise ValueError("Token cache differs from the saved run")
        datasets.append(
            hm.TokenDataset(
                path,
                context_length=cfg.context_length,
                batch_size=settings["batch_size"],
                pack=settings["pack"],
                shuffle=split == "train",
                seed=settings["seed"],
                workers=args.workers,
            )
        )
    data, validation = datasets
    hm.manual_seed(settings["seed"])
    with ExitStack() as stack:
        streams = [
            stack.enter_context(hm.Stream(d, webgpu_batch_size=16, live_budget_bytes=args.live_budget_bytes))
            for d in args.devices
        ]
        opts = dict(checkpoint_blocks=args.checkpoint_blocks, loss_chunk_size=args.loss_chunk_size,
                    activation_dtype=settings.get("activation_dtype", "float32"))
        if ranks is not None:
            model = hm.TensorParallelLM(cfg, streams, **opts)
        elif len(streams) > 1:
            model = hm.ShardedLM(cfg, streams, layer_counts=args.layer_counts, **opts)
        else:
            if args.layer_counts:
                raise ValueError("Layer counts require multiple streams")
            model = hm.ResidentLM(hm.nn.CausalLM(cfg), streams[0], **opts)
        opt = hm.optim.AdamW(model.parameters(), lr=settings["lr"], betas=(0.9, 0.95))
        trainer = hm.ResidentTrainer(
            model,
            opt,
            data,
            schedule=hm.LRSchedule(**plan["schedule"]),
            tokenizer_sha256=plan["tokenizer_sha256"],
            accumulation_steps=settings["accumulation"],
            max_grad_norm=settings["clip"],
            pipeline=args.pipeline,
            precision=settings["precision"],
            recipe=plan,
            window_size=args.window_size,
        )
        first = trainer.load(root / "checkpoint") if args.resume else 0
        if first + args.steps > trainer.schedule.total_steps:
            raise ValueError("Requested updates exceed the saved schedule")
        metrics = root / "metrics.jsonl"
        if args.resume:
            with metrics.open() as f:
                prior = [json.loads(f.readline()) for _ in range(first)]
            if any(r["step"] != i for i, r in enumerate(prior, 1)) or (
                prior and prior[-1]["order_hash"] != trainer.order_hash
            ):
                raise ValueError("Training log disagrees with checkpoint")
            with atomic_write(metrics, binary=False) as f:
                for row in prior:
                    print(json.dumps(row, allow_nan=False), file=f)
        initial = trainer.evaluate(validation, settings["eval_batches"])
        print(f"Starting at update {first}, validation loss {initial['loss']:.6f}", flush=True)
        start_tokens = trainer.tokens
        timings = []
        row: dict = {}
        peak = 0
        for stream in streams:
            stream.reset_peak_memory_stats()
        start = perf_counter()
        with metrics.open("a", encoding="utf-8") as f:
            for step in range(first + 1, first + args.steps + 1):
                row = trainer.update(max_retries=args.retries)
                timings.append(row["seconds"])
                peak = max(peak, row["peak_live_bytes"])
                final = step == first + args.steps
                if step % args.eval_every == 0 or final:
                    row["validation"] = trainer.evaluate(validation, settings["eval_batches"])
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if row.get("validation") or step % 10 == 0 or step == first + 1:
                    print(
                        f"Update {step}  tokens {trainer.tokens}  loss {row['loss']:.5f}  "
                        f"validation {row.get('validation', {}).get('loss', '-')}  {row['seconds']:.3f}s",
                        flush=True,
                    )
                if step % args.save_every == 0 or final:
                    trainer.save(root / "checkpoint")
                    print(f"Checkpoint {step}", flush=True)
        report = dict(
            version=hm.__version__,
            plan=plan,
            start_step=first,
            completed_steps=trainer.step_index,
            parameters=sum(p.numel() for p in model.parameters()),
            tokens=trainer.tokens,
            order_hash=trainer.order_hash,
            next_batch=list(trainer.cursor),
            initial=initial,
            final=row["validation"],
            devices=[str(s.device) for s in streams],
            pipeline=args.pipeline,
            activation_dtype=str(model.activation_dtype),
            checkpoint_blocks=model.checkpoint_blocks,
            training_seconds=sum(timings),
            wall_seconds=perf_counter() - start,
            tokens_per_second=(trainer.tokens - start_tokens) / sum(timings),
            median_update_seconds=median(timings),
            peak_live_bytes=peak,
            logits_sha256=_probe(model, validation),
        )
        if isinstance(model, hm.TensorParallelLM):
            report["tensor_parallel"] = model.shard_report(opt)
        if args.export:
            target = root / "model.safetensors"
            state = model.dense_state_dict() if isinstance(model, hm.TensorParallelLM) else model.state_dict()
            hm.save(state, target)
            report["export_sha256"] = digest(target)
        write(root / "result.json", report)
        return report


_DEFAULTS = dict(
    preset="mini",
    length=16,
    batch_size=1,
    accumulation=1,
    vocab_size=320,
    seed=55,
    lr=0.00035,
    clip=1.0,
    total_steps=1000,
    warmup=40,
    pack=True,
    eval_batches=8,
    precision="float32",
    activation_dtype="float32",
    attention="auto",
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--text", type=Path, default=TRAIN)
    p.add_argument("--validation", type=Path, default=VALIDATION)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--export", action="store_true")
    p.add_argument("--devices", nargs="+", default=["cpu"])
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--tensor-parallel", action="store_true",
                   help="Split projections and vocabulary within each layer across --devices")
    p.add_argument("--window-size", type=int)
    p.add_argument("--live-budget-bytes", type=int)
    p.add_argument("--layer-counts", type=int, nargs="+")
    p.add_argument("--checkpoint-blocks", action="store_true", default=None)
    p.add_argument("--activation-dtype", choices=["float32", "float16", "bfloat16"],
                   help="Retain and transfer block boundaries in this dtype. Compact storage enables replay.")
    p.add_argument("--attention", choices=("auto", "streaming", "online"))
    p.add_argument("--loss-chunk-size", type=int)
    p.add_argument("--pack", action=argparse.BooleanOptionalAction)
    p.add_argument("--preset", choices=["mini", "10m"])
    p.add_argument("--precision", choices=["float32", "float16", "bfloat16"])
    for name, default in _DEFAULTS.items():
        if type(default) in (int, float):
            p.add_argument("--" + name.replace("_", "-"), type=type(default))
    for name, value in (
        ("workers", 0),
        ("steps", 10),
        ("save-every", 100),
        ("eval-every", 100),
        ("retries", 0),
    ):
        p.add_argument("--" + name, type=int, default=value)
    try:
        report = train(p.parse_args(argv))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, RuntimeError, ValueError, FloatingPointError, MemoryError, KeyError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
