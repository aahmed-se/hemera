"""Compare disposable, paired sequential and pipeline AdamW updates."""

import argparse
from itertools import islice
import json
from pathlib import Path

import hemera as hm
from .model import TRAIN, VALIDATION
from .train_indexed import read, digest


def tune(args):
    n = args.accumulation
    opts = {}
    storage = args.activation_dtype or "float32"
    if args.indexed_run:
        root = args.indexed_run
        plan = read(root / "plan.json")
        cfg = hm.nn.DecoderConfig(**plan["config"])
        if args.attention is not None and args.attention != cfg.attention:
            raise ValueError("Attention differs from the indexed plan")
        settings = plan["settings"]
        if settings["precision"] != "float32":
            raise ValueError("The tuner currently measures FP32")
        storage = settings.get("activation_dtype", "float32")
        if args.activation_dtype is not None and args.activation_dtype != storage:
            raise ValueError("Activation dtype differs from the indexed plan")
        n = settings["accumulation"]
        opts = dict(lr=settings["lr"], betas=(0.9, 0.95), clip=settings["clip"], seed=settings["seed"])
        if digest(root / "tokenizer.json") != plan["tokenizer_sha256"]:
            raise ValueError("Tokenizer changed")

        def rows(split, count):
            path = root / (split + ".hmt")
            if digest(path) != plan["cache"][split]:
                raise ValueError("Dataset changed")
            data = hm.TokenDataset(
                path,
                context_length=cfg.context_length,
                batch_size=settings["batch_size"],
                seed=settings["seed"],
                shuffle=split == "train",
                pack=settings["pack"],
            )
            return list(islice(data.iter_from(0), count))

        train = rows("train", 2 * n)
        held = rows("validation", n)
    else:
        cfg = hm.nn.DecoderConfig(
            layers=args.layers,
            width=args.width,
            heads=4,
            kv_heads=2,
            hidden=args.hidden,
            context_length=args.length,
            attention=args.attention or "auto",
        )

        def sample(path, count):
            corpus = hm.ByteCorpus(path, context_length=args.length, batch_size=args.batch_size, seed=7)
            return [corpus.batch(i) for i in range(count)]

        train = sample(TRAIN, 2 * n)
        held = sample(VALIDATION, n)
    return hm.tune_shards(
        cfg,
        args.devices,
        warmup=train[:n],
        measured=train[n:],
        heldout=held,
        repeats=args.repeats,
        live_budget_bytes=args.live_budget_bytes,
        layer_splits=args.split,
        window_sizes=args.windows,
        checkpoint_blocks=args.checkpoint_blocks,
        activation_dtype=storage,
        loss_chunk_size=args.loss_chunk_size,
        **opts,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", default=["cpu", "cpu"])
    p.add_argument(
        "--indexed-run", type=Path, help="Use the saved FP32 config and cache, with disposable weights"
    )
    p.add_argument("--split", nargs="+", type=int, action="append", help="Additional layer counts to compare")
    p.add_argument("--windows", nargs="+", type=int)
    p.add_argument("--live-budget-bytes", type=int)
    p.add_argument("--checkpoint-blocks", action="store_true", default=None)
    p.add_argument("--activation-dtype", choices=("float32", "float16", "bfloat16"))
    p.add_argument("--attention", choices=("auto", "streaming", "online"))
    p.add_argument("--loss-chunk-size", type=int)
    for name, default in (
        ("repeats", 5),
        ("layers", 4),
        ("length", 12),
        ("batch-size", 1),
        ("width", 32),
        ("hidden", 64),
        ("accumulation", 4),
    ):
        p.add_argument("--" + name, type=int, default=default)
    try:
        result = tune(p.parse_args(argv))
        print(json.dumps(result, indent=2, allow_nan=False))
        if result["chosen"] is None:
            p.exit(2)
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
