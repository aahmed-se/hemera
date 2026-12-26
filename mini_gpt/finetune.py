"""Tune the bundled mini-GPT with frozen FP32 or packed projections."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Literal

import hemera as hm
from hemera._files import atomic_write
from .compare_optimizers import evaluate, validation_batches
from .model import CONFIG, DEMO, TRAIN, VALIDATION, new_model


@dataclass(frozen=True)
class Recipe:
    format: Literal["float32", "int8", "int4", "nf4"] = "nf4"
    block_size: int = 64
    rank: int = 4
    alpha: float = 8.0
    dropout: float = 0.0
    targets: tuple[str, ...] = ("q", "v")
    seed: int = 7
    lr: float = 0.003
    batch_size: int = 4


def read_base(path):
    if path.suffix == ".safetensors" and "hemera.packed_decoder" in hm.safetensors_metadata(path):
        packed = hm.nn.QuantizedLM.load(path)
        if packed.config != CONFIG:
            raise ValueError("Expected the bundled mini-GPT architecture")
        return packed
    base = new_model()
    if path.suffix == ".safetensors":
        base.load_state_dict(hm.load_safetensors(path))
    else:
        hm.load_checkpoint(path, base)
    return base


def run(args):
    out = args.out
    recipe = out / "recipe.json"
    resume = out / "trainer.safetensors"
    adapter = out / "adapter.safetensors"
    packed = out / "base.safetensors"
    cache = out / "tokens.bin"
    merged = out / "merged.safetensors"
    report = out / "metrics.json"
    supplied = {key: getattr(args, key) for key in Recipe.__dataclass_fields__ if getattr(args, key) is not None}
    if args.resume:
        if supplied or args.text is not None:
            raise ValueError("Resume reuses the saved options and training tokens")
        options = Recipe(**json.loads(recipe.read_text()))
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Choose an empty output directory or use --resume")
        options = Recipe(**supplied)
    if type(options.batch_size) is not int or options.batch_size < 1:
        raise ValueError("Expected a positive batch size")
    validation = list(validation_batches(args.validation.read_bytes()))
    if not validation:
        raise ValueError("Validation needs at least two bytes")
    source = args.base or (packed if args.resume and options.format != "float32" else DEMO)
    base = read_base(source)
    if isinstance(base, hm.nn.QuantizedLM):
        if not args.resume:
            options = Recipe(**{"format": base.format, "block_size": base.block_size, **supplied})
        if options.format != base.format or options.block_size != base.block_size:
            raise ValueError("Packed base and requested quantization must match")
        original_bytes = base.storage_report()["frozen_fp32_bytes"] + sum(
            4 * math.prod(m.weight.shape) for m in base.modules() if isinstance(m, hm.nn.QuantizedLinear))
    else:
        original_bytes = sum(t.nbytes for t in base.parameters())
        if options.format != "float32":
            base = hm.nn.QuantizedLM(base, options.format, block_size=options.block_size)
    hm.manual_seed(options.seed)
    model = hm.nn.AdapterLM(base, format=None if options.format == "float32" else options.format,
                            block_size=options.block_size, rank=options.rank, alpha=options.alpha,
                            targets=tuple(options.targets), dropout=options.dropout)
    optimizer = hm.optim.AdamW(model.parameters(), lr=options.lr, betas=(0.9, 0.95), weight_decay=0.0)
    if not args.resume:
        text = (args.text or TRAIN).read_text(encoding="utf-8")
        if len(text.encode()) < 2:
            raise ValueError("Training needs at least two bytes")
        out.mkdir(parents=True, exist_ok=True)
        if isinstance(base, hm.nn.QuantizedLM):
            base.save(packed)
        hm.prepare_tokens(cache, [text])
        with atomic_write(recipe, binary=False) as f:
            json.dump(asdict(options), f, indent=2, allow_nan=False)
    del base
    data = hm.TokenDataset(cache, context_length=CONFIG.context_length, batch_size=options.batch_size,
                           pack=True, shuffle=True, seed=options.seed)
    trainer = hm.Trainer(model, optimizer, data)
    if args.resume:
        trainer.load(resume)
    start_tokens = trainer.tokens
    before = evaluate(model, validation)
    start = perf_counter()
    losses = trainer.train(args.steps)
    elapsed = perf_counter() - start
    after = evaluate(model, validation)
    if not all(map(math.isfinite, [before, *losses, after])):
        raise ValueError("Nonfinite training or validation loss")
    trainer.save(resume)
    model.save_adapter(adapter)
    restored = hm.nn.AdapterLM.load_adapter(read_base(packed if options.format != "float32" else source), adapter)
    if evaluate(restored, validation) != after:
        raise RuntimeError("Adapter reload changed validation loss")
    result = dict(**asdict(options), fp32_base_bytes=original_bytes, **model.storage_report(), steps=trainer.step,
                  tokens=trainer.tokens, update_count=args.steps, tokens_per_second=(trainer.tokens-start_tokens)/elapsed,
                  mean_training_loss=sum(losses)/len(losses), validation_targets=sum(n for _, _, n in validation),
                  validation_before=before, validation_after=after, adapter_file_bytes=adapter.stat().st_size)
    if args.merge or merged.exists():
        dense = restored.merge()
        score = evaluate(dense, validation)
        if not math.isclose(after, score, abs_tol=1e-5, rel_tol=1e-5):
            raise RuntimeError("Merged decoder failed validation parity")
        hm.save_safetensors(dense.state_dict(), merged)
        result["merged_validation"] = score
    with atomic_write(report, binary=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Matching mini-GPT JSON or SafeTensors weights")
    parser.add_argument("--text", type=Path, help="UTF-8 training data, defaults to bundled corpus")
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--out", type=Path, default=Path("runs/adapter"))
    parser.add_argument("--steps", type=int, default=40, help="Additional optimizer updates")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge", action="store_true", help="Also export a dense FP32 decoder")
    parser.add_argument("--format", choices=("float32", "int8", "int4", "nf4"), help="Defaults to nf4")
    parser.add_argument("--targets", nargs="+", choices=("q", "k", "v", "out", "gate", "up", "down"))
    for key, kind in (("rank", int), ("alpha", float), ("dropout", float), ("block-size", int),
                      ("batch-size", int), ("seed", int), ("lr", float)):
        parser.add_argument("--" + key, type=kind)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    try:
        print(json.dumps(run(args), indent=2))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
