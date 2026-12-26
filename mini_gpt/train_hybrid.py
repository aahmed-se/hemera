"""Train and verify a small, byte-level state-space decoder on the Blood CPU tape."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import hemera as hm
from .model import TRAIN, VALIDATION


def chunk_loss(model, inputs, targets, chunk_size):
    """Mean over a dense batch of equal-length byte windows, including the shorter last chunk."""
    state = None
    total = None
    steps = inputs.shape[1]
    for i in range(0, steps, chunk_size):
        j = min(steps, i + chunk_size)
        logits, state = model.forward_chunk(inputs[:, i:j], state)
        term = hm.nn.token_cross_entropy(logits, targets[:, i:j]) * ((j - i) / steps)
        total = term if total is None else total + term
    return total


def verify(model, inputs):
    """Compare cached one-token outputs with a single full pass on the same weights."""
    with hm.no_grad():
        full = model(inputs)
        state = None
        error = 0.0
        sizes = []
        for i in range(inputs.shape[1]):
            logits, state = model.forward_chunk(inputs[:, i:i + 1], state)
            sizes.append(state.nbytes)
            for a, b in zip(logits._read(), full[:, i:i + 1]._read(), strict=True):
                if not math.isclose(a, b, abs_tol=2e-5, rel_tol=2e-5):
                    raise RuntimeError(f"Cached logits differ at token {i}")
                error = max(error, abs(a - b))
        return error, sizes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", default="ssm,attention", help="Comma-separated mixers, e.g. ssm,ssm")
    parser.add_argument("--steps", type=int, default=20, help="Additional AdamW updates")
    parser.add_argument("--chunk-size", type=int, default=7)
    parser.add_argument("--checkpoint", type=Path, help="Optional training checkpoint (.json)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--text", type=Path, default=TRAIN)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.chunk_size < 1:
        parser.error("Steps and chunk size must be positive")
    if args.resume and not args.checkpoint:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint and args.checkpoint.suffix != ".json":
        parser.error("Use a .json training checkpoint")
    if args.checkpoint and args.checkpoint.exists() and not args.resume:
        parser.error("Checkpoint exists. Use --resume or a new path")
    hm.manual_seed(56)
    cfg = hm.nn.HybridConfig(layout=tuple(s.strip() for s in args.layout.split(",")),
                             width=32, hidden=64, state_size=8, context_length=24)
    model = hm.nn.HybridLM(cfg)
    opt = hm.optim.AdamW(model.parameters(), lr=0.003)
    train, valid = args.text.read_bytes(), args.validation.read_bytes()
    options = dict(context_length=cfg.context_length, batch_size=2, seed=56)
    metadata = dict(train=hashlib.sha256(train).hexdigest(), validation=hashlib.sha256(valid).hexdigest(),
                    chunk_size=args.chunk_size, **options)
    data = hm.ByteCorpus(train, **options)
    validation = hm.ByteCorpus(valid, **options)
    start = hm.load_checkpoint(args.checkpoint, model, opt, expected_metadata=metadata) if args.resume else 0

    def score():
        model.eval()
        with hm.no_grad():
            return sum(model.loss(*validation.batch(i)).item() for i in range(8)) / 8

    before = score()
    model.train()
    for step in range(start, start + args.steps):
        opt.zero_grad()
        loss = chunk_loss(model, *data.batch(step), args.chunk_size)
        if loss is None or not math.isfinite(loss.backward_and_item()):
            raise ValueError("Nonfinite training loss")
        hm.nn.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    after = score()
    error, sizes = verify(model, validation.batch(0)[0][:1])
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        hm.save_checkpoint(args.checkpoint, model, opt, epoch=start + args.steps, metadata=metadata)
    report = dict(layout=cfg.layout, parameters=sum(p.numel() for p in model.parameters()),
                  start_step=start, step=start + args.steps, chunk_size=args.chunk_size,
                  validation_targets=8 * 2 * cfg.context_length, validation_before=before, validation_after=after,
                  max_logit_error=error, cache_bytes_by_position=sizes)
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
