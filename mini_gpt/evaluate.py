"""Compare a checkpoint with the same decoder at initialization, then sample it."""
import argparse
import math
from pathlib import Path

import hemera as hm

from .model import CONFIG, DEMO, VALIDATION, new_model, sample


def validation_loss(model: hm.nn.CausalLM, text: bytes) -> float:
    """Mean next-byte cross-entropy over complete, non-overlapping target windows."""
    width = model.config.context_length
    starts = range(0, len(text) - width, width)
    if not starts:
        raise ValueError(f"Validation requires at least {width + 1} bytes")
    total = 0.0
    model.eval()
    with hm.no_grad():
        for i in range(0, len(starts), 8):
            batch = starts[i:i + 8]
            ids = hm.tensor([list(text[j:j + width]) for j in batch])
            labels = hm.tensor([list(text[j + 1:j + width + 1]) for j in batch])
            total += model.loss(ids, labels).item() * len(batch)
    return total / len(starts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEMO, help="Defaults to the bundled weights")
    parser.add_argument("--text", type=Path, default=VALIDATION, help="Held-out text for scoring")
    parser.add_argument("--prompt", default="The model ", help="Generation prefix")
    parser.add_argument("--temperature", type=float, default=0.8, help="Use 0 for greedy decoding")
    parser.add_argument("--tokens", type=int, default=32, help="New bytes to generate, 0 for scores only")
    args = parser.parse_args(argv)
    if not args.prompt or args.tokens < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Use a nonempty prompt, nonnegative token count and finite nonnegative temperature")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found at {args.checkpoint}")
    if not args.text.is_file() or args.text.stat().st_size <= CONFIG.context_length:
        parser.error(f"--text requires a file with at least {CONFIG.context_length + 1} bytes")
    text = args.text.read_bytes()
    model = new_model()
    initial = validation_loss(model, text)
    epoch = hm.load_checkpoint(args.checkpoint, model)
    final = validation_loss(model, text)
    targets = (len(text) - 1) // CONFIG.context_length * CONFIG.context_length
    print(f"Validation on {targets:,} target bytes (nats per byte, lower is better)")
    print(f"Initial    {initial:.5f}")
    print(f"Epoch {epoch:<4} {final:.5f}")
    if args.tokens:
        print("Generated", repr(sample(model, args.prompt, args.temperature, args.tokens)))


if __name__ == "__main__":
    main()
