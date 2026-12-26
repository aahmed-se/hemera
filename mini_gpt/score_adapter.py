"""Score a saved mini-GPT adapter and sample from its decoder."""
import argparse
import math
from pathlib import Path

import hemera as hm

from .compare_optimizers import evaluate, validation_batches
from .finetune import read_base
from .model import DEMO, VALIDATION, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--base", type=Path, help="Override the run's packed base or the bundled FP32 checkpoint")
    parser.add_argument("--text", type=Path, default=VALIDATION)
    parser.add_argument("--prompt", default="The model ")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if not args.prompt or args.tokens < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Expected a prompt, nonnegative token count and finite nonnegative temperature")
    try:
        packed = args.run / "base.safetensors"
        base = read_base(args.base or (packed if packed.is_file() else DEMO))
        model = hm.nn.AdapterLM.load_adapter(base, args.run / "adapter.safetensors")
        batches = list(validation_batches(args.text.read_bytes()))
        if not batches:
            raise ValueError("Validation needs at least two bytes")
        print(f"Validation on {sum(n for _, _, n in batches):,} target bytes (nats per byte)")
        print(f"Frozen base   {evaluate(base, batches):.6f}")
        print(f"With adapter  {evaluate(model, batches):.6f}")
        if args.tokens:
            print("Generated", repr(sample(model.eval(), args.prompt, args.temperature, args.tokens)))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
