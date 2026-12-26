"""Train a small causal decoder on the bundled documentation or a local text file."""
import argparse
import math
from pathlib import Path

import hemera as hm
from hemera import nn

from .evaluate import validation_loss
from .model import CONFIG, DEMO, TRAIN, VALIDATION, new_model, sample

STEPS = 20


def train(group, args):
    index = args.device_index
    if args.backend in ("webgpu", "vulkan", "nvidia"):
        index += group.rank
        info = hm.webgpu.adapters(args.backend)[index]
        print(f"Rank {group.rank} on {info['device']} via {info['backend_type']} (adapter {index})")
    with hm.backend(args.backend, device=index), hm.autocast(enabled=args.precision == "float16"):
        return train_replica(group, args)


def train_replica(group, args):
    corpus = hm.ByteCorpus(args.text or b"red green blue " * 80,
                           context_length=CONFIG.context_length, batch_size=2, seed=13)
    model = new_model()
    optimizer = hm.optim.AdamW(model.parameters(), lr=0.008, betas=(0.9, 0.95), weight_decay=0.01)
    first = hm.load_checkpoint(args.checkpoint, model, optimizer) if args.resume else 0
    if group.world_size > 1:
        group.broadcast_parameters(model)
    if group.rank == 0:
        print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {hm.get_backend()} "
              f"({args.precision}, {group.world_size} worker(s))")
    validation = args.validation.read_bytes() if args.validation and group.rank == 0 else None
    for epoch in range(first, first + args.epochs):
        model.train()
        total = 0.0
        for step in range(STEPS):
            optimizer.zero_grad()
            # Two equally sized microbatches contribute to one clipped update.
            for micro in range(2):
                index = ((epoch * STEPS + step) * 2 + micro) * group.world_size + group.rank
                if group.world_size > 1:
                    # Independent dropout streams, reproducible at epoch boundaries.
                    hm.manual_seed(1000003 + index)
                x, y = corpus.batch(index)
                loss = model.loss(x, y) / 2
                total += loss.backward_and_item()
            if group.world_size > 1:
                group.average_gradients(model)
            nn.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        mean_loss = group.mean(total / STEPS)
        if group.rank == 0:
            report = f"epoch {epoch + 1}   mean token loss {mean_loss:.5f}"
            if validation is not None:
                report += f"   validation {validation_loss(model, validation):.5f}"
            print(report, flush=True)
            if args.checkpoint:
                hm.save_checkpoint(args.checkpoint, model, optimizer, epoch=epoch + 1)
    if group.rank:
        return
    print("Generated", repr(sample(model, args.prompt, args.temperature)))
    if args.checkpoint and args.epochs:
        print(f"Saved {args.checkpoint}")


def main(argv=None, *, toy=False):
    description = "Train on a repeating color sequence or local text." if toy else __doc__
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--text", type=Path, default=None if toy else TRAIN,
                        help=f"Plain text containing at least {CONFIG.context_length + 1} bytes")
    parser.add_argument("--validation", type=Path, help="Score a small held-out file after each epoch")
    parser.add_argument("--epochs", type=int, default=3, help=f"Additional epochs of {STEPS} updates")
    parser.add_argument("--world-size", type=int, default=1, help="Synchronous local data-parallel replicas")
    parser.add_argument("--precision", choices=("float32", "float16"), default="float32")
    parser.add_argument("--backend", choices=("reference", "parallel", "accelerate", "metal", "webgpu", "vulkan", "nvidia"),
                        default="reference")
    parser.add_argument("--device-index", type=int, default=0, help="First WebGPU adapter in backend order")
    parser.add_argument("--checkpoint", type=Path, default=None if toy else Path("runs/mini-gpt.json"),
                        help="Save training state at the end of each epoch")
    parser.add_argument("--resume", action="store_true", help="Continue a saved training run")
    parser.add_argument("--prompt", default="red " if toy else "The model ", help="Generation prefix")
    parser.add_argument("--temperature", type=float, default=0.0 if toy else 0.8,
                        help="Sampling temperature, 0 for greedy decoding")
    args = parser.parse_args(argv)
    if args.epochs < 0 or not args.prompt:
        parser.error("Provide nonnegative epochs and a nonempty prompt")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    for flag, data in (("--text", args.text), ("--validation", args.validation)):
        if data and (not data.is_file() or data.stat().st_size <= CONFIG.context_length):
            parser.error(f"{flag} requires a file with at least {CONFIG.context_length + 1} bytes")
    if args.text and args.validation and args.text.samefile(args.validation):
        parser.error("Use separate files for training and validation")
    if args.resume and not args.checkpoint:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint:
        path = args.checkpoint.resolve()
        inputs = (TRAIN, VALIDATION, DEMO, args.text, args.validation)
        if any(data and path == data.resolve() for data in inputs):
            parser.error("Choose a checkpoint path separate from the data and bundled weights")
        if args.resume and not path.is_file():
            parser.error(f"Cannot resume without a checkpoint at {args.checkpoint}")
        if not args.resume and path.exists():
            parser.error("Checkpoint exists. Use --resume or choose a new path")
    if args.world_size < 1:
        parser.error("--world-size must be positive")
    if args.backend in ("webgpu", "vulkan", "nvidia"):
        adapters = hm.webgpu.adapters(args.backend)
        if args.device_index < 0 or args.device_index + args.world_size > len(adapters):
            parser.error(f"Found {len(adapters)} {args.backend} adapter(s). Install the webgpu extra, "
                         "check the driver and select one adapter per worker.")
    elif args.device_index != 0 or args.backend not in hm.available_backends():
        parser.error("Backend unavailable or device index unsupported for that backend")
    if args.checkpoint and args.epochs:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    hm.distributed.run(train, args, world_size=args.world_size)


if __name__ == "__main__":
    main()
