"""One fixed-batch CPU training workload, in a fresh process per engine."""
import argparse
import json
import math
import os
import subprocess
import random
import statistics
import time
import sys

import hemera as hm


def config():
    return hm.nn.DecoderConfig(vocab_size=8192, context_length=512, width=320,
                               heads=8, kv_heads=4, hidden=832, layers=7, dropout=0.0)


def compare_engines(args):
    """Isolate runtimes and validate the training trajectory before reporting speed."""
    results = []
    engines = ["reference", "parallel"]
    if "accelerate" in hm.available_backends():
        engines.append("accelerate")
    engines.append("torch")
    for engine in engines:
        python = os.environ.get("TORCH_PYTHON", sys.executable) if engine == "torch" else sys.executable
        cmd = [python, "-m", "benchmarks.llm", engine, "--steps", str(args.steps), "--warmup",
               str(args.warmup), "--length", str(args.length)]
        output = subprocess.check_output(cmd, text=True)
        results.append(json.loads(output))
    base = results[0]
    for result in results[1:]:
        if result["parameters"] != base["parameters"]:
            raise ValueError("Models have different parameter counts")
        for key in ("losses", "gradient_sample"):
            pairs = zip(base[key], result[key], strict=True)
            if not all(math.isclose(x, y, abs_tol=2e-5, rel_tol=2e-4) for x, y in pairs):
                raise ValueError(f"{result['engine']} disagrees with reference on {key}")
    print(json.dumps(results, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("reference", "parallel", "accelerate", "torch", "compare"))
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    cfg = config()
    if args.steps < 1 or args.warmup < 0 or not 1 <= args.length <= cfg.context_length:
        parser.error("Invalid benchmark size")
    if args.engine == "compare":
        if args.checkpoint:
            parser.error("Measure checkpointing separately")
        return compare_engines(args)
    if args.checkpoint and args.engine == "torch":
        parser.error("Activation checkpointing is a separate Hemera experiment")
    hm.manual_seed(7)
    model = hm.nn.CausalLM(cfg)
    params = sum(p.numel() for p in model.parameters())
    rng = random.Random(13)
    ids = [rng.randrange(cfg.vocab_size) for _ in range(args.length + 1)]
    options = dict(lr=0.0001, eps=1e-8, betas=(0.9, 0.95), weight_decay=0.01)
    info = {}
    if args.engine == "torch":
        import torch
        from . import compare
        weights = {key: value.numpy() for key, value in model.named_parameters()}
        del model
        net = compare.TorchGPT(weights, "cpu", cfg)
        opt = torch.optim.AdamW(net.parameters(), **options)
        a, b = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
        info.update(torch_version=torch.__version__, threads=torch.get_num_threads())

        def update():
            opt.zero_grad(set_to_none=True)
            loss = net.loss(a, b)
            loss.backward()
            opt.step()
            return loss.item()
    else:
        model.checkpoint_blocks = args.checkpoint
        optimizer = hm.optim.AdamW(model.parameters(), **options)
        x, y = (hm.tensor([data], dtype=hm.int32) for data in (ids[:-1], ids[1:]))

        def update():
            optimizer.zero_grad()
            value = model.loss(x, y).backward_and_item()
            optimizer.step()
            return value

    times, losses = [], []
    with hm.backend("reference" if args.engine == "torch" else args.engine):
        for i in range(args.warmup + args.steps):
            start = time.perf_counter()
            losses.append(update())
            if i >= args.warmup:
                times.append(time.perf_counter() - start)
    # Sample the same last-step adjoints after the timer stops.
    sample = []
    if args.engine == "torch":
        for value in net.parameters():
            grad = value.grad.flatten()
            sample.extend([grad[0].item(), grad[len(grad) // 2].item(), grad[-1].item()])
    else:
        for param in model.parameters():
            grad = param._node.grad
            sample.extend([grad[0], grad[len(grad) // 2], grad[-1]])
    info["gradient_sample"] = sample
    seconds = statistics.median(times)
    if sys.platform in ("darwin", "linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        info["peak_rss_mib"] = peak / (1048576 if sys.platform == "darwin" else 1024)
    print(json.dumps(dict(engine=args.engine, parameters=params, length=args.length,
                          version=hm.__version__, checkpoint=args.checkpoint, warmup=args.warmup,
                          median_ms=1000 * seconds, tokens_per_second=args.length / seconds,
                          seconds=times, losses=losses, **info), allow_nan=False))


if __name__ == "__main__":
    main()
