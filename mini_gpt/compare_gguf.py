"""Compare packed GGUF inference on one CPU rank and a chosen device mesh."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import hemera as hm


def _run(path, mesh, prompt, steps, repeats, kv_dtype):
    start = perf_counter()
    with hm.from_gguf(path, mesh=mesh, kv_dtype=kv_dtype) as model:
        load_seconds = perf_counter() - start
        tok = model.tokenizer
        if tok is None:
            raise ValueError("Missing GGUF tokenizer")
        ids = tok.encode(prompt)
        total = len(ids) + steps - 1
        if not ids or total > model.config.context_length:
            raise ValueError("Provide a nonempty prompt with room for the requested steps")
        prefill, decode = [], []
        rows, output, baseline = [], [], []
        cold = 0.0
        with model.cache(
            num_pages=(total + 15) // 16, page_size=16, max_sequences=1, share_prefix=False
        ) as cache:
            # Reuse the same executable plans. Drop every KV page between trials.
            for trial in range(repeats + 1):
                tokens = ids
                output = []
                rows = []
                first = 0.0
                start = perf_counter()
                for i in range(steps):
                    scores = cache.append({0: tokens})._read()
                    tokens = [scores.index(max(scores))]
                    if not i:
                        first = perf_counter()
                    output.extend(tokens)
                    rows.append(scores)
                end = perf_counter()
                cache.release(0)
                if trial:
                    prefill.append(first - start)
                    decode.append(end - first)
                else:
                    cold = first - start
                    baseline = output
                if output != baseline:
                    raise ValueError("Different greedy tokens across repeated trials")
            report = dict(
                mesh=list(mesh.devices),
                format=model.format,
                kv_dtype=kv_dtype,
                load_seconds=load_seconds,
                weight_bytes=model.weight_bytes,
                device_weight_bytes=model.device_bytes,
                kv_bytes=cache.nbytes,
                prompt_tokens=len(ids),
                generated_ids=output,
                text=tok.decode(output),
                cold_first_token_s=cold,
                median_first_token_s=median(prefill),
                median_decode_tokens_s=(steps - 1) / median(decode),
                execution=cache.execution_stats,
                transfers=cache.transfers,
            )
            return report, rows


def compare(path, mesh, *, prompt="The capital of France is", steps=4, repeats=3, kv_dtype="float32"):
    if steps < 2 or repeats < 1:
        raise ValueError("Use at least two steps and one measured repetition")
    cpu, ref = _run(path, hm.DeviceMesh.cpu(1), prompt, steps, repeats, "float32")
    device, actual = _run(path, mesh, prompt, steps, repeats, kv_dtype)
    # Compare only rows with identical histories, including the first divergence.
    errors = []
    for a, b in zip(ref, actual, strict=True):
        if not all(map(math.isfinite, a)) or not all(map(math.isfinite, b)):
            raise ValueError("Nonfinite logits")
        errors.append(max(abs(x - y) for x, y in zip(a, b, strict=True)))
        if a.index(max(a)) != b.index(max(b)):
            break
    return dict(
        checkpoint=path.name,
        version=hm.__version__,
        steps=steps,
        repeats=repeats,
        same_tokens=cpu["generated_ids"] == device["generated_ids"],
        compared_rows=len(errors),
        max_abs_error=max(errors),
        cpu=cpu,
        selected=device,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--mesh", nargs="+", required=True)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--kv-dtype", choices=("float32", "float16"), default="float32")
    args = p.parse_args()
    try:
        report = compare(
            args.path,
            hm.DeviceMesh(args.mesh),
            prompt=args.prompt,
            steps=args.steps,
            repeats=args.repeats,
            kv_dtype=args.kv_dtype,
        )
    except (ValueError, TypeError, BufferError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
