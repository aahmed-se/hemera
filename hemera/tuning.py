"""Opt-in, paired measurements for disposable model-parallel training windows."""

from contextlib import ExitStack
import hashlib
import math
from statistics import median
from time import perf_counter_ns

from . import nn, optim
from .sharded import ShardedLM, plan_shards
from .streams import Stream
from .tensor import _rng, manual_seed


def _splits(counts):
    """Move one block over each interior boundary in either direction."""
    yield counts
    for i in range(len(counts) - 1):
        for d in (-1, 1):
            other = counts.copy()
            other[i] += d
            other[i + 1] -= d
            if min(other) > 0:
                yield other


def _fingerprint(model, opt):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        a, b, step = opt.moments[p]
        h.update(step.to_bytes(8))
        for t in (p, a, b):
            h.update(t.cpu()._packed())
    return h.hexdigest()


def _update(model, opt, rows, window, clip):
    opt.zero_grad()
    pairs = [(model.input_stream.tokens(x), model.output_stream.tokens(y)) for x, y in rows]
    report = None
    if window is not None:
        result = model.pipeline_backward(pairs, window_size=window)
        report = result.summary()
        loss = result.loss.cpu().item()
    else:
        valid = sum(y._slot.valid_tokens for _, y in pairs)
        losses = []
        for x, y in pairs:
            part = model.loss(x, y) * (y._slot.valid_tokens / valid)
            part.backward()
            losses.append(part.cpu_async())
            del part
        loss = math.fsum(x.wait().item() for x in losses)
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite tuning loss")
    if clip is not None:
        optim.clip_grad_norm_(opt.params, clip)
    opt.step()
    model.synchronize()
    return loss, report


def _trial(cfg, devices, recipe, warmup, batch, options):
    manual_seed(options["seed"])
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                Stream(d, webgpu_batch_size=16, timing=True, live_budget_bytes=options["live_budget_bytes"])
            )
            for d in devices
        ]
        model = ShardedLM(
            cfg,
            streams,
            layer_counts=recipe["layer_counts"],
            checkpoint_blocks=options["checkpoint_blocks"],
            activation_dtype=options["activation_dtype"],
            loss_chunk_size=options["loss_chunk_size"],
        )
        opt = optim.AdamW(model.parameters(), lr=options["lr"], betas=options["betas"])
        window = recipe["window_size"]
        _update(model, opt, warmup, window, options["clip"])
        for s in streams:
            s.reset_peak_memory_stats()
        before = [s.stats for s in streams]
        start = perf_counter_ns()
        loss, report = _update(model, opt, batch, window, options["clip"])
        elapsed = perf_counter_ns() - start
        stages = []
        for rank, (stream, prev) in enumerate(zip(streams, before, strict=True)):
            current = stream.stats
            row = current.timing_since(prev)
            row.update(
                upload_bytes=current.upload_bytes - prev.upload_bytes,
                download_bytes=current.download_bytes - prev.download_bytes,
            )
            for k in ("stage_wait_ns", "payload_wait_ns", "drain_ns"):
                row[k] = report[k][rank] if report else None
            row.update(rank=rank, device=str(stream.device), peak_live_bytes=current.peak_live_bytes)
            stages.append(row)
        slowest = max(stages, key=lambda s: s["compute_ns"] + s["transfer_ns"] + s["fence_ns"])
        return dict(
            elapsed_ns=elapsed,
            loss=loss,
            peak_live_bytes=max(s["peak_live_bytes"] for s in stages),
            slowest_stage=slowest["rank"],
            stages=stages,
            update_sha256=_fingerprint(model, opt),
        )


def _score(base, rows):
    if len(rows) != len(base) or not rows:
        return {"eligible": False, "reason": "Incomplete measurements"}
    if any(a["update_sha256"] != b["update_sha256"] for a, b in zip(base, rows, strict=True)):
        return {"eligible": False, "reason": "Weights or AdamW state differ from sequential training"}
    ratios = [a["elapsed_ns"] / b["elapsed_ns"] for a, b in zip(base, rows, strict=True)]
    wins = sum(r > 1 for r in ratios)
    ratio = median(ratios)
    eligible = ratio >= 1.05 and wins >= math.ceil(0.8 * len(rows))
    return dict(
        eligible=eligible,
        median_speedup=ratio,
        wins=wins,
        reason="Consistent gain" if eligible else "Gain below 5% or fewer than 80% paired wins",
    )


def tune_shards(
    config: nn.DecoderConfig,
    devices,
    *,
    warmup,
    measured,
    heldout,
    repeats=5,
    seed=7,
    live_budget_bytes=None,
    window_sizes=None,
    layer_splits=None,
    checkpoint_blocks=None,
    activation_dtype="float32",
    loss_chunk_size=None,
    lr=0.003,
    betas=(0.9, 0.999),
    clip=None,
):
    """Compare fresh models on caller-supplied host batches. No live model or optimizer is mutated."""
    devices = tuple(devices)
    if type(config) is not nn.DecoderConfig or type(repeats) is not int or repeats < 5:
        raise ValueError("Expected a decoder config and at least five paired trials")
    warmup, measured, heldout = tuple(warmup), tuple(measured), tuple(heldout)
    count = len(measured)
    if count < 2 or len(warmup) != count or len(heldout) != count:
        raise ValueError("Supply three windows of the same size with at least two microbatches")
    if live_budget_bytes is not None and (type(live_budget_bytes) is not int or live_budget_bytes < 1):
        raise ValueError("Expected a positive byte budget per stream")
    default = plan_shards(config, len(devices), activation_dtype=activation_dtype)["layer_counts"]
    windows = sorted(
        {2, min(count, len(devices) + int(config.tie_embeddings))}
        if window_sizes is None
        else set(window_sizes)
    )
    if any(type(v) is not int or not 2 <= v <= count for v in windows) or not windows:
        raise ValueError("Invalid pipeline window size")
    splits = list(_splits(default)) if layer_splits is None else [default, *map(list, layer_splits)]
    options = dict(
        seed=seed,
        lr=lr,
        betas=betas,
        clip=clip,
        checkpoint_blocks=checkpoint_blocks,
        activation_dtype=activation_dtype,
        loss_chunk_size=loss_chunk_size,
        live_budget_bytes=live_budget_bytes,
    )
    candidates = []
    for counts in splits:
        plan = plan_shards(config, len(devices), layer_counts=counts, activation_dtype=activation_dtype)
        for size in [None, *windows]:
            recipe = dict(layer_counts=counts, pipeline=size is not None, window_size=size)
            if any(c["recipe"] == recipe for c in candidates):
                continue
            row: dict = dict(recipe=recipe, runs=[])
            if live_budget_bytes is not None and plan["max_rank_bytes"] > live_budget_bytes:
                row["rejected"] = "Persistent training buffers exceed the budget"
            candidates.append(row)

    def measure(items, key, batches):
        for i in range(repeats):
            for item in reversed(items) if i % 2 else items:
                if "rejected" in item:
                    continue
                try:
                    trial = _trial(config, devices, item["recipe"], warmup, batches, options)
                except (MemoryError, FloatingPointError) as exc:
                    item["rejected"] = str(exc)
                else:
                    item.setdefault(key, []).append(trial)

    state = _rng.getstate()
    try:
        measure(candidates, "runs", measured)
        reference = next((c for c in candidates if not c["recipe"]["pipeline"] and "rejected" not in c), None)
        result = dict(
            devices=list(devices),
            config=config.to_dict(),
            options=options,
            repeats=repeats,
            microbatches=count,
            candidates=candidates,
            chosen=None,
        )
        if reference is None:
            return dict(result, reason="No sequential reference fit the budget and completed successfully")
        for item in candidates:
            if "rejected" not in item:
                item["score"] = _score(reference["runs"], item["runs"])
        matches = [c for c in candidates if c is not reference and "median_speedup" in c.get("score", {})]
        best = max(
            matches, key=lambda c: (c["score"]["eligible"], c["score"]["median_speedup"]), default=None
        )
        chosen = reference
        reason = "Kept sequential execution because no alternative met the paired gain and parity criteria"
        finalists = [reference, best] if best is not None else [reference]
        measure(finalists, "heldout", heldout)
        if "rejected" in reference:
            return dict(result, reason="Sequential reference failed on held-out data")
        if best is not None and "rejected" not in best:
            best["heldout_score"] = _score(reference["heldout"], best["heldout"])
            if best["score"]["eligible"] and best["heldout_score"]["eligible"]:
                chosen = best
                reason = "Matched updates with at least 5% median gain and 80% wins on both sets"
            elif best["score"]["eligible"]:
                reason = "Held-out parity or timing was inconclusive, kept sequential execution"
        return dict(result, chosen=chosen["recipe"], reason=reason)
    finally:
        _rng.setstate(state)
