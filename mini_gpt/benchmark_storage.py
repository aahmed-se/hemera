"""Measure retained activation buffers, stage traffic and FP32-relative drift."""
import argparse
from contextlib import ExitStack
import json
import math

import hemera as hm
from hemera._kernels import Op
from .model import TRAIN


def _boundaries(loss):
    # Discover the actual live slots, deduplicating the two residual consumers.
    seen, slots, stack = set(), set(), [loss]
    while stack:
        y = stack.pop()
        if y in seen or y._node is None:
            continue
        seen.add(y)
        if y._node.op in (Op.GATHER, "stage_transfer", "decoder_block"):
            slots.add(y._slot)
        stack.extend(y._node.parents)
    if not slots or any(s.data is None or s.data.nbytes != s.nbytes for s in slots):
        raise RuntimeError("Missing or inconsistent checkpoint storage")
    return slots


def _measure(source, devices, inputs, targets, dtype) -> tuple[dict, list]:
    with ExitStack() as stack:
        streams = [stack.enter_context(hm.Stream(name, webgpu_batch_size=16)) for name in devices]
        net = hm.ShardedLM(source, streams, checkpoint_blocks=True, activation_dtype=dtype)
        ids = net.input_stream.tokens(inputs)
        labels = net.output_stream.tokens(targets)
        # Initialize persistent attention maps before counting transient storage.
        with hm.no_grad():
            warm = net.loss(ids, labels)
            net.synchronize()
            del warm
        for stream in streams:
            stream.reset_peak_memory_stats()
        before = [s.stats for s in streams]
        forward, backward = net.forward_bytes, net.backward_bytes
        loss = net.loss(ids, labels)
        net.synchronize()
        retained = sum(s.stats.live_bytes - prev.live_bytes for s, prev in zip(streams, before, strict=True))
        saved = _boundaries(loss)
        if any(s.dtype != dtype for s in saved):
            raise RuntimeError("Wrong boundary dtype")
        boundary_bytes = sum(s.nbytes for s in saved)
        loss.backward()
        net.synchronize()
        after = [s.stats for s in streams]
        upload = sum(b.upload_bytes - a.upload_bytes for a, b in zip(before, after, strict=True))
        download = sum(b.download_bytes - a.download_bytes for a, b in zip(before, after, strict=True))
        sent = net.forward_bytes - forward
        returned = net.backward_bytes - backward
        plan = hm.plan_shards(source, len(devices), batch_size=inputs.shape[0], sequence_length=inputs.shape[1],
                              activation_dtype=dtype)
        if not (upload == download == sent + returned == plan["boundary_bytes_per_microbatch"] and sent == returned):
            raise RuntimeError("Measured stage transfers do not match the plan")
        grads = []
        for param in net.parameters():
            grad = param.grad
            if grad is None or grad.dtype != hm.float32:
                raise RuntimeError("Expected FP32 gradients on every trainable parameter")
            grads.append(grad.cpu()._read())
        return dict(activation_dtype=dtype, loss=loss.cpu().item(), saved_boundaries=len(saved),
                    boundary_bytes=boundary_bytes, retained_forward_bytes=retained,
                    forward_stage_bytes=sent, backward_stage_bytes=returned,
                    upload_bytes=upload, download_bytes=download,
                    peak_live_bytes_by_stage=[s.peak_live_bytes for s in after]), grads


def benchmark(devices, *, length=16, batch_size=2):
    """Same weights and token IDs across storage formats. All matmuls use FP32."""
    if len(devices) != 2:
        raise ValueError("Supply two streams")
    hm.manual_seed(57)
    cfg = hm.nn.DecoderConfig(layers=4, width=32, hidden=64, heads=4, kv_heads=2, context_length=length)
    source = hm.nn.CausalLM(cfg)
    x, y = hm.ByteCorpus(TRAIN, context_length=length, batch_size=batch_size, seed=57).batch(0)
    with hm.autocast(enabled=False):
        base, reference = _measure(source, devices, x, y, hm.float32)
        norm2 = math.fsum(v * v for group in reference for v in group)
        base.update(absolute_loss_drift=0., relative_gradient_l2=0.)
        results = [base]
        for dtype in (hm.float16, hm.bfloat16):
            record, gradients = _measure(source, devices, x, y, dtype)
            diff2 = math.fsum((a - b)**2 for group, expected in zip(gradients, reference, strict=True)
                              for a, b in zip(group, expected, strict=True))
            record.update(absolute_loss_drift=abs(record["loss"] - base["loss"]),
                          relative_gradient_l2=math.sqrt(diff2 / norm2))
            results.append(record)
    return dict(version=hm.__version__, devices=list(devices), sequence_length=length,
                batch_size=batch_size, config=cfg.to_dict(), seed=57, results=results)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs=2, default=["cpu", "cpu"])
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    args = p.parse_args(argv)
    print(json.dumps(benchmark(args.devices, length=args.length, batch_size=args.batch_size),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
