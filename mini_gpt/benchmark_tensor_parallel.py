"""Check tensor-parallel gradients, optimizer steps and per-rank weight limits."""
import argparse
from contextlib import ExitStack
import json
import math
from time import perf_counter

import hemera as hm


class _Audit(hm.Stream):
    largest_slot = 0

    def _new(self, shape, dtype):
        self.largest_slot = max(self.largest_slot, math.prod(shape))
        return super()._new(shape, dtype)


def _error(a, b):
    if a.shape != b.shape:
        raise AssertionError("Comparison shape mismatch")
    maximum = 0.
    for x, y in zip(a._read(), b._read(), strict=True):
        delta = abs(x-y)
        if not math.isfinite(delta):
            raise AssertionError("Nonfinite comparison")
        maximum = max(maximum, delta)
    return maximum


def _streams(stack, devices):
    return [stack.enter_context(_Audit(d, webgpu_batch_size=16)) for d in devices]


def compare(devices, tied=True):
    cfg = hm.nn.DecoderConfig(vocab_size=37, width=24, heads=6, kv_heads=3, hidden=47,
                              context_length=7, layers=2, tie_embeddings=tied, attention="online")
    hm.manual_seed(59)
    source = hm.nn.CausalLM(cfg)
    x = hm.tensor([[0, 1, 2, 3, 17, 18, 36], [36, 4, 5, 0, 1, 3, 4]], dtype=hm.int32)
    y = hm.tensor([[-100, -100, -100, 36, 16, 2, 9], [1, 6, 2, 3, 4, 2, 6]], dtype=hm.int32)
    with ExitStack() as stack:
        streams = _streams(stack, devices)
        ref = hm.ResidentLM(source, stack.enter_context(hm.Stream("cpu")), loss_chunk_size=3)
        model = hm.TensorParallelLM(source, streams, loss_chunk_size=3, checkpoint_blocks=True)
        results, before, after, shards = [], [], [], []
        for m in (ref, model):
            opt = hm.optim.AdamW(m.parameters(), lr=.002, eps=1e-5)
            ids, labels = m.input_stream.tokens(x), m.output_stream.tokens(y)
            with hm.no_grad():
                logits = m(ids).cpu()
            before = [s.stats for s in streams]
            loss = m.loss(ids, labels)
            loss.backward()
            opt.step()
            for stream in streams:
                stream.synchronize()
            after = [s.stats for s in streams]
            if isinstance(m, hm.TensorParallelLM):
                shards = m.shard_report(opt)
                grads = m.dense_state_dict(gradients=True)
                state = m.dense_state_dict()
            else:
                grads = {}
                for name, param in m.named_parameters():
                    assert param.grad is not None
                    grads[name] = param.grad.cpu()
                state = m.state_dict()
            results.append((logits, loss.cpu(), grads, state))
        a, b = results
        errors = dict(logits=_error(a[0], b[0]), loss=_error(a[1], b[1]),
                      gradient=max(_error(t, b[2][k]) for k, t in a[2].items()),
                      update=max(_error(t, b[3][k]) for k, t in a[3].items()))
        if max(errors.values()) > 5e-5:
            raise AssertionError(f"Tensor parallel mismatch {errors}")
        traffic = [dict(upload_bytes=v.upload_bytes-u.upload_bytes,
                        download_bytes=v.download_bytes-u.download_bytes)
                   for u, v in zip(before, after, strict=True)]
        return dict(tied=tied, max_abs_error=errors, shards=shards, training_transfers=traffic,
                    parameters=sum(t.numel() for t in model.parameters()))


def oversized(devices):
    """Train a tied table 256 elements past the per-tensor ceiling without creating it."""
    cfg = hm.nn.DecoderConfig(vocab_size=65537, width=256, heads=8, kv_heads=4,
                              context_length=8, hidden=256, layers=1)
    plan = hm.plan_tensor_parallel(cfg, len(devices), loss_chunk_size=4)
    hm.manual_seed(59)
    with ExitStack() as stack:
        streams = _streams(stack, devices)
        started = perf_counter()
        model = hm.TensorParallelLM(cfg, streams, loss_chunk_size=4)
        opt = hm.optim.AdamW(model.parameters(), lr=.001)
        ids = [0, 32767, 32768, 65536, 1, 50000, 19, 300]
        x = model.input_stream.tokens(hm.tensor([ids], dtype=hm.int32))
        y = model.output_stream.tokens(hm.tensor([ids[1:] + [0]], dtype=hm.int32))
        model.synchronize()
        setup = perf_counter() - started
        started = perf_counter()
        loss = model.loss(x, y)
        loss.backward()
        opt.step()
        model.synchronize()
        elapsed = perf_counter() - started
        report = model.shard_report(opt)
        with hm.no_grad():
            before = loss.cpu().item()
            after = model.loss(x, y).cpu().item()
        largest = max(s.largest_slot for s in streams)
        if not largest <= plan["physical_tensor_limit"] < plan["largest_logical_weight_elements"]:
            raise AssertionError("Weight partition limit check failed")
        if not math.isfinite(before + after) or before == after:
            raise AssertionError("The oversized training step failed to change the loss")
        for actual, predicted in zip(report, plan["shards"], strict=True):
            if actual["total_bytes"] != predicted["total_bytes"]:
                raise AssertionError("Persistent payload differs from the plan")
        return dict(config=cfg.to_dict(), parameters=sum(t.numel() for t in model.parameters()),
                    plan=plan, measured=report, largest_slot_elements=largest,
                    loss_before=before, loss_after=after, setup_seconds=setup, update_seconds=elapsed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cpu"])
    parser.add_argument("--oversized", action="store_true", help="Also run a 16,777,472-element tied embedding")
    args = parser.parse_args(argv)
    if not 2 <= len(args.devices) <= 3:
        parser.error("This comparison uses three KV heads. Choose two or three ranks.")
    report = dict(version=hm.__version__, devices=args.devices,
                  parity=[compare(args.devices, tied) for tied in (True, False)])
    if args.oversized:
        report["oversized"] = oversized(args.devices)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
