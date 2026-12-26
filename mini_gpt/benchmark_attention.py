"""Compare query-only tiling and online grouped causal attention on a fresh stream."""

import argparse
import json
import math
from time import perf_counter

import hemera as hm
from hemera._grouped_attention import GroupedAttention
from hemera.streams import _multiply


class _Audit(hm.Stream):
    """Reject any single slot big enough for even one full FP32 score matrix."""

    def __init__(self, device, length):
        super().__init__(device, webgpu_batch_size=16)
        self.full = length * length * 4
        self.largest = self.score_bytes = self.products = 0

    def _new(self, shape, dtype):
        size = math.prod(shape) * dtype.itemsize
        if size >= self.full:
            raise AssertionError(f"Unexpected full-matrix-sized allocation {shape}")
        self.largest = max(self.largest, size)
        return super()._new(shape, dtype)

    def _submit(self, lane, work, args, *, reads=(), write=None):
        # QK^T and dO V^T are the only right-transposed products in this block.
        if work is _multiply and args[3] == 2:
            assert write is not None
            self.score_bytes = max(self.score_bytes, write.nbytes)
            self.products += 1
        return super()._submit(lane, work, args, reads=reads, write=write)


def _run(device, length, mode, inputs):
    cfg = hm.nn.DecoderConfig(context_length=length, heads=2, kv_heads=1, width=16, attention=mode)
    with _Audit(device, length) as s:
        plan = GroupedAttention(s, cfg, 1, length, 32)
        q, k, v = (s.parameter(t) for t in inputs[:3])
        seed = s.upload(inputs[3])
        s.synchronize()
        before = s.stats
        s.reset_peak_memory_stats()
        start = perf_counter()
        y = plan(q, k, v)
        s.synchronize()
        forward = s.stats
        y.backward(seed)
        s.synchronize()
        elapsed = perf_counter() - start
        end = s.stats
        if end.upload_bytes != before.upload_bytes or end.download_bytes:
            raise AssertionError("Attention transferred data during the measured region")
        cols = min(length, 128) if mode == "online" else length
        if not 0 < s.score_bytes <= 2 * 32 * cols * 4:
            raise AssertionError("Score dispatch exceeded the expected tile size")
        report = dict(
            peak_live_bytes=end.peak_live_bytes, peak_forward_bytes=forward.peak_live_bytes,
            retained_bytes=forward.live_bytes, baseline_bytes=before.live_bytes,
            largest_slot_bytes=s.largest, largest_score_bytes=s.score_bytes,
            score_products=s.products, elapsed_seconds=elapsed,
            submissions=end.submitted - before.submitted, transfer_bytes=0,
        )
        assert q.grad is not None and k.grad is not None and v.grad is not None
        return report, [x.cpu()._read() for x in (y, q.grad, k.grad, v.grad)]


def compare(device, length):
    if type(length) is not int or length < 128:
        raise ValueError("Use at least 128 tokens for the allocation audit")
    hm.manual_seed(58)
    inputs = [hm.randn(1, length, width) for width in (16, 8, 8, 16)]
    tiled, baseline = _run(device, length, "streaming", inputs)
    online, actual = _run(device, length, "online", inputs)
    errors = {}
    for field, got, expected in zip(("output", "dq", "dk", "dv"), actual, baseline, strict=True):
        if not all(map(math.isfinite, got)) or not all(map(math.isfinite, expected)):
            raise AssertionError(f"Nonfinite {field}")
        errors[field] = max(abs(x-y) for x, y in zip(got, expected, strict=True))
        if errors[field] > 5e-5:
            raise AssertionError(f"{field} differs by {errors[field]}")
    return dict(tokens=length, full_score_bytes=2 * length * length * 4, max_abs_error=errors,
                streaming=tiled, online=online)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    args = p.parse_args(argv)
    rows = [compare(args.device, n) for n in args.lengths]
    print(json.dumps(dict(version=hm.__version__, device=args.device, batch=1, heads=2, kv_heads=1,
                          width=16, tile_rows=32, seed=58, results=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
