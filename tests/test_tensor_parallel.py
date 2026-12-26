"""Tensor sharding, shape checks, cache transactions and GPU transfers."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm


def gpu_devices():
    return [d for d in ("metal", "webgpu") if d in hm.available_backends()]


class TensorParallel(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(81)
        self.cfg = hm.nn.DecoderConfig(
            width=16, hidden=25, heads=4, kv_heads=2, layers=2, context_length=16, vocab_size=31
        )
        self.model = hm.nn.CausalLM(self.cfg).eval()

    def compare(self, a, b, tol=3e-5):
        self.assertEqual(a.shape, b.shape)
        self.assertLess(max(abs(x - y) for x, y in zip(a._read(), b._read(), strict=True)), tol)

    def test_scatter_gather_and_both_linear_axes(self):
        w = hm.randn((7, 5))
        x = hm.randn((3, 5))
        for dev in ["cpu", *gpu_devices()]:
            mesh = hm.DeviceMesh(["cpu", dev])
            for axis in (0, -1):
                with self.subTest(dev=dev, axis=axis), mesh.shard(w, axis) as sharded:
                    self.compare(sharded.gather(), w)
                    self.compare(sharded.linear(x), x @ w.transpose(0, 1))
                with self.assertRaises(RuntimeError):
                    sharded.gather()
        with self.assertRaises(ValueError):
            hm.DeviceMesh.cpu(2).all_reduce([x, w])
        with self.assertRaises(ValueError):
            hm.DeviceMesh.cpu(0)
        with self.assertRaises(ValueError):
            hm.DeviceMesh(["metal", "metal"])
        with self.assertRaises(ValueError):
            hm.tensor_parallel(self.model, hm.DeviceMesh.cpu(3))
        with self.assertRaises(ValueError):
            hm.DeviceMesh.cpu(2).shard(w, 2)

    def test_ragged_branches_and_non_aligned_quantization(self):
        for fmt in (None, "int4", "int8"):
            model = hm.nn.QuantizedLM(self.model, fmt, block_size=3) if fmt else self.model
            with (
                hm.tensor_parallel(model, hm.DeviceMesh.cpu(2)) as net,
                net.cache(max_sequences=3, page_size=4, share_prefix=True) as c,
                hm.PagedKVCache(model, max_sequences=3, page_size=4) as ref,
            ):
                self.assertEqual(c.nbytes, ref.nbytes)
                self.assertEqual([p.kv_heads for p in net.partitions], [1, 1])
                for chunks in [
                    {1: [1, 2, 3], 0: [1, 2, 3]},
                    {0: [6], 1: [7], 2: [1, 2, 3]},
                    {1: [1, 2, 3], 0: [9, 1]},
                ]:
                    self.compare(c.append(chunks), ref.append(chunks))
                self.assertGreaterEqual(c.prefix_stats["copied_pages"], 1)
                self.assertEqual(c.execution_stats["all_reduces"], 12)
                self.assertEqual(c.execution_stats["vocab_gathers"], 3)
                self.assertGreater(c.transfers["collective_bytes"], 0)
                self.assertEqual(c.transfers["partial_bytes"], 0)
                self.assertEqual(net.generate([3, 2, 1], 5), model.generate([3, 2, 1], 5))

    def test_untied_and_uneven_rank_widths(self):
        cfg = replace(self.cfg, heads=6, kv_heads=3, width=24, hidden=42, tie_embeddings=False)
        model = hm.nn.CausalLM(cfg).eval()
        ids = [5, 2, 6]
        with hm.no_grad():
            expected = model(hm.tensor([ids], dtype=hm.int32))._read()[-31:]
        with hm.tensor_parallel(model, hm.DeviceMesh.cpu(2)) as tp:
            self.assertEqual([p.kv_heads for p in tp.partitions], [1, 2])
            self.compare(tp.logits(ids), hm.tensor([list(expected)]))

    def test_failure_before_commit_and_release(self):
        with (
            hm.tensor_parallel(self.model, hm.DeviceMesh.cpu(2)) as model,
            model.cache(page_size=2, max_sequences=2, share_prefix=True) as c,
        ):
            c.append({0: [5, 2, 1]})
            c.fork(0, 1)
            original = c.page_refcounts
            with patch.object(c._mesh.ranks[1], "output", side_effect=RuntimeError("rank failed")):
                with self.assertRaisesRegex(RuntimeError, "rank failed"):
                    c.append({0: [2], 1: [3]})
            self.assertEqual(c.page_refcounts, original)
            self.assertEqual(c.length(0), 3)
            self.compare(c.append({1: [8]}), model.logits([5, 2, 1, 8]))
            c.release(1)
            c.release(0)
            self.assertEqual(c.free_pages, c.num_pages)
        with self.assertRaises(RuntimeError):
            model.logits([1])

    def test_profiling_and_cancellation(self):
        with (
            hm.tensor_parallel(self.model, hm.DeviceMesh.cpu(2)) as net,
            hm.ContinuousBatcher(net, max_batch_tokens=3, max_batch_size=2) as b,
            hm.profiler.profile() as prof,
        ):
            first = b.submit([5, 3, 1, 8], 3)
            b.submit([1, 2, 4], 2)
            self.assertFalse(b.step())
            self.assertTrue(b.cancel(first))
            while b:
                b.step()
            self.assertEqual(b.stats.used_pages, 0)
        with TemporaryDirectory() as tmp:
            prof.save(tmp)
            info = hm.profiler.merge(tmp, 1)["ranks"][0]["inference"]
            self.assertEqual(info["mesh_ranks"], 2)
            self.assertEqual(info["all_reduces"], b.cache.execution_stats["all_reduces"])
            self.assertEqual(info["collective_bytes"], b.cache.transfers["collective_bytes"])
            self.assertIn("Tensor parallelism", (Path(tmp) / "report.html").read_text())

    @unittest.skipUnless(gpu_devices(), "GPU required")
    def test_gpu_and_mixed_ranks_with_cow(self):
        for dev in gpu_devices():
            for fmt in (None, "int4", "int8"):
                model = hm.nn.QuantizedLM(self.model, fmt, block_size=3) if fmt else self.model
                for placement in ([dev], ["cpu", dev]):
                    half = len(placement) == 1
                    with (
                        self.subTest(placement=placement, fmt=fmt),
                        hm.tensor_parallel(
                            model, hm.DeviceMesh(placement), kv_dtype="float16" if half else "float32"
                        ) as tp,
                        tp.cache(max_sequences=2, share_prefix=True, page_size=4) as c,
                        hm.PagedKVCache(model, max_sequences=2) as ref,
                    ):
                        for chunks in [{0: [1, 2, 3], 1: [1, 2, 3]}, {0: [3], 1: [4]}, {0: [2], 1: [1]}]:
                            self.compare(c.append(chunks), ref.append(chunks), 0.001 if half else 3e-5)
                        if placement == ["webgpu"]:
                            self.assertEqual(c.transfers["partial_bytes"], 0)
                            self.assertEqual(c.execution_stats["submissions"], 3)
                        else:
                            self.assertGreater(c.transfers["partial_bytes"], 0)
                        self.assertGreater(c.transfers["model_upload_bytes"], 0)
                        self.assertGreater(c.execution_stats["plan_hits"], 0)

    def test_two_real_webgpu_devices(self):
        if len(hm.webgpu.adapters()) < 2:
            self.skipTest("Requires two WebGPU adapters")
        with hm.tensor_parallel(self.model, hm.DeviceMesh(["webgpu:0", "webgpu:1"])) as net:
            self.assertEqual(net.generate([3, 4], 5), self.model.generate([3, 4], 5))

    def test_group_crossing_a_shard_boundary_keeps_original_codes(self):
        for fmt in ("int4", "int8"):
            for block in (3, 64):
                packed = hm.nn.QuantizedLM(self.model, fmt, block_size=block)
                with (
                    hm.tensor_parallel(self.model, hm.DeviceMesh.cpu(2), dtype=fmt, block_size=block) as net,
                    hm.PagedKVCache(packed) as ref,
                ):
                    self.compare(net.logits([3, 1, 2]), ref.append({0: [3, 1, 2]}))
