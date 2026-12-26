"""Local projection reductions, compact causal metadata and parallel KV scans."""

from array import array
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import _native
from hemera._gguf_gpu import VocabPlan, packed_projection
from hemera._prefix import PagePlan
from hemera.tensor import _leaf
from hemera.webgpu import GPUTensor
from tests.gguf_blocks import _FIELDS
from tests.test_gguf import binary, fixture
from tests.test_gguf_gpu import payload


class PartitionCounts(unittest.TestCase):
    def test_requested_count_and_limits(self):
        cfg = hm.nn.DecoderConfig(width=32, heads=4, kv_heads=4, hidden=65, vocab_size=101, layers=1)
        model = hm.nn.CausalLM(cfg).eval()
        mesh = hm.DeviceMesh.cpu(2)
        for count in (0, 1, True, 2.5, 5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                hm.tensor_parallel(model, mesh, partitions=count)
        with patch("hemera.parallel._LIMIT", 32 * 33):
            with self.assertRaisesRegex(ValueError, "too small"):
                hm.tensor_parallel(model, hm.DeviceMesh.cpu(1), partitions=1)
            with hm.tensor_parallel(model, mesh) as net:
                self.assertEqual(len(net.partitions), 2)
        with hm.tensor_parallel(model, mesh, partitions=3) as net:
            self.assertEqual([p.kv_heads for p in net.partitions], [1, 1, 2])
            self.assertEqual(net.generate([1, 3], 2), model.generate([1, 3], 2))

    def test_compact_indices_cut_off_future_pages(self):
        plan = PagePlan({}, [(0, list(range(31)))], 4, 8, True)
        for tile, keep in plan.split(31 * 7):
            pos, writes, ends, pages, visible = tile.indices(compact=True)
            self.assertIsNone(visible)
            self.assertEqual(len(pages), (pos[-1] + 4) // 4)
            self.assertEqual(keep, pos[-1] == 30)
            self.assertEqual((pos, writes, ends), tile.indices()[:3])


@unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
class LocalPartitions(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "model.gguf"
        self.path.write_bytes(binary(*fixture(True, **{"qwen3.context_length": 512})))

    def close_rows(self, a, b, tol=5e-5):
        self.assertEqual(a.shape, b.shape)
        self.assertLess(max(abs(x-y) for x, y in zip(a._read(), b._read(), strict=True)), tol)

    def test_automatic_partition_and_metadata(self):
        # Force an automatic split at a small matrix limit without changing
        # the model, page table size or the underlying native buffer limit.
        ids = [i % 260 for i in range(193)]
        with (
            hm.from_gguf(self.path) as cpu,
            patch("hemera.parallel._LIMIT", 4096),
            hm.from_gguf(self.path, device="webgpu") as gpu,
            gpu.cache(page_size=16, num_pages=16, max_sequences=1) as cache,
        ):
            self.assertEqual(len(gpu.partitions), 2)
            self.assertEqual(gpu.device_bytes, gpu.weight_bytes)
            want = cpu.logits(ids)
            with patch.object(_native, "mesh_norm", side_effect=AssertionError("host normalization")):
                self.close_rows(cache.append({0: ids}), want)
            before = cache.transfers["input_bytes"]
            self.close_rows(cache.append({0: [98]}), cpu.logits(ids + [98]))
            self.assertEqual(cache.transfers["input_bytes"] - before, (4 + 3 + 1 + 13) * 4)
            self.assertEqual(cache.transfers["partial_bytes"], 0)
            self.assertEqual(cache.execution_stats["submissions"], 2)
            self.assertEqual(cache.execution_stats["all_reduces"], 0)
            self.assertEqual(cache.execution_stats["device_reductions"], 4)

    def test_uneven_strides_fork_and_masked_attention(self):
        ids = [(i * 7) % 260 for i in range(211)]
        options = dict(num_pages=80, page_size=8, max_sequences=3, share_prefix=True)
        for half in (False, True):
            with (
                self.subTest(half=half),
                hm.from_gguf(self.path) as cpu,
                hm.from_pretrained(self.path, device="webgpu", partitions=3,
                                   kv_dtype="float16" if half else "float32") as gpu,
                cpu.cache(**options) as ref,
                gpu.cache(**options) as cache,
            ):
                self.assertEqual([p.kv for p in gpu.partitions], [16, 16, 32])
                for c in (cache, ref):
                    c.append({0: ids})
                    c.fork(0, 1)
                # Empty attention sections must have zero mass. Short and
                # long histories share a dispatch but cannot see each other.
                for chunks in ({1: [3], 0: [42], 2: [45]}, {2: [11], 1: [9]}, {0: [37, 90]}):
                    self.close_rows(cache.append(chunks), ref.append(chunks), 0.001 if half else 5e-5)
                self.assertEqual(cache.prefix_stats["copied_pages"], 1)
                self.assertEqual(cache.execution_stats["submissions"], 4)
                self.assertEqual(cache.execution_stats["device_reductions"], 16)
                self.assertEqual(cache.transfers["partial_bytes"], 0)
                self.assertEqual(cache.transfers["collective_bytes"], 0)

    def test_split_prompt_only_reads_last_tile(self):
        prompt = list(range(49))
        with (
            hm.from_gguf(self.path) as cpu,
            hm.from_gguf(self.path, device="webgpu", partitions=3) as gpu,
            gpu.cache(page_size=8, num_pages=8, max_sequences=1) as cache,
            patch("hemera._gpu_pages._MAX_MASK_ENTRIES", 49 * 19),
        ):
            self.close_rows(cache.append({0: prompt}), cpu.logits(prompt))
            self.assertEqual(cache.execution_stats["submissions"], 3)
            self.assertEqual(cache.transfers["logit_bytes"], 260 * 4)
            cache.release(0)
            with patch.object(GPUTensor, "cpu", side_effect=RuntimeError("failed read")) as read:
                with self.assertRaisesRegex(RuntimeError, "failed read"):
                    cache.append({0: prompt})
                self.assertEqual(read.call_count, 1)
            self.assertEqual(cache.length(0), 0)
            self.close_rows(cache.append({0: prompt[::-1]}), cpu.logits(prompt[::-1]))

    def test_dense_and_quantized_projection_tiles(self):
        hm.manual_seed(80)
        cfg = hm.nn.DecoderConfig(width=48, heads=6, kv_heads=3, hidden=79, vocab_size=67,
                                  layers=2, context_length=128, tie_embeddings=False)
        model = hm.nn.CausalLM(cfg).eval()
        for fmt in ("float32", "int4", "int8"):
            opts = dict(dtype=fmt, block_size=7, partitions=2)
            with (
                self.subTest(format=fmt),
                hm.tensor_parallel(model, hm.DeviceMesh(["webgpu"]), **opts) as gpu,
                hm.tensor_parallel(model, hm.DeviceMesh.cpu(1), **opts) as cpu,
                gpu.cache() as cache,
                cpu.cache() as ref,
            ):
                for batch in ({0: list(range(33))}, {0: [60]}, {0: [66, 3]}):
                    self.close_rows(cache.append(batch), ref.append(batch))
                self.assertEqual(cache.execution_stats["device_reductions"], 12)
                self.assertEqual(cache.transfers["partial_bytes"], 0)

    def test_all_packed_formats_and_short_tail(self):
        def put(shape, data):
            return hm.upload(_leaf(shape, data), "webgpu")

        for kind in _FIELDS:
            p = payload(kind)
            ref = _native.gguf_rows(kind, p.skip, p.cols, p.codes, 5)
            proj = packed_projection(put, p, 5, p.codes)
            with self.subTest(kind=kind), closing(proj.weight):
                for n in (5, 9, 19):
                    data = array("f", ((i % 13 - 6) / 65536 for i in range(n * p.cols)))
                    with closing(VocabPlan(proj, n, False)) as product:
                        actual = product.execute(data)
                    for j, v in enumerate(actual):
                        start = (j // 5) * p.cols
                        row = (j % 5) * p.cols
                        expected = sum(data[start+i] * ref[row+i] for i in range(p.cols))
                        self.assertAlmostEqual(v, expected, delta=3e-6)

    def test_profiler_counts_local_reductions(self):
        with (
            hm.from_gguf(self.path, device="webgpu", partitions=2) as model,
            hm.ContinuousBatcher(model, max_batch_size=1, max_batch_tokens=256, num_pages=32) as batch,
            hm.profiler.profile() as trace,
        ):
            batch.submit(list(range(157)), 2)
            while batch:
                batch.step()
            info = trace.summary()["inference"]
            self.assertEqual(info["partitions"], 2)
            self.assertEqual(info["device_reductions"], batch.cache.execution_stats["device_reductions"])
            self.assertGreater(info["device_reductions"], 0)
            self.assertGreater(info["peak_attention_splits"], 1)
            self.assertEqual(info["logit_bytes"], 0)
            self.assertEqual(info["token_id_bytes"], 8)
