"""Whole-model WebGPU execution, transfer boundaries and transactional KV pages."""

from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import _native
from hemera._web_gguf import shader
from hemera.webgpu import GPUTensor
from tests.test_gguf import binary, fixture
from tests.test_pretrained import fixture as safetensors


class VocabularyShaders(unittest.TestCase):
    def test_global_vocabulary_bounds(self):
        for gather in (True, False):
            for start, rows in ((-1, 2), (1, 0), (2, 4)):
                with self.assertRaises(ValueError):
                    shader(2, 0, rows, 32, gather, start, 5)


@unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
class ResidentMesh(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gguf = self.root / "model.gguf"
        self.gguf.write_bytes(binary(*fixture(True, **{"qwen3.attention.layer_norm_rms_epsilon": 1e-4})))

    def compare(self, a, b, tol=4e-5):
        self.assertEqual(a.shape, b.shape)
        self.assertLess(max(abs(x - y) for x, y in zip(a._read(), b._read(), strict=True)), tol)

    def test_chunked_vocabulary_and_ragged_history(self):
        # Keep all projections in one rank but force three vocabulary buffers.
        opts = dict(page_size=4, num_pages=32, max_sequences=3, share_prefix=True)
        with (
            hm.from_gguf(self.gguf) as cpu,
            patch("hemera.parallel._LIMIT", 103 * 64),
            hm.from_gguf(self.gguf, device="webgpu") as gpu,
            cpu.cache(**opts) as ref,
            gpu.cache(**opts) as cache,
        ):
            self.assertEqual(len(gpu._ranks[0].vocab), 3)
            prefix = [0, 102, 103, 205, 206, 259] * 6 + [2]
            batches = [
                {1: prefix, 0: [257, 3]},
                {0: [259], 2: prefix, 1: [103]},
                {2: [206], 1: [7], 0: [5, 8]},
            ]
            for step, batch in enumerate(batches, start=1):
                expected = ref.append(batch)
                with patch.object(_native, "mesh_norm", side_effect=AssertionError("host RMSNorm")):
                    self.compare(cache.append(batch), expected)
                self.assertEqual(cache.execution_stats["submissions"], step)
            self.assertGreater(cache.prefix_stats["reused_tokens"], 0)
            self.assertEqual(cache.transfers["partial_bytes"], 0)
            self.assertEqual(cache.transfers["logit_bytes"], 8 * 260 * 4)
            self.assertEqual(cache.transfers["token_id_bytes"], 0)

    def test_fork_split_prefill_and_failed_readback(self):
        opts = dict(page_size=8, num_pages=4, max_sequences=2, share_prefix=True)
        with (
            hm.from_gguf(self.gguf) as cpu,
            hm.from_gguf(self.gguf, device="webgpu", kv_dtype="float16") as gpu,
            gpu.cache(**opts) as cache,
            cpu.cache(**opts) as ref,
        ):
            prompt = {0: list(range(15))}
            with patch("hemera._gpu_pages._MAX_MASK_ENTRIES", 60):
                self.compare(cache.append(prompt), ref.append(prompt), 0.001)
            self.assertEqual(cache.execution_stats["submissions"], 4)
            cache.fork(0, 1)
            ref.fork(0, 1)
            before = cache.page_refcounts
            chunks = {1: [259], 0: [17]}
            with patch.object(GPUTensor, "cpu", side_effect=RuntimeError("read failed")):
                with self.assertRaisesRegex(RuntimeError, "read failed"):
                    cache.append(chunks)
            self.assertEqual(before, cache.page_refcounts)
            self.assertEqual(cache.length(1), 15)
            self.compare(cache.append(chunks), ref.append(chunks), 0.001)
            self.assertEqual(cache.prefix_stats["copied_pages"], 1)

    def test_greedy_and_sampling_transfer_boundary(self):
        prompt = [258, 103, 2]
        reads = []
        original = GPUTensor.cpu

        def observe(buf):
            reads.append(buf.shape)
            return original(buf)

        with (
            hm.from_gguf(self.gguf) as cpu,
            hm.from_gguf(self.gguf, device="webgpu") as gpu,
            hm.ContinuousBatcher(gpu, max_batch_size=2) as batcher,
            patch.object(GPUTensor, "cpu", observe),
            hm.profiler.profile() as trace,
        ):
            expected = cpu.generate(prompt, 3)[len(prompt):]
            for _ in range(2):
                batcher.submit(prompt, 3)
            actual = [[], []]
            while batcher:
                for event in batcher.step():
                    actual[event.request_id].append(event.token_id)
            self.assertEqual(actual, [expected, expected])
            self.assertEqual(reads, [(1, 1)] * len(expected))
            self.assertEqual(batcher.cache.transfers["token_id_bytes"], 4 * len(expected))
            self.assertEqual(batcher.cache.transfers["logit_bytes"], 0)
            batcher.submit(prompt, 1)
            batcher.submit(prompt, 1, temperature=0.7, seed=8)
            events = batcher.step()
            self.assertEqual(events[0].token_id, expected[0])
            self.assertEqual(events[1].token_id, cpu.generate(prompt, 1, temperature=0.7, seed=8)[-1])
            self.assertEqual(reads[-1], (1, 260))
            self.assertEqual(batcher.cache.transfers["logit_bytes"], 260 * 4)
        profile = trace.summary()["inference"]
        self.assertEqual(profile["submissions"], len(expected) + 1)
        self.assertEqual(profile["token_id_bytes"], 4 * len(expected))

    def test_dense_shards_and_private_caches(self):
        safetensors(self.root, split=True, tied=False)
        with (
            hm.from_pretrained(self.root) as cpu,
            patch("hemera.parallel._LIMIT", 16 * 97),
            hm.from_pretrained(self.root, device="webgpu") as gpu,
            gpu.cache() as left,
            gpu.cache() as right,
        ):
            self.assertEqual(len(gpu._ranks[0].vocab), 3)
            for cache, ids in ((left, [96, 97]), (right, [257, 194])):
                self.compare(cache.append({0: ids}), cpu.logits(ids))
            left.close()
            self.compare(right.append({0: [258]}), cpu.logits([257, 194, 258]))
            self.assertEqual(right.transfers["partial_bytes"], 0)
            self.assertEqual(right.execution_stats["submissions"], 2)
            gpu.close()
            with self.assertRaisesRegex(RuntimeError, "Closed parallel model"):
                right.append({0: [3]})

    def test_greedy_ties_and_nonfinite_rollback(self):
        safetensors(self.root, tied=False)
        with hm.from_pretrained(self.root, device="webgpu") as gpu, gpu.cache() as cache:
            head = gpu._ranks[0].vocab[0][3]
            weights = array("f", [0.0]) * head.numel()
            weights[-1] = float("nan")
            head._overwrite(weights)
            for greedy in (True, False):
                with self.assertRaisesRegex(ValueError, "Nonfinite"):
                    cache._append({0: [1]}, greedy)
                self.assertEqual(cache.length(0), 0)
            weights[-1] = 0.0
            head._overwrite(weights)
            self.assertEqual(cache._append({0: [1]}, True).tolist(), [[0.0]])
