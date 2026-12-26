"""Memory plans, packed paged state, placement, rolling attention and rollback."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera._memory import pages_for, size_bytes
from mini_gpt import pretrained
from tests.test_gguf import binary, fixture
from tests.test_pretrained import fixture as safetensors


class MemoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "fixture.gguf"
        self.path.write_bytes(binary(*fixture(True, **{"qwen3.context_length": 256})))

    def close_rows(self, a, b, tol=1e-5):
        self.assertEqual(a.shape, b.shape)
        self.assertLess(max(abs(x - y) for x, y in zip(a._read(), b._read(), strict=True)), tol)

    def test_plan_before_payloads_and_cli(self):
        options = dict(kv_dtype="int4", reserve_tokens=32, partitions=3)
        with (
            patch("hemera.parallel._Rank", side_effect=AssertionError("unexpected snapshot")),
            patch("hemera.parallel._read", side_effect=AssertionError("unexpected read")),
        ):
            estimate = hm.plan_pretrained(self.path, **options)
            with self.assertRaises(BufferError):
                hm.from_gguf(self.path, memory_budget=128, **options)
            out = io.StringIO()
            with redirect_stdout(out):
                pretrained.main(
                    [
                        str(self.path),
                        "--plan-only",
                        "--partitions",
                        "3",
                        "--kv-dtype",
                        "int4",
                        "--reserve-tokens",
                        "32",
                    ]
                )
            self.assertEqual(json.loads(out.getvalue()), estimate.summary())
        with hm.from_pretrained(self.path, **options) as model, model.cache(num_pages=2) as cache:
            self.assertEqual(model.weight_bytes, estimate.weight_bytes)
            self.assertEqual(cache.nbytes, estimate.kv_bytes)
            self.assertEqual(cache.nbytes, 32 * 2 * 4 * 12)
            self.assertEqual(model.memory_summary()["active_kv_bytes"], cache.nbytes)

    def test_cache_budget_tracks_live_caches_and_release(self):
        options = dict(kv_dtype="int8", reserve_tokens=16)
        plan = hm.plan_pretrained(self.path, **options)
        with hm.from_gguf(self.path, memory_budget=plan.weight_bytes + plan.kv_bytes, **options) as model:
            with model.cache() as cache:
                self.assertEqual(cache.num_pages, 1)
                with self.assertRaises(BufferError):
                    model.cache(num_pages=1)
            cache.close()
            self.assertEqual(model.memory_summary()["active_kv_bytes"], 0)
            with self.assertRaises(BufferError):
                model.cache(num_pages=1, kv_dtype="float32")
            import gc

            transient = model.cache(num_pages=1)
            del transient
            gc.collect()
            self.assertEqual(model.memory_summary()["active_kv_bytes"], 0)
            with model.cache(num_pages=1) as again:
                again.append({0: [1]})

    def test_validation(self):
        for v in (0, -1, True, 1.2, "-2GB", "4Gi", "0B", "9kb/s"):
            with self.subTest(v=v), self.assertRaises(ValueError):
                size_bytes(v)
        self.assertEqual(size_bytes("2 GB"), 2000000000)
        self.assertEqual(size_bytes("2MiB"), 2 << 20)
        for opts in (
            dict(offload=-1),
            dict(offload=True),
            dict(offload=2),
            dict(sliding_window=0),
            dict(sliding_window=257),
            dict(sliding_window=True),
            dict(kv_dtype="uint8"),
            dict(reserve_tokens=0),
            dict(staging_bytes=0),
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                hm.plan_pretrained(self.path, **opts)

    def test_safetensors_estimate_matches_storage(self):
        safetensors(self.root, split=True, tied=False, precision=hm.bfloat16)
        for fmt in ("float32", "int4", "int8"):
            opts = dict(dtype=fmt, block_size=7, partitions=2)
            plan = hm.plan_pretrained(self.root, **opts)
            with hm.from_pretrained(self.root, **opts) as model:
                self.assertEqual(model.weight_bytes, plan.weight_bytes)
                self.assertEqual(model.device_bytes, plan.device_weight_bytes)

    def test_window_matches_independent_one_layer_reference(self):
        # The first layer has no hidden input from previous decoder layers.
        # Relative RoPE makes its last row equal to a fresh W-token prefix.
        ids = list(range(43))
        for w in (1, 5, 9, 16):
            with (
                hm.from_gguf(self.path, sliding_window=w) as model,
                hm.from_gguf(self.path) as ref,
                model.cache(page_size=4) as cache,
            ):
                self.assertEqual(cache.num_pages, pages_for(256, 4, w))
                for pos in range(0, len(ids), 7):
                    row = cache.append({0: ids[pos : pos + 7]})
                    end = min(pos + 7, len(ids))
                    self.assertEqual(cache.length(0), end)
                    self.close_rows(row, ref.logits(ids[max(0, end - w) : end]), 3e-5)
                    self.assertLessEqual(len(cache._live[0].ids), w + 2)

    def test_stream_and_continuous_batch(self):
        with hm.from_gguf(self.path, kv_dtype="int8", sliding_window=7) as m:
            ids = list(range(48))
            self.assertEqual(list(m.stream(ids, 4)), m.generate(ids, 4)[len(ids) :])
            self.assertEqual("".join(m.stream("hello", 5)), m.generate("hello", 5))
            self.assertEqual(m.memory_summary()["active_kv_bytes"], 0)
            self.assertEqual(
                m.generate_batch([ids, ids[:32]], 4, page_size=3),
                [m.generate(prompt, 4) for prompt in (ids, ids[:32])],
            )
            self.assertEqual(list(m.stream(ids, 0)), [])

    def test_packed_chunk_invariance(self):
        hm.manual_seed(462)
        source = hm.nn.CausalLM(
            hm.nn.DecoderConfig(
                width=80, heads=4, kv_heads=2, hidden=87, layers=2, context_length=160, vocab_size=111
            )
        ).eval()
        for dtype in ("int4", "int8"):
            with (
                hm.tensor_parallel(source, hm.DeviceMesh.cpu(2), kv_dtype=dtype, sliding_window=17) as model,
                model.cache(page_size=5) as short,
                model.cache(page_size=4, num_pages=32) as long,
            ):
                ids = list(range(77))
                a = short.append({0: ids})
                b = long.append({0: ids})
                self.close_rows(a, b)
                self.assertEqual(
                    short.nbytes, short.num_pages * 5 * 2 * 2 * 2 * (20 if dtype == "int4" else 24)
                )
                self.assertEqual(short.length(0), 77)

    def test_evicted_pages_roll_back(self):
        for device in ("cpu", "webgpu"):
            if device == "webgpu" and device not in hm.available_backends():
                continue
            with (
                hm.from_gguf(self.path, device=device, kv_dtype="int4", sliding_window=6) as m,
                m.cache(page_size=3) as c,
                m.cache(page_size=3) as ref,
            ):
                for cache in (c, ref):
                    cache.append({0: list(range(9))})
                table = c.page_table(0)
                original = c._mesh.forward
                count = 0

                def interrupt(plan, greedy):
                    nonlocal count
                    count += 1
                    row = original(plan, greedy)
                    if count == 3:
                        raise RuntimeError("interrupted")
                    return row

                with (
                    patch.object(c._mesh, "forward", interrupt),
                    self.assertRaisesRegex(RuntimeError, "interrupted"),
                ):
                    c.append({0: list(range(35))})
                self.assertEqual(c.length(0), 9)
                self.assertEqual(c.page_table(0), table)
                self.close_rows(c.append({0: [11]}), ref.append({0: [11]}))


@unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
class PlacementTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "model.gguf"
        self.path.write_bytes(binary(*fixture(True)))

    def test_mapped_chunks_and_limits(self):
        safetensors(self.root, tied=False, precision=hm.float16)
        for path in (self.root, self.path):
            with (
                hm.from_pretrained(path) as cpu,
                hm.from_pretrained(path, device="auto", staging_bytes=1024) as gpu,
            ):
                summary = gpu.memory_summary()
                self.assertGreater(summary["largest_mapped_upload"], 0)
                self.assertLessEqual(summary["largest_mapped_upload"], 1024)
                self.assertEqual(summary["device_weight_bytes"], gpu.device_bytes)
                a, b = cpu.logits([2, 6, 63, 10]), gpu.logits([2, 6, 63, 10])
                self.assertLess(max(abs(x - y) for x, y in zip(a._read(), b._read(), strict=True)), 2e-5)
            with self.assertRaises(BufferError):
                hm.from_pretrained(path, device="webgpu", staging_bytes=2)

    def test_automatic_layer_placement(self):
        hm.manual_seed(461)
        src = hm.nn.CausalLM(
            hm.nn.DecoderConfig(
                width=80,
                heads=4,
                kv_heads=2,
                hidden=131,
                layers=3,
                context_length=145,
                vocab_size=127,
                tie_embeddings=False,
            )
        ).eval()
        gpu = hm.DeviceMesh(["webgpu"])
        for dtype in ("int4", "int8", "float32"):
            opts = dict(kv_dtype=dtype, sliding_window=17, reserve_tokens=48)
            with hm.tensor_parallel(src, gpu, offload=1, **opts) as fixed:
                budget = fixed.device_bytes + fixed.memory.device_kv_bytes
            with (
                hm.tensor_parallel(src, gpu, memory_budget=budget, offload="auto", **opts) as mixed,
                hm.tensor_parallel(src, hm.DeviceMesh.cpu(1), **opts) as cpu,
            ):
                self.assertEqual(mixed.memory.cpu_layers, 1)
                self.assertEqual(mixed.memory.device_weight_bytes, mixed.device_bytes)
                with (
                    mixed.cache(page_size=6, max_sequences=2, share_prefix=True) as c,
                    cpu.cache(page_size=6, max_sequences=2, share_prefix=True) as ref,
                ):
                    self.assertEqual(c.nbytes, mixed.memory.kv_bytes)
                    for cache in (c, ref):
                        cache.append({0: list(range(60))})
                        cache.fork(0, 1)
                    for req in ({0: [1], 1: [3]}, {0: list(range(26))}, {0: [1], 1: [2, 3, 4]}):
                        a, b = c.append(req), ref.append(req)
                        self.assertLess(
                            max(abs(x - y) for x, y in zip(a._read(), b._read(), strict=True)), 5e-5
                        )
            with hm.tensor_parallel(src, gpu, memory_budget=1, offload="auto", **opts) as host:
                self.assertEqual(host.device_bytes, 0)
                self.assertEqual(host.memory.gpu_layers, 0)
                self.assertEqual(host.generate([1], 2), mixed_ids(src, dtype))

    def test_resident_quantized_window_and_reuse(self):
        hm.manual_seed(461)
        src = hm.nn.CausalLM(
            hm.nn.DecoderConfig(
                width=80,
                heads=4,
                kv_heads=2,
                hidden=131,
                layers=3,
                context_length=256,
                vocab_size=127,
                tie_embeddings=False,
            )
        ).eval()
        for dtype in ("int4", "int8"):
            opts = dict(kv_dtype=dtype, sliding_window=117, partitions=2)
            with (
                hm.tensor_parallel(src, hm.DeviceMesh(["webgpu"]), **opts) as gpu,
                hm.tensor_parallel(src, hm.DeviceMesh.cpu(1), **opts) as cpu,
                gpu.cache(page_size=8) as c,
                cpu.cache(page_size=8) as ref,
            ):
                for ids in ([1], list(range(44)), [21], list(range(47)), [21], [87], [6] * 43):
                    a, b = c.append({0: ids}), ref.append({0: ids})
                    self.assertLess(max(abs(x - y) for x, y in zip(a._read(), b._read(), strict=True)), 0.03)
                self.assertGreater(c.execution_stats["scratch_reuses"], 0)
                self.assertEqual(c.transfers["partial_bytes"], 0)
                decoder = c._mesh.decoder
                c.close()
                self.assertFalse(decoder.scratch)


def mixed_ids(src, dtype):
    with hm.tensor_parallel(src, hm.DeviceMesh.cpu(1), kv_dtype=dtype, sliding_window=17) as model:
        return model.generate([1], 2)
