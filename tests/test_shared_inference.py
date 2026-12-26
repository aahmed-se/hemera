"""Shared KV pages, GPU projection storage and the device sampling boundary."""
from array import array
from collections import Counter
import random
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import _native, nn
from hemera.quantization import QuantizedWeight


def devices():
    return [name for name in ("metal", "webgpu") if name in hm.available_backends()]


class PrefixTests(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(39)
        cfg = nn.DecoderConfig(width=16, hidden=25, heads=4, kv_heads=2, layers=2,
                               vocab_size=31, context_length=16)
        self.model = nn.CausalLM(cfg).eval()

    def check(self, result, model, histories, tolerance=3e-5):
        with hm.no_grad():
            for row, tokens in zip(result.tolist(), histories, strict=True):
                expected = model(hm.tensor([tokens], dtype=hm.int32))._read()[-31:]
                self.assertLess(max(abs(a-b) for a,b in zip(row, expected, strict=True)), tolerance)

    def test_concurrent_duplicate_late_hit_and_branch(self):
        for device in ["cpu", *devices()]:
            with self.subTest(device=device), hm.PagedKVCache(self.model, page_size=4, num_pages=6,
                    max_sequences=4, share_prefix=True, device=device) as c:
                ids = [4,5,6,7,8,9]
                out = c.append({2:ids, 1:ids})
                self.check(out, self.model, [ids,ids])
                self.assertEqual(c.last_forwarded, 6)
                self.assertEqual(c.page_table(1), c.page_table(2))
                self.assertEqual(c.page_refcounts, (2,2,0,0,0,0))
                self.check(c.append({3:ids}), self.model, [ids])
                self.assertEqual(c.last_forwarded, 1)
                self.assertEqual(c.prefix_stats["reused_tokens"], 11)
                c.fork(3, 0)
                self.assertEqual(c.prefix_stats["saved_pages"], 6)
                self.check(c.append({1:[3,5], 2:[4], 3:[3,5]}), self.model, [ids+[3,5],ids+[4],ids+[3,5]])
                self.assertEqual(c.prefix_stats["copied_pages"], 1)
                self.assertEqual(c.page_table(1), c.page_table(3))
                self.assertNotEqual(c.page_table(1), c.page_table(2))
                c.release(3)
                self.check(c.append({0:[30], 2:[0]}), self.model, [ids+[30],ids+[4,0]])
                for slot in range(4):
                    c.release(slot)
                self.assertEqual(c.free_pages, 6)
                self.assertEqual(c.prefix_stats["saved_pages"], 0)
                self.check(c.append({0:ids}), self.model, [ids])
                self.assertEqual(c.last_forwarded, len(ids))

    def test_exhaustion_and_retry_are_atomic(self):
        with hm.PagedKVCache(self.model, page_size=4, num_pages=2, max_sequences=2, share_prefix=True) as c:
            ids = [1,2,3,4,5]
            c.append({0:ids})
            c.fork(0, 1)
            state = c.page_refcounts
            with self.assertRaises(BufferError):
                c.append({0:[0], 1:[1]})
            self.assertEqual(c.page_refcounts, state)
            self.assertEqual(c.length(0), len(ids))
            c.release(1)
            self.check(c.append({0:[1]}), self.model, [ids+[1]])
            with self.assertRaises(ValueError):
                c.fork(0, 0)
        with self.assertRaises(RuntimeError):
            c.fork(0, 1)
        with self.assertRaisesRegex(ValueError, "requires a GPU"):
            hm.PagedKVCache(self.model, device="cpu", kv_dtype="float16")
        with self.assertRaises(ValueError):
            hm.PagedKVCache(self.model, kv_dtype="bf16")

    def test_randomized_live_forks_and_release(self):
        rng = random.Random(7)
        with hm.PagedKVCache(self.model, max_sequences=5, page_size=3, share_prefix=True) as c:
            histories = {}
            for _ in range(100):
                for slot in list(histories):
                    if len(histories[slot]) > 12 or rng.random() < .15:
                        c.release(slot)
                        del histories[slot]
                free = sorted(set(range(5)) - histories.keys())
                if free and histories:
                    source = rng.choice(list(histories))
                    c.fork(source, free[0])
                    histories[free[0]] = histories[source][:]
                slots = rng.sample(range(5), rng.randint(1,4))
                chunks = {s:[rng.randrange(3) for _ in range(rng.randint(1,4))] for s in slots}
                for slot, tokens in chunks.items():
                    histories.setdefault(slot, []).extend(tokens)
                self.check(c.append(chunks), self.model, [histories[s] for s in slots])
                refs = Counter(p for s in histories for p in c.page_table(s))
                self.assertEqual(c.page_refcounts, tuple(refs[i] for i in range(c.num_pages)))
                self.assertEqual(c.used_units, len(refs))

    def test_corrupt_native_maps_rejected(self):
        with hm.PagedKVCache(self.model, page_size=4, num_pages=2) as c:
            for request in ([1,0,1,0,2], [1,0,1,0], [1,0,1,2,0], [1,16,1,0,0], [2,0,1,0,0]):
                with self.assertRaises(ValueError):
                    _native.paged_step(c.backend, c._layout, c._weights, c._codes, array("Q",request),
                                       array("Q",[0]), array("Q"), c._pool, 31)

    @unittest.skipUnless(devices(), "GPU required")
    def test_packed_projections_half_cache_and_reuse(self):
        for device in devices():
            for fmt in ("int4","int8"):
                model = nn.QuantizedLM(self.model, fmt, block_size=3)
                for dtype in ("float16","float32"):
                    tol = .001 if dtype == "float16" else 3e-5
                    ids = [7,1,2]
                    with self.subTest(device=device, fmt=fmt, dtype=dtype), \
                            patch.object(QuantizedWeight, "dequantize", side_effect=AssertionError("host unpack")), \
                            hm.PagedKVCache(model, page_size=4, max_sequences=2, share_prefix=True,
                                            kv_dtype=dtype, device=device) as c:
                        self.assertEqual(c.weight_bytes, model.storage_report()["base_bytes"])
                        self.assertEqual(c.nbytes, 32*2*2*8*(2 if dtype == "float16" else 4))
                        self.assertFalse(c._codes)
                        self.check(c.append({1:ids, 0:ids}), model, [ids,ids], tol)
                        self.assertEqual(c.transfers["logit_bytes"], 31*4)
                        self.check(c.append({1:[4,5], 0:[8,2]}), model, [ids+[4,5],ids+[8,2]], tol)
                        for slot in (0, 1):
                            c.release(slot)
                        self.check(c.append({0:ids, 1:ids}), model, [ids,ids], tol)
                        self.assertEqual(c.execution_stats["plan_builds"], 2)
                        self.assertEqual(c.execution_stats["plan_hits"], 1)
                        self.assertEqual(c.execution_stats["submissions"], 7 if device == "metal" else 3)

    @unittest.skipUnless(devices(), "GPU required")
    def test_greedy_and_mixed_sampling(self):
        model = nn.QuantizedLM(self.model, "int4", block_size=3)
        prompt = [7,1,2]
        for dev in devices():
            with hm.ContinuousBatcher(model, max_batch_size=2, device=dev) as b:
                for _ in range(2):
                    b.submit(prompt, 3)
                actual = [[],[]]
                while b:
                    for e in b.step():
                        actual[e.request_id].append(e.token_id)
                self.assertEqual(actual, [model.generate(prompt,3)[-3:]]*2)
                self.assertEqual(b.cache.transfers["token_id_bytes"], 12)
                self.assertEqual(b.cache.transfers["logit_bytes"], 0)
                b.submit(prompt, 1)
                b.submit(prompt, 1, temperature=.7, seed=99)
                events = b.step()
                self.assertEqual(events[0].token_id, actual[0][0])
                self.assertEqual(events[1].token_id, model.generate(prompt,1,temperature=.7,seed=99)[-1])
                self.assertEqual(b.cache.transfers["logit_bytes"], 31*4)

    @unittest.skipUnless(devices(), "GPU required")
    def test_split_prefill_and_failed_copy_retry(self):
        for dev in devices():
            with hm.PagedKVCache(self.model, max_sequences=2, page_size=4, device=dev, share_prefix=True) as c:
                ids = list(range(10))
                with patch("hemera._gpu_pages._MAX_MASK_ENTRIES", 32):
                    self.check(c.append({0:ids, 1:ids}), self.model, [ids,ids])
                self.assertGreater(c.execution_stats["plan_builds"], 1)
                before = c.page_refcounts
                with patch.object(type(c._gpu.embedding), "cpu", side_effect=RuntimeError("read failed")):
                    with self.assertRaisesRegex(RuntimeError, "read failed"):
                        c.append({0:[3], 1:[4]})
                self.assertEqual(c.page_refcounts, before)
                self.assertEqual(c.length(0), 10)
                self.check(c.append({0:[5],1:[1]}), self.model, [ids+[5],ids+[1]])
