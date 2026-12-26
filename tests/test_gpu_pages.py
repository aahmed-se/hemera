"""Decoder state, resident page lifetime, transfer boundary and numerical checks."""
from array import array
from dataclasses import replace
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import hemera as hm
from hemera import _native


def devices():
    return tuple(name for name in ("metal", "webgpu") if name in hm.available_backends())


def config():
    return hm.nn.DecoderConfig(width=16, hidden=25, heads=4, kv_heads=2, layers=2,
                               vocab_size=31, context_length=13)


class _Accumulator:
    """A fixed-size recurrent state for testing scheduling without a KV cache."""
    max_sequences = capacity = 2
    token_limit = 8
    vocab_size = 7
    nbytes = 16
    weight_bytes = 0
    device = hm.Device("cpu")
    transfers = {}

    def __init__(self):
        self.values = {}
        self.closed = False

    @property
    def used_units(self):
        return len(self.values)

    def reservation(self, prompt_length, steps):
        return 1

    def prepare(self, prompt):
        return prompt

    def chunk(self, slot, window, budget):
        # A recurrence consumes each input once. Only unprocessed IDs remain.
        tokens = window[:budget]
        del window[:budget]
        return hm.DecodeChunk(tokens, not window)

    def advance(self, window, token):
        return [token]

    def append(self, chunks):
        out = []
        for slot, ids in chunks.items():
            total = (self.values.get(slot, 0) + sum(ids)) % self.vocab_size
            self.values[slot] = total
            out.append([float(i == total) for i in range(self.vocab_size)])
        return hm.tensor(out)

    def release(self, slot):
        self.values.pop(slot, None)

    def close(self):
        self.closed = True


class StateTests(unittest.TestCase):
    def test_fixed_state_and_cancellation(self):
        state = _Accumulator()
        with hm.ContinuousBatcher.from_state(state, max_batch_tokens=2) as batch:
            a = batch.submit([1, 2, 3, 4], 3)
            b = batch.submit([2, 1], 2)
            self.assertEqual(batch.step(), [])
            self.assertTrue(batch.cancel(a))
            c = batch.submit([5], 1)
            results = {b: [], c: []}
            while batch:
                for event in batch.step():
                    results[event.request_id].append(event.token_id)
            self.assertEqual(results, {b: [3, 6], c: [5]})
            self.assertEqual(state.values, {})
            self.assertEqual(batch.stats.forwarded_tokens, 5)
            batch.submit([1], 1)
        self.assertTrue(state.closed)
        self.assertEqual(batch.stats.cancelled, 2)
        with self.assertRaises(RuntimeError):
            batch.submit([1], 1)

    def test_native_candidate_matches_cpu_without_mutating_current_state(self):
        model = hm.nn.CausalLM(config())
        with hm.PagedKVCache(model, page_size=2, num_pages=4, max_sequences=2) as cache:
            before = cache._state[:]
            plan = _native.paged_reserve(cache._layout, array("Q", [1, 3, 0, 2]), 5, cache._state)
            self.assertEqual(before, cache._state)
            cache.append({1: [1, 2, 3], 0: [7, 4]})
            self.assertEqual(cache._state, plan)
            with self.assertRaises(ValueError):
                _native.paged_reserve(cache._layout, array("Q", [0, 1, 0, 1]), 2, cache._state)
            self.assertEqual(cache._state, plan)
            with self.assertRaises(ValueError):
                hm.ContinuousBatcher.from_state(cache)
        cache.close()
        with self.assertRaises(RuntimeError):
            cache.append({0: [2]})

    def test_nf4_and_adapter_rejected_before_device_allocation(self):
        model = hm.nn.CausalLM(config())
        for other in (hm.nn.QuantizedLM(model, "nf4"), hm.nn.AdapterLM(model, rank=2)):
            with self.assertRaisesRegex(ValueError, "dense FP32"):
                hm.PagedKVCache(other, device="metal")


@unittest.skipUnless(devices(), "GPU required")
class ResidentPages(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(39)
        self.model = hm.nn.CausalLM(config()).eval()

    def compare(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertLess(max(abs(x-y) for x,y in zip(actual._read(), expected._read(), strict=True)), 3e-5)

    def test_ragged_gqa_noncontiguous_reuse_and_transfer_boundary(self):
        for dev in devices():
            for heads in (1, 2, 4):
                model = hm.nn.CausalLM(replace(config(), kv_heads=heads)).eval()
                opts = dict(page_size=2, num_pages=7, max_sequences=3)
                with self.subTest(device=dev, heads=heads), hm.PagedKVCache(model, **opts) as cpu, \
                        hm.PagedKVCache(model, device=dev, **opts) as gpu:
                    self.assertEqual(cpu.nbytes, gpu.nbytes)
                    self.assertEqual(cpu.weight_bytes, gpu.weight_bytes)
                    self.assertFalse(hasattr(gpu, "_pool"))
                    buffers = tuple(gpu._gpu._owned)
                    reads = []
                    cls = type(gpu._gpu.embedding)
                    read = cls.cpu

                    def download(tensor):
                        reads.append(tensor.shape)
                        return read(tensor)

                    with patch.object(cls, "cpu", download):
                        first = {0: [7, 1], 1: [8, 2], 2: [4]}
                        self.compare(gpu.append(first), cpu.append(first))
                        for c in (cpu, gpu):
                            c.release(0)
                        second = {2: [5, 6], 1: [9, 10, 11], 0: [30]}
                        self.compare(gpu.append(second), cpu.append(second))
                        self.assertEqual(gpu.page_table(2), (2, 0))
                        self.assertEqual(gpu.free_pages, 1)
                    self.assertEqual(reads, [(3, 31), (3, 31)])
                    self.assertEqual(gpu.transfers["logit_bytes"], 2*3*31*4)
                    self.assertEqual(gpu.transfers["model_upload_bytes"], gpu.weight_bytes)
                    self.assertEqual(buffers, tuple(gpu._gpu._owned))
                self.assertTrue(all(x.closed for x in buffers))

    def test_rollback_after_device_writes_and_snapshot_independence(self):
        for dev in devices():
            model = hm.nn.CausalLM(config()).eval()
            with hm.PagedKVCache(model, device=dev, page_size=2) as gpu, hm.PagedKVCache(model) as cpu:
                self.compare(gpu.append({0: [1]}), cpu.append({0: [1]}))
                state = gpu._state[:]
                model.load_state_dict(self.model.state_dict())
                with patch.object(type(gpu._gpu.embedding), "cpu", return_value=hm.tensor([[float("nan")]*31])):
                    with self.assertRaisesRegex(ValueError, "Nonfinite"):
                        gpu.append({0: [4, 5, 6]})
                self.assertEqual(gpu._state, state)
                self.compare(gpu.append({0: [7, 8]}), cpu.append({0: [7, 8]}))

    def test_tiled_prefill_and_cached_decode(self):
        model = hm.nn.CausalLM(replace(config(), context_length=96, rope_base=5000)).eval()
        for dev in devices():
            with hm.PagedKVCache(model, device=dev, page_size=5) as gpu, hm.PagedKVCache(model) as cpu:
                for ids in ([3], [i%31 for i in range(72)], [12, 5], [7]):
                    before = gpu.transfers["input_bytes"]
                    self.compare(gpu.append({0: ids}), cpu.append({0: ids}))
                    if dev == "metal":
                        # IDs, positions, last index, padded shared history and a causal mask.
                        n = len(ids)
                        history = gpu.length(0) - n
                        old = min(100, 1 << (history-1).bit_length()) if history else 0
                        self.assertEqual(gpu.transfers["input_bytes"] - before,
                                         4*(2*n + 1 + old + n*(old+n)))

    def test_generation_replay_and_inherited_device(self):
        prompts = [list(range(15)), [1, 3, 2]]
        expected = self.model.generate_batch(prompts, 3)
        for dev in devices():
            with hm.backend(dev):
                with hm.ContinuousBatcher(self.model) as engine:
                    self.assertEqual(engine.cache.device.backend, dev)
                self.assertEqual(self.model.generate_batch(prompts, 3, page_size=3, max_batch_tokens=8), expected)
            self.assertEqual(self.model.generate(prompts[1], 3, device=dev), expected[1])

    def test_cancel_during_prefill_reuse_and_profile(self):
        for dev in devices():
            with hm.ContinuousBatcher(self.model, max_batch_size=2, max_batch_tokens=2,
                                      page_size=2, device=dev) as batch, hm.profiler.profile() as profile:
                a = batch.submit([1, 2, 3, 4, 5], 3)
                b = batch.submit([3, 4, 5], 3)
                self.assertEqual(batch.step(), [])
                self.assertTrue(batch.cancel(a))
                c = batch.submit([4], 1)
                answer = {b: [], c: []}
                while batch:
                    for event in batch.step():
                        answer[event.request_id].append(event.token_id)
                self.assertEqual(answer[b], self.model.generate([3, 4, 5], 3)[-3:])
                self.assertEqual(answer[c], self.model.generate([4], 1)[-1:])
                self.assertEqual(batch.stats.used_pages, 0)
                self.assertEqual(batch.stats.reserved_pages, 0)
            spans = [e["args"] for e in profile.trace()["traceEvents"] if e.get("name") == "resident decoder"]
            with TemporaryDirectory() as root:
                profile.save(root)
                summary = hm.profiler.merge(root, 1)["ranks"][0]["inference"]
                self.assertEqual(summary["logit_bytes"], batch.cache.transfers["logit_bytes"])
                self.assertEqual(summary["input_bytes"], batch.cache.transfers["input_bytes"])
                self.assertIn("Resident inference", (Path(root)/"report.html").read_text())
            self.assertEqual(len(spans), batch.stats.steps)
            self.assertEqual(sum(s["output_bytes"] for s in spans), batch.cache.transfers["token_id_bytes"])
            self.assertEqual(summary["token_id_bytes"], batch.cache.transfers["token_id_bytes"])
            self.assertEqual(summary["submissions"], batch.cache.execution_stats["submissions"])
