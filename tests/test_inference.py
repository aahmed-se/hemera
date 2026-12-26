"""Paged inference equivalence, resource lifetime and scheduler invariants."""
from array import array
from dataclasses import replace
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import _native, nn


class PagedInference(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(39)
        self.cfg = nn.DecoderConfig(width=16, hidden=25, heads=4, kv_heads=2, layers=2,
                                    vocab_size=31, context_length=13, dropout=0.2)
        self.model = nn.CausalLM(self.cfg).eval()

    def logits(self, model, tokens):
        with hm.no_grad():
            ids = hm.tensor([tokens], dtype=hm.int32)
            return model(ids)._read()[-self.cfg.vocab_size:]

    def close(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertTrue(math.isclose(a, b, rel_tol=3e-5, abs_tol=3e-5), (a, b))

    def test_gqa_ragged_chunks_across_noncontiguous_pages(self):
        for kv_heads in (1, 2, 4):
            base = nn.CausalLM(replace(self.cfg, kv_heads=kv_heads)).eval()
            for kind in (None, "int8", "int4", "nf4"):
                model = nn.QuantizedLM(base, kind, block_size=3) if kind else base
                c = hm.PagedKVCache(model, max_sequences=3, page_size=2, num_pages=7)
                self.assertEqual(c.nbytes, 7 * 2 * 2 * 2 * kv_heads * 4 * 4)
                if kind:
                    self.assertEqual(c.weight_bytes, model.storage_report()["base_bytes"])
                first = c.append({0: [7, 1], 1: [8, 2], 2: [4]})
                self.assertEqual(first.shape, (3, 31))
                self.assertFalse(first.requires_grad)
                self.close(first._read()[:31], self.logits(model, [7, 1]))
                c.release(0)
                scores = c.append({2: [5, 6], 1: [9, 10, 11], 0: [30]}).tolist()
                self.assertEqual(c.page_table(2), (2, 0))
                self.assertEqual(c.free_pages, 1)
                for row, tokens in zip(scores, [[4, 5, 6], [8, 2, 9, 10, 11], [30]], strict=True):
                    self.close(row, self.logits(model, tokens))
                for slot in range(3):
                    c.release(slot)
                self.assertEqual(c.free_pages, 7)

    def test_snapshot_and_separate_cache_lifetimes(self):
        c = hm.PagedKVCache(self.model, page_size=3)
        a = c.append({0: [7, 8]}).tolist()
        expected = self.logits(self.model, [7, 8, 2])
        self.model.load_state_dict(nn.CausalLM(self.cfg).state_dict())
        other = hm.PagedKVCache(self.model)
        self.assertNotEqual(a, other.append({0: [7, 8]}).tolist())
        self.close(c.append({0: [2]})._read(), expected)
        self.assertEqual(other.length(0), 2)

    def test_nonzero_adapter_preserves_packing(self):
        for kind in (None, "nf4"):
            model = nn.AdapterLM(self.model, targets=("q", "k", "v", "out", "gate", "up", "down"),
                                 format=kind, rank=3, alpha=5, dropout=0.3)
            state = {name: hm.randn(*p.shape) * 0.12 for name, p in model.named_parameters()}
            model.load_state_dict(state)
            model.train()
            with patch.object(hm.QuantizedWeight, "dequantize", side_effect=AssertionError):
                c = hm.PagedKVCache(model)
                result = c.append({0: [1, 2, 3]})._read()
                self.assertTrue(model.training)
                self.assertTrue(all(m.training for m in model.modules()))
                self.close(result, self.logits(model.eval(), [1, 2, 3]))
                self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_rejection_does_not_advance_any_slot(self):
        cache = hm.PagedKVCache(self.model, max_sequences=2, num_pages=2, page_size=2)
        cache.append({0: [1], 1: [2]})
        with self.assertRaises(BufferError):
            cache.append({0: [3], 1: [3, 4]})
        for chunks in ({}, {2: [4]}, {-1: [3]}, {0: [2], 1: []}, {0: [31]}, {1: [0]*13}):
            with self.assertRaises(ValueError):
                cache.append(chunks)
        self.assertEqual((cache.length(0), cache.length(1)), (1, 1))
        rows = cache.append({1: [3], 0: [7]}).tolist()
        self.close(rows[0], self.logits(self.model, [2, 3]))
        self.close(rows[1], self.logits(self.model, [1, 7]))

    def test_nonfinite_and_invalid_native_plan_roll_back(self):
        c = hm.PagedKVCache(self.model, page_size=3, max_sequences=2)
        c.append({0: [4, 1]})
        state = c._state[:]
        for layout, segments, ids, weights in [
            (c._layout[:-1], [0, 1], [5], c._weights),
            (c._layout, [0, 1, 0, 1], [5, 6], c._weights),
            (c._layout, [0, 1], [31], c._weights),
            (c._layout, [0, 1], [5], c._weights[:-1]),
            (c._layout, [0, 1], [5], c._weights[:-1] + array("f", [math.nan])),
        ]:
            with self.assertRaises(ValueError):
                _native.paged_step(c.backend, layout, weights, c._codes, array("Q", segments), array("Q", ids),
                                   c._state, c._pool, 31 * (len(segments) // 2))
            self.assertEqual(c._state, state)
        self.close(c.append({0: [3]})._read(), self.logits(self.model, [4, 1, 3]))

    def test_context_replay_overlong_prompt_sampling_and_small_budget(self):
        prompts = [[1, 2], [2, 3, 4], list(range(19)), list(range(12))]
        for model in (self.model, nn.QuantizedLM(self.model, "nf4")):
            for opts in ({}, dict(seed=4, top_k=7, temperature=0.77)):
                expected = [model.generate(p, 5, **opts) for p in prompts]
                actual = model.generate_batch(prompts, 5, page_size=3, max_batch_size=3, max_batch_tokens=2, **opts)
                self.assertEqual(actual, expected)
                self.assertEqual(model.generate(prompts[0], 5, paged=True, **opts), expected[0])
        self.assertEqual(self.model.generate_batch(prompts, 0), prompts)
        self.assertEqual(self.model.generate_batch([], 3), [])

    def test_continuous_refill_and_eos_with_one_native_call_per_tick(self):
        batch = hm.ContinuousBatcher(self.model, max_batch_size=2, page_size=2, num_pages=6)
        eos = self.model.generate([1], 1)[-1]
        a = batch.submit([1], 5, eos_id=eos)
        b = batch.submit([2, 3], 4)
        with patch.object(_native, "paged_step", wraps=_native.paged_step) as step:
            first = batch.step()
            self.assertEqual(first[0], hm.TokenEvent(a, eos, "eos"))
            self.assertEqual(first[1].request_id, b)
            self.assertEqual(batch.stats.active, 1)
            c = batch.submit([5, 6, 7], 1)
            second = batch.step()
            self.assertEqual({e.request_id for e in second}, {b, c})
            self.assertEqual(second[-1].finish_reason, "length")
            self.assertEqual(step.call_count, 2)
        while batch:
            batch.step()
        self.assertEqual(batch.stats.completed, 3)
        self.assertEqual(batch.stats.generated_tokens, 6)
        self.assertEqual(batch.stats.used_pages, 0)
        self.assertEqual(batch.step(), [])

    def test_cancellation_queued_active_and_partial_prompt(self):
        batch = hm.ContinuousBatcher(self.model, max_batch_size=2, max_batch_tokens=2, page_size=2, num_pages=4)
        a = batch.submit([1, 2, 3, 4, 5], 3)
        b = batch.submit([3, 4, 5], 4)
        c = batch.submit([4], 1)
        self.assertEqual(batch.step(), [])
        self.assertEqual(batch.stats.waiting, 2)
        self.assertEqual((batch.stats.used_pages, batch.stats.reserved_pages), (1, 4))
        self.assertTrue(batch.cancel(b))
        self.assertTrue(batch.cancel(a))
        self.assertFalse(batch.cancel(a))
        self.assertEqual(batch.stats.used_pages, 0)
        self.assertEqual(batch.step()[0].request_id, c)
        self.assertEqual(batch.stats.cancelled, 2)
        self.assertFalse(batch)

    def test_ragged_schedule_with_memory_pressure_and_repeated_replay(self):
        rng = random.Random(9)
        batch = hm.ContinuousBatcher(self.model, page_size=3, num_pages=7, max_batch_size=4, max_batch_tokens=5)
        outputs, expected = {}, {}
        for i in range(20):
            tokens = [rng.randrange(31) for _ in range(rng.randint(1, 16))]
            steps = rng.randrange(1, 7)
            opts = dict(temperature=0.83, top_k=9, seed=i)
            key = batch.submit(tokens, steps, **opts)
            outputs[key] = tokens[:]
            expected[key] = self.model.generate(tokens, steps, **opts)
        for _ in range(400):
            if not batch:
                break
            before = batch.stats
            for event in batch.step():
                outputs[event.request_id].append(event.token_id)
            after = batch.stats
            self.assertLessEqual(after.used_pages, after.reserved_pages)
            self.assertLessEqual(after.reserved_pages, 7)
            self.assertLessEqual(after.forwarded_tokens - before.forwarded_tokens, 5)
        self.assertFalse(batch)
        self.assertGreater(batch.stats.window_replays, 0)
        self.assertEqual(outputs, expected)

    def test_backend_and_profiler(self):
        for backend in ("reference", "parallel", "accelerate"):
            if backend not in hm.available_backends():
                continue
            with hm.backend(backend), hm.profiler.profile() as p:
                batch = hm.ContinuousBatcher(self.model, max_batch_size=2, page_size=3)
                prompts = [list(range(7)), list(range(8))]
                for prompt in prompts:
                    batch.submit(prompt, 1)
                events = batch.step()
            self.assertEqual([e.token_id for e in events], [self.model.generate(x, 1)[-1] for x in prompts])
            spans = [e for e in p.trace()["traceEvents"] if e.get("name") == "paged forward"]
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0]["args"]["tokens"], 9)
            self.assertEqual(spans[0]["args"]["reused"], 6)
            self.assertEqual(spans[0]["args"]["backend"], backend)

    def test_invalid_options_are_explicit(self):
        for args in (dict(max_batch_size=0), dict(max_batch_tokens=False), dict(page_size=0),
                     dict(num_pages=-1), dict(page_size=1 << 25)):
            with self.assertRaises(ValueError):
                hm.ContinuousBatcher(self.model, **args)
        for cfg in (replace(self.cfg, tie_embeddings=False), replace(self.cfg, moe=nn.MoEConfig())):
            with self.assertRaises(ValueError):
                hm.PagedKVCache(nn.CausalLM(cfg))
        with hm.autocast(), self.assertRaises(ValueError):
            hm.PagedKVCache(self.model)
        q = hm.ContinuousBatcher(self.model, page_size=2, num_pages=1)
        with self.assertRaises(BufferError):
            q.submit([1], 3)
        for kw in (dict(top_k=0), dict(top_k=32), dict(eos_id=-1), dict(temperature=math.inf)):
            with self.assertRaises(ValueError):
                q.submit([1], 1, **kw)
        self.assertFalse(q)


    def test_inference_profile_reports_emitted_tokens_and_prefill(self):
        batch = hm.ContinuousBatcher(self.model, page_size=2, max_batch_tokens=2, max_batch_size=2)
        batch.submit([1, 2, 3, 4, 5], 2)
        batch.submit([5, 6], 1)
        with hm.profiler.profile() as p:
            while batch:
                batch.step()
                p.step()
        with TemporaryDirectory() as root:
            p.save(root)
            summary = hm.profiler.merge(root, 1)["ranks"][0]["inference"]
            self.assertEqual(summary["generated"], 3)
            self.assertEqual(summary["forwarded"], 8)
            self.assertEqual(summary["peak_pages"], batch.stats.peak_pages)
            self.assertEqual(summary["ticks"], batch.stats.steps)
            html = (Path(root) / "report.html").read_text()
            self.assertIn("Inference profile", html)
            self.assertIn("Peak KV pages", html)
