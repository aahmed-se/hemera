"""Verify speculative KV commit, sampling, profiling and device readback."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera.speculative import _Block, _Lookup
from mini_gpt import speculate
from tests.test_gguf import binary, fixture


def net(seed=47, device="cpu", *, context=48, vocab=67, **options):
    hm.manual_seed(seed)
    cfg = hm.nn.DecoderConfig(
        width=32,
        hidden=64,
        heads=4,
        kv_heads=2,
        layers=2,
        context_length=context,
        vocab_size=vocab,
        tie_embeddings=False,
    )
    return hm.tensor_parallel(hm.nn.CausalLM(cfg).eval(), hm.DeviceMesh([device]), **options)


class SpeculativeTests(unittest.TestCase):
    prompt = [1, 2, 3, 4]

    def test_full_acceptance_and_adaptive_growth(self):
        with net(partitions=2) as target:
            decoder = hm.SpeculativeDecoder(target, target, draft_tokens=6, page_size=4)
            expected = target.generate(self.prompt, 24)
            self.assertEqual(decoder.generate(self.prompt, 24), expected)
            stats = decoder.stats
            self.assertEqual(stats.acceptance_rate, 1)
            self.assertIn(6, stats.widths)
            self.assertEqual(stats.accepted + stats.target_forwards, 24)
            self.assertLess(stats.target_forwards, 10)
            self.assertEqual(stats.target_rows, 27)
            self.assertEqual(stats.target_kv_bytes, stats.draft_kv_bytes)
            self.assertEqual(target.memory_summary()["active_kv_bytes"], 0)

    def test_forced_rejection_over_unpublished_pages(self):
        # Force a mismatch at each position, including the first and last.
        # The next block must start from the accepted prefix in BOTH caches.
        for n in range(4):
            with self.subTest(n=n), net(sliding_window=7, kv_dtype="int4") as target:
                opts = dict(temperature=0.75, top_k=11, seed=103)
                expected = target.generate(self.prompt, 31, page_size=8, **opts)
                decoder = hm.SpeculativeDecoder(target, target, draft_tokens=4, page_size=8, adaptive=False)
                propose = decoder._propose

                def reject(*args):
                    ids, block = propose(*args)
                    if len(ids) > n:
                        ids[n] = (ids[n] + 1) % 67
                    return ids, block

                with patch.object(decoder, "_propose", reject):
                    self.assertEqual(decoder.generate(self.prompt, 31, **opts), expected)
                self.assertGreater(decoder.stats.corrections, 1)
                self.assertGreaterEqual(decoder.stats.accepted, decoder.stats.corrections * n)

    def test_cooldown_after_repeated_misses(self):
        with net() as target:
            decoder = hm.SpeculativeDecoder(target, target, draft_tokens=5)
            propose = decoder._propose

            def mismatch(*args):
                ids, block = propose(*args)
                ids[0] = (ids[0] + 1) % 67
                return ids, block

            with patch.object(decoder, "_propose", mismatch):
                self.assertEqual(decoder.generate(self.prompt, 28), target.generate(self.prompt, 28))
            self.assertEqual(decoder.stats.accepted, 0)
            self.assertIn(1, decoder.stats.widths)
            self.assertLess(decoder.stats.verification_steps, 14)

    def test_seeded_different_draft_and_context_replay(self):
        with net(context=20, kv_dtype="int8", sliding_window=6) as target, net(18, context=12) as draft:
            for prompt in (self.prompt, list(range(19)), list(range(25))):
                opts = dict(temperature=0.6, top_k=9, seed=723, page_size=4)
                decoder = hm.SpeculativeDecoder(target, draft, page_size=4)
                expected = target.generate(prompt, 21, **opts)
                self.assertEqual(decoder.generate(prompt, 21, temperature=0.6, top_k=9, seed=723), expected)
                self.assertEqual(decoder.stats.replays, min(20, len(prompt)))
                if len(prompt) > 12:
                    self.assertEqual(decoder.stats.draft_forwards, 0)
                else:
                    self.assertGreater(decoder.stats.corrections, 0)

    def test_exact_budget_and_eos(self):
        with net() as target:
            opts = dict(temperature=1, seed=3)
            tokens = target.generate(self.prompt, 7, **opts)[4:]
            decoder = hm.SpeculativeDecoder(target, target)
            for n in range(7):
                self.assertEqual(decoder.generate(iter(self.prompt), n, **opts), self.prompt + tokens[:n])
                self.assertEqual(decoder.stats.generated, n)
                if n < 3:
                    self.assertEqual(decoder.stats.draft_kv_bytes, 0)
            for i in (0, 1, 2, 3, 4):
                expected = tokens[: tokens.index(tokens[i]) + 1]
                self.assertEqual(list(decoder.stream(self.prompt, 10, eos_id=tokens[i], **opts)), expected)
                self.assertEqual(decoder.stats.generated, len(expected))
                if 1 < len(expected) <= 4:
                    self.assertEqual(decoder.stats.bonuses, 0)
                    self.assertEqual(decoder.stats.accepted, len(expected) - 1)

    def test_lookup_overlap_and_profile(self):
        table = _Lookup()
        self.assertEqual(table.propose([1, 2, 3], 5), [])
        self.assertEqual(table.propose([1, 2, 3, 1, 2], 5), [3, 1, 2, 3, 1])
        with net(vocab=40) as target:
            prompt = list(range(40))
            # A repeated ID anywhere in the prompt suffices to trigger lookup.
            decoder = hm.SpeculativeDecoder(target, "lookup", page_size=4)
            with hm.profiler.profile() as trace:
                result = decoder.generate(prompt, 8)
            self.assertEqual(result, target.generate(prompt, 8))
            info = trace.summary()["inference"]
            self.assertEqual(info["generated"], 8)
            self.assertEqual(info["accepted"], decoder.stats.accepted)
            self.assertEqual(info["discarded"], decoder.stats.proposed - decoder.stats.accepted)
            self.assertEqual(info["verification_steps"], decoder.stats.verification_steps)
            self.assertGreater(info["proposed"], 0)
            self.assertEqual(decoder.stats.draft_kv_bytes, 0)

    def test_early_close_and_failure_release(self):
        with net() as target, net(12) as draft:
            decoder = hm.SpeculativeDecoder(target, draft)
            iterator = decoder.stream(self.prompt, 9)
            next(iterator)
            with self.assertRaises(RuntimeError):
                decoder.generate(self.prompt, 2)
            next(iterator)
            iterator.close()
            self.assertEqual(decoder.stats.generated, 2)
            for model in target, draft:
                self.assertEqual(model.memory_summary()["active_kv_bytes"], 0)
            with (
                patch.object(_Block, "forward", side_effect=RuntimeError("injected failure")),
                self.assertRaisesRegex(RuntimeError, "injected"),
            ):
                decoder.generate(self.prompt, 12)
            for model in target, draft:
                self.assertEqual(model.memory_summary()["active_kv_bytes"], 0)
            self.assertEqual(decoder.generate(self.prompt, 12), target.generate(self.prompt, 12))

    def test_invalid_draft_and_sampling(self):
        with net() as target, net(vocab=68) as draft:
            with self.assertRaises(ValueError):
                hm.SpeculativeDecoder(target, draft)
            with self.assertRaises(TypeError):
                hm.SpeculativeDecoder(target, "invalid")
            for args in ({"draft_tokens": 0}, {"draft_tokens": True}, {"page_size": 0}, {"adaptive": 0}):
                with self.assertRaises(ValueError):
                    hm.SpeculativeDecoder(target, "lookup", **args)
            for args in ({"temperature": float("inf")}, {"top_k": 68}, {"eos_id": 67}):
                with self.assertRaises(ValueError):
                    target.generate(self.prompt, 4, draft="lookup", **args)
            draft.close()
            with self.assertRaises(RuntimeError):
                draft.generate(self.prompt, 4, draft="lookup")

    def test_text_and_tokenizer_guard(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            path.write_bytes(binary(*fixture(True)))
            with hm.from_pretrained(path) as target, hm.from_pretrained(path) as draft:
                for source in ("lookup", draft):
                    expected = target.generate("hello", 11)
                    self.assertEqual(target.generate("hello", 11, draft=source), expected)
                    self.assertEqual("".join(target.stream("hello", 11, draft=source)), expected)
                    ids = target.tokenizer.encode("hello")
                    self.assertEqual(
                        list(target.stream(ids, 11, draft=source)), target.generate(ids, 11)[len(ids) :]
                    )
                draft.tokenizer._bytes[3] = b"bad"
                with self.assertRaisesRegex(ValueError, "same token IDs"):
                    hm.SpeculativeDecoder(target, draft)

    def test_local_cli_and_report(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            path.write_bytes(binary(*fixture(True)))
            out = io.StringIO()
            with redirect_stdout(out):
                speculate.main(
                    [str(path), "--draft", str(path), "--tokens", "8", "--repeats", "2", "--profile", tmp]
                )
            data = json.loads(out.getvalue())
            self.assertTrue(data["benchmark"]["same_tokens"])
            self.assertEqual(len(data["benchmark"]["seconds"]["ordinary"]), 2)
            self.assertEqual(data["stats"]["acceptance_rate"], 1.0)
            html = (Path(tmp) / "report.html").read_text()
            self.assertIn("Speculative decoding", html)
            for lane in ("decode step", "draft tokens", "verify draft"):
                self.assertIn(f"R0  {lane}</text>", html)
            _, mismatch = speculate._compare(lambda: [1], lambda: [2], 1)
            self.assertIsNone(mismatch["speedup"])
            self.assertIsNone(mismatch["tokens_per_second"])


class DeviceVerification(unittest.TestCase):
    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_resident_readback_and_split_verification(self):
        for dtype in ("int8", "int4"):
            with (
                self.subTest(dtype=dtype),
                net(device="webgpu", partitions=2, kv_dtype=dtype, sliding_window=9) as target,
            ):
                prompt = [1, 2, 3, 4, 5]
                decoder = hm.SpeculativeDecoder(target, target, page_size=4)
                expected = target.generate(prompt, 19, page_size=4)
                self.assertEqual(decoder.generate(prompt, 19), expected)
                stats = decoder.stats
                self.assertLess(stats.target_execution["submissions"], 19)
                for name in ("target", "draft"):
                    transfers = getattr(stats, name + "_transfers")
                    self.assertEqual(transfers["logit_bytes"] + transfers["partial_bytes"], 0)
                    # Prefill returns one prediction. Only the target returns
                    # a prediction per input row during verification.
                    rows = (
                        stats.target_forwards + stats.proposed if name == "target" else stats.draft_forwards
                    )
                    self.assertEqual(transfers["token_id_bytes"], 4 * rows)
                with patch("hemera._gpu_pages._MAX_MASK_ENTRIES", 32):
                    self.assertEqual(decoder.generate(prompt, 19), expected)
                    self.assertGreater(
                        decoder.stats.target_execution["submissions"], stats.target_execution["submissions"]
                    )

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_seeded_cpu_draft_and_mixed_target(self):
        prompt = [3, 7, 22, 39]
        options = dict(temperature=0.83, top_k=11, seed=42)
        for offload in (0, 1):
            with (
                self.subTest(offload=offload),
                net(device="webgpu", offload=offload) as target,
                net(91) as draft,
            ):
                expected = target.generate(prompt, 15, **options)
                decoder = hm.SpeculativeDecoder(target, draft, draft_tokens=5)
                self.assertEqual(decoder.generate(prompt, 15, **options), expected)
                self.assertGreater(decoder.stats.corrections, 0)
                self.assertGreater(decoder.stats.target_transfers["logit_bytes"], 0)
                self.assertEqual(decoder.stats.target_transfers["token_id_bytes"], 0)

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal_verification_rows(self):
        with net(device="metal") as target:
            p = [1, 2, 3]
            expected = target.generate(p, 12)
            decoder = hm.SpeculativeDecoder(target, target, page_size=4)
            self.assertEqual(decoder.generate(p, 12), expected)
            self.assertEqual(decoder.stats.accepted, decoder.stats.proposed)
            self.assertGreater(decoder.stats.accepted, 0)
