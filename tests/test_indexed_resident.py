"""Exact indexed resume, global clipping, rejected attempts and disposable tuning."""

from contextlib import ExitStack, redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera.tensor import _rng
from hemera.tuning import _score
from mini_gpt import train_indexed, verify_indexed


class IndexedTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.cfg = hm.nn.DecoderConfig(width=8, hidden=13, layers=3, heads=2, kv_heads=1, context_length=6)
        hm.prepare_tokens(self.root / "tokens", ["abcdef", "12345", "xyz", "0123456789"])
        self.data = hm.TokenDataset(
            self.root / "tokens", context_length=6, batch_size=2, shuffle=True, seed=9
        )
        self.tokenizer = hashlib.sha256(b"bytes").hexdigest()

    def build(self, devices=("cpu", "cpu"), pipeline=True, tokenizer=None):
        hm.manual_seed(55)
        base = hm.nn.CausalLM(self.cfg)
        streams = [self.stack.enter_context(hm.Stream(d, webgpu_batch_size=16)) for d in devices]
        if len(streams) > 1:
            model = hm.ShardedLM(base, streams, checkpoint_blocks=True, loss_chunk_size=3)
        else:
            model = hm.ResidentLM(base, streams[0], checkpoint_blocks=True, loss_chunk_size=3)
        opt = hm.optim.AdamW(model.parameters())
        return hm.ResidentTrainer(
            model,
            opt,
            self.data,
            schedule=hm.LRSchedule(0.002, 10, 2),
            accumulation_steps=3,
            pipeline=pipeline,
            window_size=2 if pipeline else None,
            max_grad_norm=0.5,
            tokenizer_sha256=tokenizer or self.tokenizer,
        )

    def snapshot(self, trainer):
        tensors = []
        opt = trainer.optimizer
        for param in opt.params:
            tensors.append(param.cpu()._read())
            if param in opt.moments:
                a, b, k = opt.moments[param]
                tensors.extend([a.cpu()._read(), b.cpu()._read(), k])
        return trainer.step_index, trainer.cursor, trainer.order_hash, trainer.tokens, opt.lr, tensors

    def test_repartition_with_padding_shuffle_and_epoch_crossing(self):
        one = self.build(["cpu"], False)
        a = self.build()
        for _ in range(2):
            x, y = one.update(), a.update()
            self.assertAlmostEqual(x["loss"], y["loss"], delta=1e-6)
            self.assertEqual(x["valid_tokens"], y["valid_tokens"])
        self.assertEqual(self.snapshot(one), self.snapshot(a))
        a.save(self.root / "saved")
        b = self.build(["cpu"] * 3, False)
        self.assertEqual(b.load(self.root / "saved"), 2)
        self.assertEqual(self.snapshot(one), self.snapshot(b))
        one.update()
        b.update()
        self.assertEqual(self.snapshot(one), self.snapshot(b))
        self.assertGreater(b.cursor[0], 0)
        self.assertEqual(b.evaluate(self.data)["tokens"], 20)

    def test_overflow_preserves_every_stage_and_replays_input(self):
        a = self.build()
        a.update()
        original = self.snapshot(a)
        backward = a._backward

        def overflow(*args):
            result = backward(*args)
            p = next(p for p in a.optimizer.params if p._stream is a.streams[-1])
            p._grad = p._stream.upload(hm.ones(*p.shape) * float("inf"))
            return result

        with patch.object(a, "_backward", overflow), self.assertRaises(FloatingPointError):
            a.update()
        self.assertEqual(self.snapshot(a), original)
        tries = []

        def once(*args):
            tries.append(1)
            return overflow(*args) if len(tries) == 1 else backward(*args)

        with patch.object(a, "_backward", once):
            self.assertEqual(a.update(max_retries=1)["retries"], 1)
        reference = self.build()
        reference.update()
        reference.update()
        self.assertEqual(self.snapshot(a), self.snapshot(reference))

    def test_snapshot_rejects_mismatched_tokenizer_dataset_and_cursor(self):
        a = self.build()
        a.update()
        a.save(self.root / "saved")
        b = self.build(tokenizer="f" * 64)
        before = self.snapshot(b)
        with self.assertRaises(ValueError):
            b.load(self.root / "saved")
        self.assertEqual(self.snapshot(b), before)
        c = self.build()
        before = self.snapshot(c)
        p = self.root / "saved" / "index.json"
        m = json.loads(p.read_text())
        for key, value in (("next_batch", [0, 0]), ("tokens", 1)):
            changed = json.loads(p.read_text())
            changed["metadata"]["progress"][key] = value
            p.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                c.load(p.parent)
            self.assertEqual(self.snapshot(c), before)
            p.write_text(json.dumps(m))
        hm.prepare_tokens(self.root / "other", ["different documents"])
        self.data = hm.TokenDataset(self.root / "other", context_length=6, batch_size=2, shuffle=True, seed=9)
        d = self.build()
        with self.assertRaises(ValueError):
            d.load(p.parent)

    def test_global_norm_before_scaling(self):
        a = self.build()
        weights = [next(p for p in a.optimizer.params if p._stream is s) for s in a.streams]
        for p, v in zip(weights, (3.0, 4.0)):
            p._grad = p._stream.upload(hm.tensor([v] + [0.0] * (p.numel() - 1)).reshape(p.shape))
        self.assertEqual(hm.optim.clip_grad_norm_(weights, 1), 5)
        for p, v in zip(weights, (0.6, 0.8)):
            self.assertAlmostEqual(p.grad.cpu()._read()[0], v, delta=1e-6)

    def test_window_budget_and_timing(self):
        with hm.Stream("cpu", live_budget_bytes=16, timing=True) as s:
            a = s.upload(hm.ones(4))
            self.assertEqual(a.cpu().numel(), 4)
            with self.assertRaises(MemoryError):
                s.upload(hm.ones(1))
            self.assertGreater(s.stats.transfer_ns, 0)
            self.assertGreater(s.stats.submission_ns, 0)
        net = self.build(["cpu"] * 3)
        row = net.update()
        self.assertEqual(row["pipeline"]["peak_saved"], (2, 2, 2))
        self.assertEqual(
            hm.plan_shards(self.cfg, 3, pipeline_microbatches=3, window_size=2)["pipeline"]["peak_saved"],
            [2, 2, 2],
        )
        self.assertTrue(all(x >= 0 for x in row["pipeline"]["stage_wait_ns"]))

    def test_tuner_rejects_noisy_or_nonidentical_updates(self):
        base = [dict(update_sha256="a", elapsed_ns=100)] * 5

        def check(times):
            return _score(base, [dict(update_sha256="a", elapsed_ns=t) for t in times])

        self.assertFalse(check([80, 80, 80, 110, 120])["eligible"])
        self.assertFalse(check([96] * 5)["eligible"])
        self.assertTrue(check([90] * 4 + [102])["eligible"])
        self.assertFalse(_score(base, [dict(update_sha256="different", elapsed_ns=1)] * 5)["eligible"])

    def test_disposable_tuning_and_budget_rejection(self):
        batches = list(self.data.iter_from(0))
        args = dict(
            warmup=batches,
            measured=batches,
            heldout=list(self.data.iter_from(1)),
            window_sizes=[2],
            layer_splits=[],
        )
        state = _rng.getstate()
        with patch("hemera.tuning.Stream", side_effect=AssertionError):
            result = hm.tune_shards(self.cfg, ["cpu", "cpu"], live_budget_bytes=8, **args)
            self.assertIsNone(result["chosen"])
        times = []

        def trial(cfg, devices, recipe, warm, batch, options):
            _rng.random()
            times.append(recipe["pipeline"])
            return dict(
                elapsed_ns=10 if recipe["pipeline"] and batch[0][0] is batches[0][0] else 100,
                update_sha256="a",
            )

        with patch("hemera.tuning._trial", trial):
            result = hm.tune_shards(self.cfg, ["cpu", "cpu"], **args)
        self.assertEqual(times[:4], [False, True, True, False])
        self.assertFalse(result["chosen"]["pipeline"])
        self.assertIn("Held-out", result["reason"])
        self.assertEqual(_rng.getstate(), state)
        self.assertEqual(self.data.epoch, 0)

    def test_small_paired_trials_restore_rng(self):
        batches = list(self.data.iter_from(0))
        state = _rng.getstate()
        result = hm.tune_shards(
            self.cfg,
            ["cpu", "cpu"],
            warmup=batches,
            measured=batches,
            heldout=list(self.data.iter_from(1)),
            window_sizes=[2],
            layer_splits=[],
        )
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(len(result["candidates"][1]["heldout"]), 5)
        self.assertIn("median_speedup", result["candidates"][1]["score"])
        self.assertEqual(_rng.getstate(), state)

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_mixed_heldout_and_restore(self):
        a = self.build(["cpu"], False)
        b = self.build(["cpu", "webgpu"])
        x, y = a.update(), b.update()
        self.assertEqual(x["order_hash"], y["order_hash"])
        self.assertAlmostEqual(x["loss"], y["loss"], delta=1e-5)
        self.assertAlmostEqual(x["gradient_norm"], y["gradient_norm"], delta=2e-4)
        b.save(self.root / "mixed")
        a.load(self.root / "mixed")
        self.assertEqual(self.snapshot(a), self.snapshot(b))
        self.assertAlmostEqual(a.evaluate(self.data)["loss"], b.evaluate(self.data)["loss"], delta=1e-5)

    def test_cli_resume_overwrites_uncommitted_log_and_checks_cache(self):
        path = self.root / "starter"
        args = [
            "--out",
            str(path),
            "--steps",
            "1",
            "--vocab-size",
            "256",
            "--length",
            "6",
            "--eval-batches",
            "1",
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            train_indexed.main(args)
            with (path / "metrics.jsonl").open("a") as f:
                f.write('{"partial":')
            train_indexed.main([*args, "--resume", "--export"])
            self.assertTrue(verify_indexed.verify(path)["verified"])
            self.assertEqual(len((path / "metrics.jsonl").read_text().splitlines()), 2)
            with (path / "train.hmt").open("ab") as f:
                f.write(b"bad")
            with self.assertRaises(SystemExit):
                train_indexed.main([*args, "--resume"])
