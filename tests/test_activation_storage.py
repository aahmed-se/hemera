"""Compact block checkpoints and stage payloads, independent of arithmetic precision."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from hemera import _activation
from hemera.tensor import _rng
from mini_gpt import benchmark_storage, train_indexed, verify_indexed


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.cfg = hm.nn.DecoderConfig(width=8, heads=2, kv_heads=1, layers=3, hidden=13, context_length=6)
        hm.manual_seed(57)

    def stream(self, device="cpu"):
        return self.stack.enter_context(hm.Stream(device, webgpu_batch_size=8))

    def round_trip(self, device):
        s = self.stream(device)
        host = hm.tensor([[1., -3.375, 1.001, 0., 0.1234567]])
        x = s.upload(host)
        for dtype in (hm.float16, hm.bfloat16):
            expected = host.to(dtype)
            for _ in range(2):
                saved = _activation._cast(x, dtype)
                full = _activation.expand(saved)
                payload = _activation.send(saved, dtype).wait()
                self.assertEqual(payload.dtype, dtype)
                self.assertEqual(payload.nbytes, 10)
                self.assertEqual(payload._packed(), expected._packed())
                self.assertEqual(saved._slot.nbytes, 12 if device == "webgpu" else 10)
                self.assertEqual(full.cpu()._read(), expected._read())
                received = _activation.receive(s, payload, backward=True)
                self.assertEqual(received.dtype, hm.float32)
                self.assertEqual(received.cpu()._read(), expected._read())
                del full, received, saved
        self.assertGreater(s.stats.reuses, 0)

    def test_packed_words_and_pool_reuse(self):
        self.round_trip("cpu")

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal_transfer(self):
        self.round_trip("metal")

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_webgpu_padding_and_transfer(self):
        self.round_trip("webgpu")

    def test_default_precision_and_guards(self):
        source = hm.nn.CausalLM(self.cfg)
        stream = self.stream()
        model = hm.ResidentLM(source, stream)
        self.assertEqual(model.activation_dtype, hm.float32)
        self.assertFalse(model.checkpoint_blocks)
        for dtype in ("int32", "fp8", hm.bool):
            with self.assertRaises(ValueError):
                hm.ResidentLM(source, stream, activation_dtype=dtype)
            with self.assertRaises(ValueError):
                hm.plan_shards(self.cfg, 2, activation_dtype=dtype)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            hm.ResidentLM(source, stream, activation_dtype="float16", checkpoint_blocks=False)

    def test_measured_traffic_and_loss_drift(self):
        report = benchmark_storage.benchmark(["cpu", "cpu"], length=7, batch_size=1)
        base, *others = report["results"]
        self.assertEqual(base["saved_boundaries"], 7)
        for row in others:
            for field in ("boundary_bytes", "forward_stage_bytes", "backward_stage_bytes",
                          "upload_bytes", "download_bytes"):
                self.assertEqual(row[field] * 2, base[field])
            self.assertLess(row["retained_forward_bytes"], base["retained_forward_bytes"])
            self.assertLess(row["absolute_loss_drift"], 0.005)
            self.assertLess(row["relative_gradient_l2"], 0.03)

    def compare(self, dtype, tied, adapter=False):
        from dataclasses import replace
        base = hm.nn.CausalLM(replace(self.cfg, tie_embeddings=tied))
        if adapter:
            base = hm.nn.AdapterLM(base, format="nf4", targets=("q", "v", "down"), rank=2).eval()
        streams = [self.stream(), self.stream()]
        net = hm.ShardedLM(base, streams, activation_dtype=dtype, loss_chunk_size=3)
        self.assertTrue(net.checkpoint_blocks)
        batches = []
        for length in (5, 3, 4):
            ids = net.input_stream.tokens(hm.tensor([list(range(length))], dtype=hm.int32))
            labels = net.output_stream.tokens(hm.tensor([[-100] + list(range(1, length))], dtype=hm.int32))
            batches.append((ids, labels))
        total = sum(y.numel()-1 for _, y in batches)
        losses = []
        with hm.autocast("bfloat16"):
            for x,y in batches:
                losses.append(net.loss(x,y) * ((y.numel()-1)/total))
        for loss in losses:
            loss.backward()
        reference = [p.grad.cpu()._read() for p in net.parameters()]
        net.zero_grad()
        net.synchronize()
        before = [s.stats for s in streams]
        with hm.autocast("bfloat16"):
            result = net.pipeline_backward(batches, window_size=2)
        net.synchronize()
        actual = [s.stats for s in streams]
        expected = sum(hm.plan_shards(base, 2, sequence_length=x.shape[1], activation_dtype=dtype)
                       ["boundary_bytes_per_microbatch"] for x, _ in batches)
        # Every length change rebuilds two INT32 maps per Q and KV head
        # on each stream. Only the stage payload travels in both directions.
        maps = sum(x.numel() for x, _ in batches) * 2 * (self.cfg.heads + self.cfg.kv_heads) * 4 * len(streams)
        self.assertEqual(sum(a.upload_bytes - b.upload_bytes for a,b in zip(actual,before)), expected + maps)
        self.assertEqual(sum(a.download_bytes - b.download_bytes for a,b in zip(actual,before)), expected)
        self.assertAlmostEqual(result.loss.cpu().item(), sum(y.cpu().item() for y in losses), places=5)
        for p, values in zip(net.parameters(), reference, strict=True):
            self.assertEqual(p.dtype, hm.float32)
            self.assertEqual(p.grad.dtype, hm.float32)
            for x,y in zip(p.grad.cpu()._read(), values, strict=True):
                self.assertAlmostEqual(x,y,delta=2e-6)

    def test_pipeline_tied_and_untied_mixed_math(self):
        self.compare(hm.float16, True)
        self.compare(hm.bfloat16, False)

    def test_pipeline_packed_adapter(self):
        self.compare(hm.bfloat16, True, True)

    def test_single_stream_stale_checkpoint(self):
        s = self.stream()
        model = hm.ResidentLM(hm.nn.CausalLM(self.cfg), s, activation_dtype=hm.float16)
        x = s.tokens(hm.tensor([[1,2,3]],dtype=hm.int32))
        loss = model.loss(x,x)
        model.load_state_dict(model.state_dict())
        with self.assertRaisesRegex(RuntimeError, "changed"):
            loss.backward()
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def trainer(self, *, dtype="float16", compute="float32", pipeline=True):
        if not (self.root/"data").exists():
            hm.prepare_tokens(self.root/"data", ["abcde" * 12, "xyz" * 12])
        data = hm.TokenDataset(self.root/"data", context_length=6, batch_size=1, shuffle=True, seed=57)
        hm.manual_seed(57)
        model = hm.ShardedLM(self.cfg, [self.stream(),self.stream()], activation_dtype=dtype,
                             checkpoint_blocks=True)
        return hm.ResidentTrainer(model, hm.optim.AdamW(model.parameters()), data,
            schedule=hm.LRSchedule(0.001, 6, 1), tokenizer_sha256="a"*64, accumulation_steps=2,
            pipeline=pipeline, precision=compute)

    def snapshot(self, trainer):
        payload = []
        for p in trainer.model.parameters():
            a,b,n = trainer.optimizer.moments[p]
            self.assertEqual((p.dtype,a.dtype,b.dtype),(hm.float32,)*3)
            payload.append((p.cpu()._read(),a.cpu()._read(),b.cpu()._read(),n))
        return (trainer.step_index,trainer.tokens,trainer.cursor,trainer.order_hash,trainer.optimizer.lr,
                _rng.getstate(),payload)

    def test_resume_and_overflow_replay(self):
        run = self.trainer()
        run.update()
        weights = run.model.state_dict()
        weights["embedding.weight"] = hm.ones(256,8) * 70000.
        run.model.load_state_dict(weights)
        run.save(self.root/"checkpoint")
        restored = self.trainer()
        self.assertEqual(restored.load(self.root/"checkpoint"), 1)
        before = self.snapshot(restored)
        with self.assertRaises(FloatingPointError):
            restored.update()
        self.assertEqual(self.snapshot(restored), before)
        self.assertTrue(all(p.grad is None for p in restored.model.parameters()))
        got = restored.update(max_retries=1)
        self.assertTrue(got["fp32_retry"])
        self.assertEqual((got["step"],got["retries"],got["activation_dtype"]),(2,1,"float32"))
        self.assertEqual(restored.model.activation_dtype, hm.float16)
        self.assertTrue(math.isfinite(got["loss"]))
        # Compare all master weights, moments and the cursor to a single FP32 update.
        from unittest.mock import patch
        with patch.object(run.model, "_storage_dtype", return_value=hm.float32):
            expected = run.update()
        self.assertEqual(expected["loss"], got["loss"])
        self.assertEqual(self.snapshot(restored), self.snapshot(run))

    def test_compute_overflow_does_not_poison_stream(self):
        run = self.trainer(dtype="float32", compute="float16", pipeline=False)
        values = run.model.state_dict()
        values["blocks.0.attention.q.weight"] = hm.ones(8, 8) * 70000.
        run.model.load_state_dict(values)
        result = run.update(max_retries=1)
        self.assertEqual((result["retries"],result["precision"]),(1,"float32"))
        self.assertTrue(result["fp32_retry"])
        self.assertTrue(math.isfinite(result["gradient_norm"]))
        self.assertEqual(run.precision, "float16")

    def test_resume_validates_storage_and_restores_continuation(self):
        run = self.trainer(dtype="bfloat16")
        run.update()
        run.save(self.root/"checkpoint")
        with self.assertRaisesRegex(ValueError, "recipe"):
            self.trainer(dtype="float16").load(self.root/"checkpoint")
        resumed = self.trainer(dtype="bfloat16", pipeline=False)
        resumed.load(self.root/"checkpoint")
        run.update()
        resumed.update()
        self.assertEqual(self.snapshot(resumed), self.snapshot(run))

    def test_cli_export_and_verify(self):
        path = self.root/"indexed"
        args = ["--out", str(path), "--steps", "1", "--accumulation", "2", "--length", "5"]
        with redirect_stdout(StringIO()):
            train_indexed.main(args + ["--activation-dtype","bfloat16","--devices","cpu","cpu","--pipeline"])
            train_indexed.main(args + ["--resume","--export"])
        self.assertEqual(verify_indexed.verify(path)["step"],2)


if __name__ == "__main__":
    unittest.main()
