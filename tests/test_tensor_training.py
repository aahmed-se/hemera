"""Tensor-parallel training contracts, collective adjoints and exact restart."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera._vocab_parallel import vocab_loss
from mini_gpt import benchmark_tensor_parallel, train_indexed, train_resident, verify_indexed


def run(entry, *args):
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
        entry(list(map(str, args)))
        return out.getvalue()


class TensorTraining(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.cfg = hm.nn.DecoderConfig(layers=1, width=12, heads=6, kv_heads=3, hidden=13,
                                       vocab_size=17, context_length=8)
        hm.manual_seed(59)

    def streams(self, n=2):
        return tuple(self.stack.enter_context(hm.Stream("cpu")) for _ in range(n))

    def close(self, a, b, tol=3e-5):
        self.assertEqual(a.shape, b.shape)
        for x, y in zip(a._read(), b._read(), strict=True):
            self.assertTrue(math.isfinite(x) and math.isfinite(y))
            self.assertAlmostEqual(x, y, delta=tol)

    def batch(self, net):
        x = hm.tensor([[0, 7, 8, 16, 7], [8, 16, 7, 0, 0]], dtype=hm.int32)
        y = hm.tensor([[-100, -100, -100, 0, 8], [7, 8, 11, 16, 1]], dtype=hm.int32)
        return net.input_stream.tokens(x), net.output_stream.tokens(y)

    def test_planner_large_projections_and_invalid_splits(self):
        cfg = replace(self.cfg, width=6144, heads=12, kv_heads=6, hidden=8193, vocab_size=8193)
        with self.assertRaises(ValueError):
            hm.plan_tensor_parallel(cfg, 2)
        plan = hm.plan_tensor_parallel(cfg, 4, batch_size=2, sequence_length=7)
        self.assertGreater(plan["largest_logical_weight_elements"], 16_777_216)
        for part in plan["shards"]:
            self.assertLessEqual(part["largest_weight_elements"], 16_777_216)
        for opts in (dict(batch_size=True), dict(sequence_length=9), dict(loss_chunk_size=0),
                     dict(optimizer="muon"), dict(checkpoint_blocks=1)):
            with self.assertRaises(ValueError):
                hm.plan_tensor_parallel(self.cfg, 2, **opts)
        for n in (1, 4, True):
            with self.assertRaises(ValueError):
                hm.plan_tensor_parallel(self.cfg, n)
        a, b = self.streams()
        for streams in ((a,), (a, a)):
            with self.assertRaises(ValueError):
                hm.TensorParallelLM(self.cfg, streams)
        with self.assertRaises(ValueError):
            hm.TensorParallelLM(replace(self.cfg, dropout=.2), [a, b])
        with self.assertRaises(ValueError):
            hm.optim.MuonWithAdamW.for_decoder(hm.TensorParallelLM(self.cfg, [a, b]))

    def test_direct_initialization_does_not_build_dense_weights(self):
        streams = self.streams(3)
        for tied in (True, False):
            cfg = replace(self.cfg, tie_embeddings=tied)
            hm.manual_seed(75)
            source = hm.nn.CausalLM(cfg)
            hm.manual_seed(75)
            with patch.object(hm.nn.CausalLM, "__init__", side_effect=AssertionError("dense model")):
                model = hm.TensorParallelLM(cfg, streams)
            got = model.dense_state_dict()
            for key, value in source.named_parameters():
                self.close(got[key], value, tol=0.)
            self.assertEqual(sum(p.numel() for p in source.parameters()), sum(p.numel() for p in model.parameters()))
            self.assertEqual("head.weight" in got, not tied)

    def test_tied_and_untied_with_uneven_channels(self):
        for tied in (True, False):
            result = benchmark_tensor_parallel.compare(["cpu", "cpu"], tied)
            self.assertLess(max(result["max_abs_error"].values()), 5e-5)

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal_and_cpu(self):
        benchmark_tensor_parallel.compare(["cpu", "metal"], False)

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_webgpu_and_cpu(self):
        benchmark_tensor_parallel.compare(["cpu", "webgpu"], True)

    def test_gathered_logits_and_gradient_accumulation(self):
        source = hm.nn.CausalLM(self.cfg)
        streams = self.streams(3)
        net = hm.TensorParallelLM(source, streams)
        ref = hm.ResidentLM(source, self.streams(1)[0])
        ids, _ = self.batch(net)
        parts = net.logits_shards(ids)
        self.assertEqual([p.shape[-1] for p in parts], [5, 6, 6])
        seed = hm.randn(2, 5, 17)
        for model in (net, ref):
            output = model(self.batch(model)[0])
            output.backward(model.input_stream.upload(seed))
            output.backward(model.input_stream.upload(seed))
        grads = net.dense_state_dict(gradients=True)
        for name, t in ref.named_parameters():
            self.close(grads[name], t.grad.cpu(), tol=2e-4)

    def test_masked_rows_and_global_peak(self):
        # A target on the losing shard must still receive a -1 derivative.
        streams = self.streams()
        inputs = [s.parameter(hm.ones(1, 3, 1)) for s in streams]
        weights = [s.parameter(hm.tensor([[a], [a]])) for s, a in zip(streams, (-1000., 1000.))]
        labels = streams[0].tokens(hm.tensor([[-100, 0, 3]], dtype=hm.int32))
        loss = vocab_loss(inputs, weights, labels, [(0, 2), (2, 4)], 1)
        self.assertAlmostEqual(loss.cpu().item(), 1000 + math.log(2), delta=1e-4)
        loss.backward()
        self.close(weights[0].grad.cpu(), hm.tensor([[-.5], [0.]]))
        self.close(weights[1].grad.cpu(), hm.tensor([[.5], [0.]]))
        for x in inputs:
            self.assertEqual(x.grad.cpu().tolist()[0][0][0], 0.)

    def test_loss_never_gathers_full_logits_or_reads_weights(self):
        cfg = replace(self.cfg, vocab_size=1001)
        streams = self.streams()
        model = hm.TensorParallelLM(cfg, streams, loss_chunk_size=3)
        before = [s.stats.download_bytes for s in streams]
        with patch.object(hm.TensorParallelLM, "logits_shards", side_effect=AssertionError("full logits")):
            loss = model.loss(*self.batch(model))
            loss.backward()
            model.synchronize()
        self.assertLess(sum(s.stats.download_bytes-n for s, n in zip(streams, before)), 4*10*cfg.vocab_size)
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_checkpoint_and_adam_match_after_resume(self):
        streams = self.streams()
        model = hm.TensorParallelLM(self.cfg, streams, loss_chunk_size=3)
        opt = hm.optim.AdamW(model.parameters())
        def update(m, o):
            o.zero_grad()
            m.loss(*self.batch(m)).backward()
            o.step()

        update(model, opt)
        hm.save_sharded_checkpoint(self.root, model, opt, epoch=1)
        self.assertEqual(len(list(self.root.glob("*.safetensors"))), 2)
        restored = hm.TensorParallelLM(self.cfg, self.streams(), loss_chunk_size=3)
        opt2 = hm.optim.AdamW(restored.parameters())
        self.assertEqual(hm.load_sharded_checkpoint(self.root, restored, opt2), 1)
        update(model, opt)
        update(restored, opt2)
        for u, v in zip(model.parameters(), restored.parameters(), strict=True):
            self.close(u.cpu(), v.cpu(), tol=0.)
            for i in (0, 1):
                self.close(opt.moments[u][i].cpu(), opt2.moments[v][i].cpu(), tol=0.)
        with self.assertRaises(ValueError):
            hm.load_sharded_checkpoint(self.root, hm.TensorParallelLM(self.cfg, self.streams(3)))

    def test_replay_bf16_stale_graph_and_invalid_labels(self):
        model = hm.TensorParallelLM(self.cfg, self.streams(), activation_dtype="bfloat16")
        x, y = self.batch(model)
        with hm.autocast("bfloat16"):
            loss = model.loss(x, y)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.dtype == hm.float32 for p in model.parameters()))
        model.zero_grad()
        model.load_state_dict(model.state_dict())
        with self.assertRaisesRegex(RuntimeError, "changed"):
            loss.backward()
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for label in (-100, 17):
            invalid = model.output_stream.tokens(hm.tensor([[label]*5]*2, dtype=hm.int32))
            with self.assertRaises(ValueError):
                model.loss(x, invalid)

    def test_cli_byte_transfer_plan_and_indexed_resume(self):
        common = ["--devices", "cpu", "cpu", "--tensor-parallel", "--steps", 1]
        report = json.loads(run(train_resident.main, *common, "--length", 8, "--checkpoint-blocks"))
        plan = report["placement"]["transfers_per_microbatch"]
        self.assertEqual(report["training_upload_bytes"], plan["upload_bytes"])
        self.assertEqual(report["training_download_bytes"], plan["download_bytes"])
        run(train_indexed.main, *common, "--out", self.root, "--eval-batches", 1)
        with self.assertRaises(SystemExit):
            run(train_indexed.main, "--out", self.root, "--resume", "--steps", 1)
        run(train_indexed.main, *common, "--out", self.root, "--resume", "--export")
        self.assertEqual(verify_indexed.verify(self.root)["step"], 2)
        cfg = hm.nn.DecoderConfig(**json.loads((self.root/"plan.json").read_text())["config"])
        hm.nn.CausalLM(cfg).load_state_dict(hm.load(self.root/"model.safetensors"))
