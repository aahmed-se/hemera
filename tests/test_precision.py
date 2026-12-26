"""Precision capture, retry safety, attention replay and numerical regressions."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import nn
from mini_gpt import pretrain
from mini_gpt.model import CONFIG

DEVICES = ["cpu", *(d for d in ("metal", "webgpu") if d in hm.available_backends())]


class Precision(unittest.TestCase):
    def close(self, a, b, tol=3e-5):
        self.assertEqual(a.shape, b.shape)
        for x, y in zip(a._read(), b._read(), strict=True):
            self.assertTrue(math.isclose(x, y, rel_tol=tol, abs_tol=tol), (x, y))

    def test_online_cross_tile_masked_gqa_and_repeated_backward(self):
        hm.manual_seed(83)
        q, k, v = [hm.randn(*shape, requires_grad=True) for shape in
                   ((2, 2, 1, 73, 8), (2, 1, 1, 131, 8), (1, 1, 2, 131, 5))]
        mask = hm.tensor([[i < 64 or i % 7 == 0 for i in range(131)], [True] * 131], dtype=hm.bool)
        grad = hm.randn(2, 2, 2, 73, 5)
        for causal in (False, True):
            def run(mode):
                for x in (q, k, v):
                    x.zero_grad()
                out = nn.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                                       key_padding_mask=mask, implementation=mode)
                out.backward(grad)
                out.backward(grad)
                return out, q.grad, k.grad, v.grad
            ref = run("dense")
            for mode in ("online", "auto"):
                for a, b in zip(run(mode), ref, strict=True):
                    self.close(a, b)

    def test_online_late_peak_and_jacobian(self):
        keys = hm.tensor([[0.]] * 128 + [[100.]])
        x = hm.ones(35, 1, requires_grad=True)
        y = nn.scaled_dot_product_attention(x, keys, keys, implementation="online")
        self.assertAlmostEqual(y.mean().backward_and_item(), 100.)
        q = hm.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        self.assertTrue(hm.gradcheck(lambda t: nn.scaled_dot_product_attention(t, t, t, implementation="online"), q))

    def test_online_budget_and_long_inputs(self):
        cfg = replace(CONFIG, context_length=4096)
        plan = hm.plan(cfg)
        self.assertEqual(plan.attention_score_bytes, 32 * 64 * 8)
        self.assertEqual(plan.attention_score_bytes, hm.plan(cfg, sequence_length=256).attention_score_bytes)
        self.assertEqual(hm.plan(replace(cfg, attention="streaming")).attention_score_bytes, 32 * 4096 * 8)
        # The dense 4097 x 4097 product exceeds the per-tensor element ceiling.
        x = hm.ones(4097, 1, requires_grad=True)
        y = nn.scaled_dot_product_attention(x, x, x, is_causal=True, implementation="online")
        self.assertAlmostEqual(y.mean().backward_and_item(), 1., places=5)
        self.assertAlmostEqual(x.grad.sum().item(), 1., places=5)

    def test_checkpoint_replay_and_mixed_decoder(self):
        ids = hm.tensor([[1, 2, 3, 4], [2, 4, 5, 6]], dtype=hm.int32)
        for precision in ("bfloat16", "float16"):
            def compute(replay, unfused=False):
                hm.manual_seed(3)
                model = nn.CausalLM(replace(CONFIG, dropout=0., attention="online"), checkpoint_blocks=replay)
                with hm.autocast(precision):
                    loss = model.loss(ids, ids, key_padding_mask=hm.zeros(ids.shape) if unfused else None)
                value = loss.backward_and_item()
                return [hm.tensor(value), *(p.grad for p in model.parameters())]
            baseline = compute(False)
            for a, b in zip(compute(True), baseline, strict=True):
                self.close(a, b, 0.)
            for a, b in zip(compute(False, True), baseline, strict=True):
                self.close(a, b, 8e-5)

    def test_grouped_mixed_capture(self):
        for dtype in (hm.float16, hm.bfloat16):
            x = hm.tensor([[1.001], [0.333]], requires_grad=True)
            w = hm.tensor([[0.3456]], requires_grad=True)
            with hm.autocast(dtype):
                out = nn.grouped_matmul(x, [w, w], [1, 1], transpose_right=True)
            out.sum().backward()
            expected = x.to(dtype).to(hm.float32) * w.to(dtype).to(hm.float32)
            self.close(out, expected, 1e-7)
            self.assertAlmostEqual(w.grad.item(), x.to(dtype).sum().item(), places=6)

    def test_scaler_unscale_clip_growth_and_invalid_state(self):
        x = hm.tensor([3., 4.], requires_grad=True)
        opt = hm.optim.SGD([x], lr=1.)
        scaler = hm.GradScaler(128, growth_interval=1)
        self.assertEqual(scaler.backward(x.square().sum(), weight=0.5), 25.)
        self.assertTrue(scaler.step(opt, max_grad_norm=1.))
        self.close(x, hm.tensor([2.4, 3.2]))
        self.assertEqual(scaler.scale, 256.)
        original = scaler.state_dict()
        with self.assertRaises(ValueError):
            scaler.load_state_dict(dict(original, successes=1))
        self.assertEqual(scaler.state_dict(), original)
        for bad in (0, False, math.nan, math.inf):
            with self.assertRaises(ValueError):
                hm.GradScaler(bad)

    def test_overflow_atomic_across_optimizer_groups(self):
        x, b = hm.ones(1, 1, requires_grad=True), hm.ones(1, requires_grad=True)
        opt = hm.optim.MuonWithAdamW([x], [b])
        scaler = hm.GradScaler(32.)
        scaler.backward(x.sum() + b.sum())
        b._node.grad[0] = math.inf
        self.assertFalse(scaler.step(opt))
        self.assertEqual((x.item(), b.item(), scaler.scale, scaler.overflows), (1., 1., 16., 1))
        self.assertIsNone(x.grad)
        self.assertIsNone(b.grad)
        self.assertFalse(opt.muon.velocity or opt.adamw.moments)

    def test_retry_preserves_cursor_rng_and_schedule(self):
        def run(inject):
            hm.manual_seed(78)
            model = nn.CausalLM(replace(CONFIG, dropout=0.2))
            opt = hm.optim.AdamW(model.parameters())
            data = hm.StreamingDataset(lambda: iter(["abcd", "efgh", "ijkl", "mnop"]),
                                       batch_size=1, context_length=4, source_id="retry")
            scaler = hm.GradScaler(64 if inject else 32)
            trainer = hm.Trainer(model, opt, data, accumulation_steps=2, precision="float16",
                                 scaler=scaler, schedule=hm.LRSchedule(0.001, 10, 2))
            step = scaler.step
            def overflow(*args, **kwargs):
                if inject and not scaler.overflows:
                    model.embedding.weight._node.grad[0] = math.inf
                return step(*args, **kwargs)
            with patch.object(scaler, "step", side_effect=overflow):
                losses = trainer.train(1)
            self.assertEqual(scaler.overflows, int(inject))
            self.assertEqual(trainer.memory_plan().precision, hm.float16)
            return (losses, trainer.step, trainer.batch, trainer.tokens, opt.lr,
                    [p._read() for p in model.parameters()], hm.randn(4)._read())
        self.assertEqual(run(False), run(True))

    def test_cli_exact_resume_with_precision_and_replay(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            for name, cfg in [("float16", ["--checkpoint-blocks"]), ("bfloat16", ["--preset", "moe"])]:
                out, full = Path(tmp) / name, Path(tmp) / (name + "-full")
                args = ["--precision", name, "--attention", "online", "--optimizer", "muon", "--pack",
                        "--accumulate", "2", *cfg]
                pretrain.main(["--out", str(out), "--steps", "2", *args])
                pretrain.main(["--out", str(out), "--steps", "1", "--resume"])
                pretrain.main(["--out", str(full), "--steps", "3", *args])
                for file in ("model.safetensors", "trainer.safetensors", "plan.json"):
                    self.assertEqual((out/file).read_bytes(), (full/file).read_bytes())

    def test_stream_rounding_and_fp32_adjoints(self):
        host = hm.tensor([[1.001, 1.025, 0.1234, -0.1234, 0.99999]])
        for device in DEVICES:
            for dtype in (hm.float16, hm.bfloat16):
                with self.subTest(device=device, dtype=dtype), hm.Stream(device) as s:
                    x = s.parameter(host)
                    ref = host.to(dtype).to(hm.float32)
                    with hm.autocast(dtype):
                        y = x.matmul(x, transpose_right=True)
                        y.backward()
                    self.assertEqual(s.stats.downloads, 0)
                    self.close(y.cpu(), ref @ ref.T)
                    self.close(x.grad.cpu(), 2 * ref, 1e-7)
                    self.assertEqual(x.grad.dtype, hm.float32)
                    self.close(x.cpu(), host, 0.)

    def test_stream_attention_forward_backward_and_no_dense_scores(self):
        hm.manual_seed(15)
        inputs = [hm.randn(*dims, requires_grad=True) for dims in ((39, 8), (73, 8), (73, 5))]
        grad = hm.randn(39, 5)
        ref = nn.scaled_dot_product_attention(*inputs, is_causal=True, implementation="dense")
        ref.backward(grad)
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device, max_pending=4) as stream:
                x = [stream.parameter(t.detach()) for t in inputs]
                with patch.object(stream, "_new", wraps=stream._new) as alloc:
                    y = nn.scaled_dot_product_attention(*x, is_causal=True)
                    y.backward(stream.upload(grad))
                    stream.synchronize()
                self.assertNotIn((39, 73), [call.args[0] for call in alloc.call_args_list])
                self.assertEqual(stream.stats.downloads, 0)
                self.close(y.cpu(), ref)
                for p, t in zip(x, inputs, strict=True):
                    self.close(p.grad.cpu(), t.grad)
