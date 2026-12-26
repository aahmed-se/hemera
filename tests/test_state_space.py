"""Reference equations, gradients and end-to-end checks for the host state-space decoder."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from hemera import nn


class StateSpace(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(56)
        self.cfg = nn.HybridConfig(vocab_size=13, width=8, hidden=13, heads=2, kv_heads=1,
                                   expand=2, kernel_size=4, state_size=3, context_length=10)
        self.ids = hm.tensor([[2, 3, 5, 1, 2, 4], [6, 9, 2, 3, 1, 7]], dtype=hm.int32)

    def close(self, x, y, tol=2e-5, msg=""):
        self.assertEqual(x.shape, y.shape)
        for a, b in zip(x._read(), y._read(), strict=True):
            self.assertTrue(math.isclose(a, b, abs_tol=tol, rel_tol=tol), f"{msg} {a} vs {b}")

    def test_scan_scalar_oracle(self):
        args = (hm.randn(2, 4, 3), hm.randn(2, 4, 3).sigmoid(), -hm.randn(3, 2).exp(),
                hm.randn(2, 4, 2), hm.randn(2, 4, 2), hm.randn(3), hm.randn(2, 3, 2))
        y, last = nn.selective_scan(*args)
        x, dt, a, b, c, d, h = (v.tolist() for v in args)
        output = []
        for row in range(2):
            sequence = []
            for step in range(4):
                values = []
                for channel in range(3):
                    u, delta = x[row][step][channel], dt[row][step][channel]
                    state = h[row][channel]
                    for j in range(2):
                        state[j] = math.exp(delta * a[channel][j]) * state[j] + delta * u * b[row][step][j]
                    values.append(d[channel] * u + sum(v*w for v, w in zip(state, c[row][step])))
                sequence.append(values)
            output.append(sequence)
        self.close(y, hm.tensor(output))
        self.close(last, hm.tensor(h))
        default, _ = nn.selective_scan(*args[:-1])
        explicit, _ = nn.selective_scan(*args[:-1], hm.zeros(2, 3, 2))
        self.close(default, explicit, 0)

    def test_scan_gradcheck_outputs_and_final_state(self):
        args = [hm.randn(*shape, requires_grad=True) * 0.3
                for shape in ((2, 2, 2), (2, 2, 2), (2, 2), (2, 2, 2), (2, 2, 2), (2,), (2, 2, 2))]
        for idx in (0, 1):
            self.assertTrue(hm.gradcheck(lambda *xs: nn.selective_scan(*xs)[idx], args))
        # Decay can underflow to zero. Reverse mode must never divide by it.
        val = hm.ones(1, 2, 1, requires_grad=True)
        y, state = nn.selective_scan(val, val, hm.tensor([[-200.]]), val, val, hm.ones(1))
        (y.sum() + state.sum()).backward()
        self.assertEqual(val.grad.tolist(), [[[5.], [8.]]])

    def test_invalid_dimensions_and_layout(self):
        with self.assertRaises(hm.ShapeError):
            nn.selective_scan(hm.ones(1, 2, 3), hm.ones(1, 3, 2), hm.ones(3, 2),
                              hm.ones(1, 2, 2), hm.ones(1, 2, 2), hm.ones(3))
        with self.assertRaises(hm.ShapeError):
            nn.Mamba(3).forward_chunk(hm.randn(2, 3, 3), nn.MambaState(hm.ones(2, 6, 16), None))
        for opts in (dict(width=True), dict(kernel_size=0), dict(dt_rank=-1), dict(state_size=0)):
            with self.assertRaises(ValueError):
                nn.Mamba(**{"width": 4, **opts})
        for layout in ((), ("attention",), ("ssm", "unknown"), "ssm"):
            with self.assertRaises(ValueError):
                replace(self.cfg, layout=layout)
        with self.assertRaises(hm.ShapeError):
            replace(self.cfg, width=7)
        model = nn.HybridLM(self.cfg)
        _, s = model.forward_chunk(self.ids)
        for invalid in (replace(s, position=3), replace(s, layers=s.layers[::-1]), replace(s, layers=())):
            with self.assertRaises(hm.ShapeError):
                model.forward_chunk(self.ids[:, :1], invalid)
        with self.assertRaises(hm.ShapeError):
            model.forward_chunk(self.ids, s)

    def test_mixer_input_jacobian_and_graph_compile(self):
        mixer = nn.Mamba(3, 2, expand=1, kernel_size=2)
        x = hm.randn(1, 3, 3, requires_grad=True)
        self.assertTrue(hm.gradcheck(mixer, x))
        compiled = hm.compile(mixer)
        for inputs in (x, x * 0.2):
            self.close(compiled(inputs), mixer(inputs))
        compiled(x).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(all(p.grad is not None for p in mixer.parameters()))

    def test_attached_chunks_match_every_gradient(self):
        for layout, kernel in ((("ssm",), 1), (("ssm", "attention", "ssm"), 4)):
            model = nn.HybridLM(replace(self.cfg, layout=layout, kernel_size=kernel))
            x = self.ids
            y = model(x)
            y.square().mean().backward()
            reference = {k: p.grad.detach() for k, p in model.named_parameters()}
            model.zero_grad()
            state, loss = None, 0
            for i, j in ((0, 2), (2, 3), (3, 6)):
                part, state = model.forward_chunk(x[:, i:j], state)
                self.close(part, y[:, i:j])
                loss = loss + part.square().sum() / y.numel()
            loss.backward()
            for k, p in model.named_parameters():
                self.close(p.grad, reference[k], tol=3e-6, msg=k)

    def test_detach_cuts_both_convolution_and_state_gradients(self):
        mixer = nn.Mamba(3, 2, kernel_size=4)
        first = hm.randn(1, 2, 3, requires_grad=True)
        _, state = mixer.forward_chunk(first)
        last = hm.randn(1, 2, 3, requires_grad=True)
        y, _ = mixer.forward_chunk(last, state.detach())
        y.sum().backward()
        self.assertIsNone(first.grad)
        z, _ = mixer.forward_chunk(last, state)
        self.close(y, z)
        z.sum().backward()
        self.assertTrue(any(first.grad._read()))

    def test_fixed_recurrent_memory_and_incremental_kv(self):
        for layout in (("ssm", "ssm"), ("attention", "ssm")):
            cfg = replace(self.cfg, layout=layout, tie_embeddings=False)
            model = nn.HybridLM(cfg).eval()
            with hm.no_grad():
                reference = model(self.ids)
                state = None
                for t in range(6):
                    part, state = model.forward_chunk(self.ids[:, t:t+1], state)
                    self.close(part, reference[:, t:t+1])
                    self.assertEqual(state.position, t+1)
                    recurrent = 2 * 16 * (3 + 3) * 4
                    kv = 2 * 2 * (t+1) * 4 * 4
                    self.assertEqual(state.nbytes, layout.count("ssm")*recurrent + layout.count("attention")*kv)
                if "attention" not in layout:
                    for _ in range(10):
                        _, state = model.forward_chunk(self.ids, state)
                        self.assertEqual(state.nbytes, 2 * recurrent)
                        for layer in state.layers:
                            self.assertEqual(layer.recurrent.storage_nbytes, layer.recurrent.nbytes)
                            self.assertEqual(layer.history.storage_nbytes, layer.history.nbytes)

    def test_causality_and_greedy_cache(self):
        model = nn.HybridLM(self.cfg)
        ids = self.ids[:1]
        self.close(model(ids)[:, :3], model(ids[:, :3]))
        expected = [1, 3, 9]
        for _ in range(5):
            scores = model(hm.tensor([expected]))[0, -1].tolist()
            expected.append(max(range(len(scores)), key=scores.__getitem__))
        self.assertEqual(model.generate(expected[:3], 5), expected)
        self.assertTrue(model.training)
        self.assertEqual(model.generate(expected[:3], 5, eos_id=expected[3]), expected[:4])
        with self.assertRaises(hm.ShapeError):
            model.generate(expected, 4)
        self.assertTrue(model.training)

    def test_batch_cancellation_reuse_long_prompt_and_weight_guard(self):
        model = nn.HybridLM(replace(self.cfg, layout=("ssm",))).eval()
        prompt = list(range(10)) * 3
        expected = model.generate(prompt, 4)
        with model.batcher(max_sequences=2, max_batch_tokens=3) as batch:
            a = batch.submit(prompt, 4)
            b = batch.submit([3, 1, 4], 5)
            self.assertEqual(batch.step(), [])
            self.assertTrue(batch.cancel(b))
            c = batch.submit([6], 2)
            results = {a: [], c: []}
            while batch:
                for event in batch.step():
                    results[event.request_id].append(event.token_id)
            self.assertEqual(results[a], expected[-4:])
            self.assertEqual(results[c], model.generate([6], 2)[-2:])
            self.assertEqual(batch.stats.window_replays, 0)
            self.assertEqual(batch.cache.used_units, 0)
            self.assertEqual(batch.cache.nbytes, 0)
            batch.submit([1], 2)
            model.load_state_dict(model.state_dict())
            with self.assertRaises(RuntimeError):
                batch.step()

    def test_optimizer_and_checkpoint_round_trip(self):
        model = nn.HybridLM(self.cfg)
        optimizer = hm.optim.AdamW(model.parameters(), lr=0.015)
        def update(net, opt):
            net.zero_grad()
            loss = net.loss(self.ids[:, :-1], self.ids[:, 1:]).backward_and_item()
            opt.step()
            return loss
        first = update(model, optimizer)
        for _ in range(10):
            final = update(model, optimizer)
        self.assertLess(final, first * 0.85)
        with TemporaryDirectory() as root:
            path = Path(root) / "step.json"
            hm.save_checkpoint(path, model, optimizer, epoch=11)
            restored = nn.HybridLM(nn.HybridConfig(**self.cfg.to_dict()))
            other = hm.optim.AdamW(restored.parameters(), lr=0.015)
            self.assertEqual(hm.load_checkpoint(path, restored, other), 11)
            self.assertEqual(update(model, optimizer), update(restored, other))
            for a, b in zip(model.parameters(), restored.parameters(), strict=True):
                self.close(a, b, 0)
            with self.assertRaisesRegex(ValueError, "configuration"):
                hm.load_checkpoint(path, nn.HybridLM(replace(self.cfg, context_length=12)))

    def test_starter_uneven_chunks_and_resume(self):
        from mini_gpt import train_hybrid
        model = nn.HybridLM(self.cfg)
        x, y = self.ids[:, :-1], self.ids[:, 1:]
        self.close(train_hybrid.chunk_loss(model, x, y, 2), model.loss(x, y))
        with TemporaryDirectory() as root, redirect_stdout(StringIO()):
            path = Path(root) / "half.json"
            whole = Path(root) / "whole.json"
            opts = ["--steps", "1", "--checkpoint", str(path)]
            train_hybrid.main(opts)
            report = train_hybrid.main(opts + ["--resume"])
            self.assertEqual(report["step"], 2)
            self.assertLess(report["max_logit_error"], 2e-5)
            train_hybrid.main(["--steps", "2", "--checkpoint", str(whole)])
            self.assertEqual(whole.read_bytes(), path.read_bytes())
            with self.assertRaisesRegex(ValueError, "metadata"):
                train_hybrid.main(opts + ["--resume", "--chunk-size", "2"])

    def test_indexed_trainer_can_resume(self):
        with TemporaryDirectory() as root:
            tokens = Path(root) / "tiny.hmt"
            hm.prepare_tokens(tokens, ["abc" * 10])
            def trainer():
                data = hm.TokenDataset(tokens, context_length=4, batch_size=1)
                net = nn.HybridLM(replace(self.cfg, vocab_size=256))
                return hm.Trainer(net, hm.optim.AdamW(net.parameters()), data)
            first = trainer()
            first.train(2)
            path = Path(root) / "step.safetensors"
            first.save(path)
            second = trainer()
            second.load(path)
            self.assertEqual(first.train(1), second.train(1))


if __name__ == "__main__":
    unittest.main()
