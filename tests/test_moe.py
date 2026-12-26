"""Independent dense oracle, router losses, matrix grouping and decoder training."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from hemera import nn
from mini_gpt import pretrain, score_stream

CFG = nn.DecoderConfig(width=8, hidden=9, heads=2, kv_heads=1, layers=2, context_length=6,
                       vocab_size=21, moe=nn.MoEConfig(experts=4, top_k=2, shared_experts=1))


def dense_reference(layer, x, valid):
    # Evaluate every expert for every token. Freeze the discrete assignments
    # and compare derivatives of each continuous path to sparse execution.
    cfg = layer.config
    logits = layer.router(x)
    probs = logits.softmax()
    selected = []
    for row in logits.tolist():
        order = sorted(range(cfg.experts), key=lambda e: (-row[e], e))
        selected.append([float(e in order[:cfg.top_k]) for e in range(cfg.experts)])
    mask = hm.tensor(selected)
    weights = probs * mask
    if cfg.top_k > 1:
        weights = weights / weights.sum(1, keepdim=True)
    output = x * 0.
    for i, expert in enumerate(layer.experts):
        output = output + expert(x) * weights[:, i:i+1]
    for expert in layer.shared:
        output = output + expert(x)
    flags = valid.reshape(x.shape[0], 1)
    count = flags.sum()
    frequency = (mask * flags).sum(0) / (count * cfg.top_k)
    balance = ((probs * flags).sum(0) / count * frequency).sum() * cfg.experts
    z = (logits.exp().sum(1, keepdim=True).log().square() * flags).sum() / count
    return output, balance * cfg.balance_loss + z * cfg.router_z_loss


class ExpertTests(unittest.TestCase):
    def close(self, a, b, tol=3e-5):
        self.assertEqual(a.shape, b.shape)
        for x, y in zip(a._read(), b._read(), strict=True):
            self.assertTrue(math.isclose(x, y, abs_tol=tol, rel_tol=tol), (x, y))

    def test_invalid_config_shapes(self):
        for kwargs in (dict(experts=0), dict(top_k=5), dict(top_k=False), dict(shared_experts=-1),
                       dict(balance_loss=-1), dict(router_z_loss=math.inf), dict(experts=3.5)):
            with self.assertRaises(ValueError):
                nn.MoEConfig(**kwargs)
        x, w = hm.ones(4, 3), hm.ones(3, 2)
        for counts in ([0], [], [-1, 5], [True, 3], [1.5, 2.5], [0, 3]):
            with self.assertRaises(hm.ShapeError):
                nn.grouped_matmul(x, [w, w], counts)
        with self.assertRaises(hm.ShapeError):
            nn.grouped_matmul(x, [w.T], [4])
        with self.assertRaises(hm.ShapeError):
            nn.grouped_matmul(x, [w, w.T], [3, 1])
        with self.assertRaises(ValueError):
            nn.CausalLM(CFG, checkpoint_blocks=True)
        with self.assertRaises(ValueError):
            hm.plan(CFG, checkpoint_blocks=True)
        with self.assertRaises(hm.ShapeError):
            nn.MoE(4, 3, nn.MoEConfig())(x)

    def test_ragged_grouped_products_and_repeated_weights(self):
        hm.manual_seed(43)
        sizes = [3, 0, 2, 1, 11, 4, 6]
        x = hm.randn(sum(sizes), 5, requires_grad=True)
        ws = [hm.randn(5, 7, requires_grad=True) for _ in sizes]
        ws[2] = ws[0]
        g = hm.randn(sum(sizes), 7)
        expected = []
        pos = 0
        for n, w in zip(sizes, ws):
            if n:
                chunk = x[pos:pos+n] @ w
                expected.extend(chunk.tolist())
                chunk.backward(g[pos:pos+n])
            pos += n
        params = [x, *ws]
        grads = [p.grad if p.grad is not None else hm.zeros(p.shape) for p in params]
        for backend in hm.available_backends():
            with self.subTest(backend=backend), hm.backend(backend):
                for p in params:
                    p.zero_grad()
                result = nn.grouped_matmul(x, ws, sizes)
                self.close(result, hm.tensor(expected))
                result.backward(g)
                for p, ref in zip(params, grads):
                    self.close(p.grad, ref)

    def test_dense_sparse_forward_and_gradient(self):
        for k in (1, 2, 4):
            hm.manual_seed(18)
            layer = nn.MoE(3, 5, nn.MoEConfig(top_k=k, shared_experts=1))
            x = hm.randn(7, 3, requires_grad=True)
            valid = hm.tensor([1., 1., 1., 1., 0., 0., 1.])
            ref, aux = dense_reference(layer, x, valid)
            (ref.square().mean() + aux).backward()
            params = [x, *layer.parameters()]
            grads = [p.grad for p in params]
            for backend in (hm.available_backends() if k == 2 else ["reference"]):
                with self.subTest(backend=backend, top_k=k), hm.backend(backend):
                    for p in params:
                        p.zero_grad()
                    out, info = layer.forward_with_routing(x, valid=valid)
                    self.close(out, ref)
                    self.close(info.auxiliary_loss, aux)
                    self.assertEqual(sum(info.counts.tolist()), k * 5)
                    self.assertAlmostEqual(sum(info.utilization()), 1.)
                    (out.square().mean() + info.auxiliary_loss).backward()
                    for p, expected in zip(params, grads):
                        self.close(p.grad, expected)

    def test_finite_differences(self):
        hm.manual_seed(138)
        layer = nn.MoE(2, 3, nn.MoEConfig(experts=3, top_k=2))
        x = hm.tensor([[0.7, -0.3], [-1.4, 0.5]], requires_grad=True)
        self.assertTrue(hm.gradcheck(layer, x))
        w = hm.randn(2, 3, requires_grad=True)
        self.assertTrue(hm.gradcheck(lambda a, b: nn.grouped_matmul(a, [b, b], [1, 1]), [x, w]))

    def test_ties_empty_experts_and_stability(self):
        layer = nn.MoE(2, 3, nn.MoEConfig())
        layer.router.weight = nn.Parameter([[1000., 0.]] * 4)
        out, stats = layer.forward_with_routing(hm.ones(5, 2))
        self.assertEqual(stats.indices.tolist(), [[0, 1]] * 5)
        self.assertEqual(stats.weights.tolist(), [[0.5, 0.5]] * 5)
        self.assertEqual(stats.counts.tolist(), [5, 5, 0, 0])
        self.assertTrue(math.isfinite(stats.z_loss.item()))
        out.sum().backward()
        for e in layer.experts[2:]:
            for p in e.parameters():
                self.assertEqual(set(p.grad._read()), {0.0})
        _, stats = layer.forward_with_routing(hm.ones(3, 2), valid=hm.zeros(3))
        self.assertEqual(stats.auxiliary_loss.item(), 0.)
        self.assertEqual(sum(stats.utilization()), 0.)

    def test_loss_padding_causality_and_memory(self):
        hm.manual_seed(25)
        self.assertEqual(nn.DecoderConfig(**asdict(CFG)), CFG)
        x = hm.tensor([[1, 3, 2, 6]], dtype=hm.int32)
        y = hm.tensor([[3, 2, 6, -100]], dtype=hm.int32)
        for tied in (True, False):
            cfg = replace(CFG, tie_embeddings=tied)
            model = nn.CausalLM(cfg)
            logits, stats = model.forward_with_routing(x, targets=y)
            ce = nn.token_cross_entropy(logits, y)
            expected = ce.item() + sum(s.auxiliary_loss.item() for s in stats) / cfg.layers
            self.assertAlmostEqual(model.loss(x, y).backward_and_item(), expected, places=5)
            for route in stats:
                self.assertEqual(route.counts.sum().item(), 6.)
            opt = hm.optim.MuonWithAdamW.for_decoder(model)
            for block in model.blocks:
                self.assertIn(block.ffn.router.weight, opt.adamw.params)
                self.assertIn(block.ffn.experts[0].gate.weight, opt.muon.params)
            plan = hm.plan(cfg, optimizer="muon")
            self.assertEqual(plan, hm.plan(model, optimizer=opt))
            self.assertEqual(plan.parameter_count, sum(p.numel() for p in model.parameters()))
            self.assertEqual(plan.parameter_count - plan.active_parameter_count, 2 * 2 * 3 * 9 * 8)
            model.eval()
            with hm.no_grad():
                self.close(model.loss(x, y), ce)
                self.close(model(x)[:, :3], model(x[:, :3]))
            opt.step()
            self.assertEqual(len(model.generate([1], 2)), 3)

    def test_mini_resume(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()):
            a, b = Path(root) / "split", Path(root) / "full"
            args = ["--preset", "moe", "--optimizer", "muon", "--shared-experts", "1",
                    "--expert-hidden", "12", "--pack", "--accumulate", "2"]
            pretrain.main(["--out", str(a), "--steps", "2", *args])
            pretrain.main(["--out", str(a), "--steps", "1", "--resume"])
            pretrain.main(["--out", str(b), "--steps", "3", *args])
            for name in ("model.safetensors", "trainer.safetensors", "plan.json"):
                self.assertEqual((a/name).read_bytes(), (b/name).read_bytes())
            self.assertTrue(math.isfinite(score_stream.evaluate(a)[1]))
