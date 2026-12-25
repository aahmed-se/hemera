"""Next-token modeling, stochastic training and reproducible resumption."""
from pathlib import Path
import math
import tempfile
import unittest

import hemera as hm
from hemera import nn


def tiny(**overrides):
    opts = dict(vocab_size=6, width=8, heads=2, kv_heads=1, context_length=4, layers=1, hidden=16)
    return nn.CausalLM(nn.DecoderConfig(**(opts | overrides)))


class Training(unittest.TestCase):
    def test_scalar_value_and_backward_share_the_evaluation(self):
        x = nn.Parameter([2, 3])
        self.assertEqual(x.square().sum().backward_and_item(), 13)
        self.assertEqual(x.grad.tolist(), [4, 6])
        with self.assertRaises(ValueError):
            x.backward_and_item()

    def test_global_norm_and_nonfinite(self):
        p, q = nn.Parameter(3), nn.Parameter(4)
        ((p.square() + q.square()) / 2).backward()
        self.assertEqual(nn.clip_grad_norm_([p, q, p], 1), 5)
        self.assertAlmostEqual(p.grad.item(), 0.6, places=5)
        self.assertAlmostEqual(q.grad.item(), 0.8, places=5)
        before = p.grad.item()
        q.zero_grad()
        (q * float("nan")).backward()
        with self.assertRaisesRegex(ValueError, "non-finite"):
            nn.clip_grad_norm_([p, q], 0.5)
        self.assertEqual(p.grad.item(), before)

    def test_adamw_decays_only_used_parameters(self):
        p, q = nn.Parameter(2), nn.Parameter(3)
        (p * 0).backward()
        opt = hm.optim.AdamW([p, q], lr=0.1, weight_decay=0.5)
        opt.step()
        self.assertAlmostEqual(p.item(), 1.9, places=6)
        self.assertEqual(q.item(), 3)
        self.assertNotIn(q, opt.moments)
        with self.assertRaises(ValueError):
            hm.optim.AdamW([p], weight_decay=-1)

    def test_dropout_reuses_mask_and_eval_recurses(self):
        model = nn.Sequential(nn.Dropout(0.5))
        hm.manual_seed(11)
        x = hm.ones(64, requires_grad=True)
        y = model(x)
        self.assertEqual(set(y.tolist()), {0, 2})
        y.sum().backward()
        self.assertEqual(y.tolist(), x.grad.tolist())
        self.assertIs(model.eval()(x), x)
        self.assertFalse(model[0].training)
        model.train()
        self.assertTrue(model[0].training)
        self.assertEqual(nn.Dropout(1)(x).sum().item(), 0)

    def test_resume_restores_adamw_config_and_dropout_rng(self):
        x = hm.tensor([[1, 2, 3, 4]])
        y = hm.tensor([[2, 3, 4, 5]])

        def update(net, opt):
            opt.zero_grad()
            loss = net.loss(x, y)
            loss.backward()
            nn.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            return loss.item()

        hm.manual_seed(89)
        model = tiny(dropout=0.2)
        opt = hm.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.07)
        update(model, opt)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "resume.json")
            hm.save_checkpoint(path, model, opt, epoch=3)
            expected = update(model, opt)
            restored = tiny(dropout=0.2)
            other = hm.optim.AdamW(restored.parameters())
            with self.assertRaisesRegex(ValueError, "configuration"):
                hm.load_checkpoint(path, tiny(dropout=0.1))
            self.assertEqual(hm.load_checkpoint(path, restored, other), 3)
            self.assertEqual(other.weight_decay, 0.07)
            self.assertEqual(expected, update(restored, other))
            for a, b in zip(model.parameters(), restored.parameters(), strict=True):
                self.assertEqual(a.tolist(), b.tolist())


class Language(unittest.TestCase):
    def test_token_batches_on_disk_and_in_memory(self):
        raw = "Voilà, Καλημέρα! 你好.".encode()
        self.assertEqual(hm.ByteTokenizer.decode(hm.ByteTokenizer.encode(raw.decode())), raw.decode())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "text")
            path.write_bytes(raw)
            kwargs = dict(batch_size=3, context_length=5, seed=42)
            x, y = hm.ByteCorpus(path, **kwargs).batch(11)
            u, v = hm.ByteCorpus(raw, **kwargs).batch(11)
            self.assertEqual((x.tolist(), y.tolist()), (u.tolist(), v.tolist()))
            for a, b in zip(x.tolist(), y.tolist()):
                self.assertEqual(a[1:], b[:-1])
            with self.assertRaises(ValueError):
                hm.ByteCorpus(b"12345", **kwargs)

    def test_masked_token_loss_and_gradcheck(self):
        x = hm.tensor([[[10000, 10000], [100, -100]]], requires_grad=True)
        loss = nn.token_cross_entropy(x, [[1, -100]])
        loss.backward()
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        self.assertEqual(x.grad.tolist(), [[[0.5, -0.5], [0, 0]]])
        with self.assertRaises(ValueError):
            nn.token_cross_entropy(x, [[-100, -100]]).item()
        with self.assertRaises(ValueError):
            nn.token_cross_entropy(x, [[2, 0]]).item()
        z = hm.randn(2, 3, 4, requires_grad=True)
        self.assertTrue(hm.gradcheck(lambda a: nn.token_cross_entropy(a, [[1, 2, 3], [0, -100, 1]]), z))

    def test_grouped_attention_jacobian_and_mask(self):
        hm.manual_seed(38)
        layer = nn.GroupedQueryAttention(tiny().config)
        x = hm.randn(1, 3, 8, requires_grad=True)
        mask = hm.tensor([[1, 0, 0]])
        self.assertTrue(hm.gradcheck(lambda a: layer(a, key_padding_mask=mask), x))
        self.assertEqual(layer(x, key_padding_mask=mask).tolist()[0][0], [0] * 8)
        layer(x, key_padding_mask=mask).sum().backward()
        self.assertEqual(x.grad.tolist()[0][0], [0] * 8)
        with self.assertRaises(hm.ShapeError):
            layer(x, key_padding_mask=hm.ones(1, 4))

    def test_no_future_leakage_and_tied_weight(self):
        model = tiny(layers=2).eval()
        a = model(hm.tensor([[0, 1, 2, 3]])).tolist()
        b = model(hm.tensor([[0, 1, 5, 4]])).tolist()
        self.assertEqual(a[0][:2], b[0][:2])
        self.assertNotIn("head.weight", model.state_dict())
        self.assertIn("head.weight", tiny(tie_embeddings=False).state_dict())
        with self.assertRaises(hm.ShapeError):
            tiny(kv_heads=3)
        with self.assertRaises(hm.ShapeError):
            tiny(width=6)
        with self.assertRaises(hm.ShapeError):
            model(hm.ones(1, 5))

    def test_decoder_learns_and_generates(self):
        hm.manual_seed(11)
        net = tiny()
        opt = hm.optim.AdamW(net.parameters(), lr=0.03)
        x = hm.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])
        y = hm.tensor([[2, 3, 4, 5], [3, 4, 5, 0]])
        for _ in range(50):
            opt.zero_grad()
            loss = net.loss(x, y)
            loss.backward()
            nn.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        self.assertLess(loss.item(), 0.05)
        self.assertEqual(net.generate([1, 2], 3), [1, 2, 3, 4, 5])
        self.assertEqual(net.generate([1, 2], 3, eos_id=4), [1, 2, 3, 4])

    def test_sampling_restores_modes_and_is_repeatable(self):
        model = tiny(dropout=0.5)
        model.blocks[0].eval()
        kwargs = dict(temperature=0.8, top_k=3, seed=12)
        self.assertEqual(model.generate([1, 2], 6, **kwargs), model.generate([1, 2], 6, **kwargs))
        self.assertTrue(model.training)
        self.assertFalse(model.blocks[0].training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
