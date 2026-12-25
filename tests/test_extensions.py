"""Data, checkpoint, convolution, transformer and backend regression tests."""
import json
from pathlib import Path
import tempfile
import unittest

import hemera as hm
from hemera import nn


class DataAndState(unittest.TestCase):
    def test_loader_epoch_and_tail(self):
        ds = hm.TensorDataset([[i, -i] for i in range(7)], list(range(7)))
        self.assertEqual(ds[-1][0].tolist(), [6, -6])
        loader = hm.DataLoader(ds, batch_size=3, shuffle=True, seed=32)

        def epoch():
            order = []
            for x, y in loader:
                self.assertEqual(x.tolist(), [[i, -i] for i in y.tolist()])
                order.extend(y.tolist())
            return order

        self.assertEqual(len(loader), 3)
        first = epoch()
        self.assertEqual(sorted(first), list(range(7)))
        self.assertNotEqual(first, epoch())
        loader.set_epoch(0)
        self.assertEqual(first, epoch())
        self.assertEqual(len(list(hm.DataLoader(ds, 3, drop_last=True))), 2)
        with self.assertRaises(ValueError):
            hm.TensorDataset([[1]], [1, 2])
        with self.assertRaises(ValueError):
            hm.DataLoader(ds, 0)

    def test_portable_model_and_training_resume(self):
        for factory in [lambda ps: hm.optim.Adam(ps, 0.01, (0.85, 0.95)),
                        lambda ps: hm.optim.SGD(ps, 0.03, momentum=0.8)]:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp, "state.json")
                model = nn.Linear(2, 1)
                opt = factory(model.parameters())
                x = hm.tensor([[1, -1], [0.5, 1]])

                def step(net, optim):
                    optim.zero_grad()
                    net(x).square().mean().backward()
                    optim.step()

                step(model, opt)
                hm.save(model.state_dict(), path)
                other = nn.Linear(2, 1)
                other.load_state_dict(hm.load(path))
                self.assertEqual(other(x).tolist(), model(x).tolist())
                hm.save_checkpoint(path, model, opt, epoch=7)
                step(model, opt)
                loaded = factory(other.parameters())
                loaded.lr = 0.99
                self.assertEqual(hm.load_checkpoint(path, other, loaded), 7)
                step(other, loaded)
                self.assertEqual(other(x).tolist(), model(x).tolist())

    def test_checkpoint_failures_are_atomic(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "state.json")
            a, b = nn.Linear(2, 1), nn.Linear(2, 1)
            opt = hm.optim.Adam(b.parameters())
            before = b.weight.tolist()
            hm.save_checkpoint(path, a, hm.optim.Adam(a.parameters()))
            record = json.loads(path.read_text())
            record["optimizer"]["slots"][0] = [[0], [0], 1]
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                hm.load_checkpoint(path, b, opt)
            self.assertEqual(before, b.weight.tolist())
            self.assertFalse(opt.moments)
            record["tensors"].append(record["tensors"][0])
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                hm.load(path)
            original = path.read_bytes()
            with self.assertRaises(ValueError):
                hm.save({"x": hm.tensor(float("nan"))}, path)
            self.assertEqual(original, path.read_bytes())


class Vision(unittest.TestCase):
    def test_conv_and_pool_gradcheck(self):
        hm.manual_seed(59)
        x = hm.randn(2, 1, 3, 3, requires_grad=True)
        w = hm.randn(2, 1, 2, 2, requires_grad=True)
        b = hm.randn(2, requires_grad=True)

        def objective(x, w, b):
            y = nn.conv2d(x, w, b, padding=1, stride=2)
            return nn.avg_pool2d(y, 2).mean() + nn.max_pool2d(y, 2).mean()

        self.assertTrue(hm.gradcheck(objective, (x, w, b)))
        with self.assertRaises(ValueError):
            nn.max_pool2d(x, 4)

    def test_overlap_tie_and_padding(self):
        x = hm.tensor([[[[1, 2, 3], [4, 9, 5], [6, 7, 8]]]], requires_grad=True)
        nn.MaxPool2d(2, stride=1)(x).sum().backward()
        self.assertEqual(x.grad.reshape(-1).tolist(), [0, 0, 0, 0, 4, 0, 0, 0, 0])
        ones = hm.ones(1, 1, 2, 2, requires_grad=True)
        nn.max_pool2d(ones, 2).backward()
        self.assertEqual(ones.grad.reshape(-1).tolist(), [1, 0, 0, 0])
        self.assertEqual(nn.AvgPool2d(2, 1, 1)(ones).reshape(-1).tolist(),
                         [0.25, 0.5, 0.25, 0.5, 1, 0.5, 0.25, 0.5, 0.25])

    def test_train_conv(self):
        hm.manual_seed(13)
        model = nn.Sequential(nn.Conv2d(1, 3, 2), nn.Tanh(), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(3, 1))
        x = hm.tensor([[[[i] * 3] * 3] for i in [-1, 1]])
        y = hm.tensor([[0], [1]])
        opt = hm.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(45):
            opt.zero_grad()
            loss = nn.BCEWithLogitsLoss()(model(x), y)
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.04)


class Attention(unittest.TestCase):
    def test_embedding_index_validation(self):
        embedding = nn.Embedding(4, 3)
        embedding([[1, 2, 1]]).sum().backward()
        self.assertEqual(embedding.weight.grad.tolist(), [[0]*3, [2]*3, [1]*3, [0]*3])
        for bad in ([-1], [4], [1.5]):
            with self.assertRaises(ValueError):
                embedding(bad).tolist()

    def test_causal_and_normalization_jacobians(self):
        hm.manual_seed(34)
        x = hm.randn(1, 3, 4, requires_grad=True)
        layer = nn.TransformerEncoderLayer(4, 2)
        self.assertTrue(hm.gradcheck(lambda a: layer(a, is_causal=True), x))
        y = layer(x)
        self.assertEqual(y.shape, (1, 3, 4))
        for v in y.mean(-1).tolist()[0]:
            self.assertAlmostEqual(v, 0, places=5)
        y.relu().sum().backward()
        self.assertTrue(all(p.grad is not None for p in layer.parameters()))

    def test_masked_future_cannot_influence_past(self):
        for mode in hm.available_backends():
            with self.subTest(mode=mode), hm.backend(mode):
                x = hm.zeros(1, 2, 1)
                v = hm.tensor([[[2], [6]]], requires_grad=True)
                y = nn.scaled_dot_product_attention(x, x, v, is_causal=True)
                self.assertEqual(y.tolist(), [[[2], [4]]])
                y.backward([[[1], [0]]])
                self.assertEqual(v.grad.tolist(), [[[1], [0]]])

    def test_multihead_split_and_merge(self):
        x = hm.ones(2, 3, 4)
        layer = nn.MultiheadAttention(4, 2, batch_first=False)
        out, weights = layer(x, x, x, is_causal=True)
        self.assertEqual(out.shape, (2, 3, 4))
        self.assertEqual(weights.shape, (3, 2, 2))
        self.assertEqual(weights.tolist()[0][0], [1, 0])
        with self.assertRaises(ValueError):
            nn.MultiheadAttention(5, 2)


if __name__ == "__main__":
    unittest.main()
