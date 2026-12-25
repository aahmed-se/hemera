"""Standard-library regression tests, including finite differences."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from array import array
import math

import hemera as hm
from hemera import nn, _native


class Engine(unittest.TestCase):
    def test_repeated_parent_accumulation(self):
        x = hm.tensor([2, 3], requires_grad=True)
        loss = (x * x + x).sum()
        self.assertEqual(loss.item(), 18.0)
        loss.backward()
        self.assertEqual(x.grad.tolist(), [5., 7.])
        loss.backward()
        self.assertEqual(x.grad.tolist(), [10., 14.])
        x.zero_grad()
        self.assertIsNone(x.grad)

    def test_bias_and_product(self):
        for mode in hm.available_backends():
            with self.subTest(mode=mode), hm.backend(mode):
                w = hm.tensor([[0]], requires_grad=True)
                b = hm.tensor([0], requires_grad=True)
                x = hm.tensor([[1], [2]])
                loss = nn.mse_loss(x @ w + b, hm.tensor([[3], [5]]))
                loss.backward()
                self.assertEqual((loss.item(), w.grad.item(), b.grad.item()), (17, -13, -8))
                self.assertIsNone(x.grad)
                hm.optim.SGD([w, b], 0.1).step()
                self.assertAlmostEqual(w.item(), 1.3, places=5)
                self.assertEqual(loss.item(), 17)
                with self.assertRaises(RuntimeError):
                    loss.backward()

    def test_axis_reductions_and_broadcasting(self):
        a = hm.tensor([[1], [2]], requires_grad=True)
        b = hm.tensor([1, 2, 3], requires_grad=True)
        y = a * b
        self.assertEqual(y.sum(0).tolist(), [3, 6, 9])
        self.assertEqual(y.mean(1).tolist(), [2, 4])
        self.assertEqual(y.sum(-1, keepdim=True).shape, (2, 1))
        self.assertEqual(y.T.tolist(), [[1, 2], [2, 4], [3, 6]])
        y.sum(1).sum().backward()
        self.assertEqual(a.grad.tolist(), [[6], [6]])
        self.assertEqual(b.grad.tolist(), [3, 3, 3])

    def test_finite_differences(self):
        def f(x):
            y = x @ hm.tensor([[0.2, -1], [0.6, 0.5]])
            z = (y.tanh() + y.sigmoid()).square()
            return (z / (2 + y.exp())).mean()

        start = [0.5, -0.8, -1.0, 0.1]
        x = hm.tensor([start[:2], start[2:]], requires_grad=True)
        f(x).backward()
        eps = 0.002
        for i in range(4):
            def value(offset):
                v = start[:]
                v[i] += offset
                return f(hm.tensor([v[:2], v[2:]])).item()
            estimate = (value(eps) - value(-eps)) / (2 * eps)
            self.assertAlmostEqual(x.grad.tolist()[i // 2][i % 2], estimate, delta=0.00015)

    def test_stable_cross_entropy(self):
        x = hm.tensor([[10000, 10000], [-9999, -9999]], requires_grad=True)
        loss = nn.cross_entropy(x, [0, 1])
        self.assertAlmostEqual(loss.item(), math.log(2), places=5)
        loss.backward()
        self.assertAlmostEqual(x.grad.tolist()[0][1], 0.25, places=5)
        self.assertEqual(x.softmax().shape, (2, 2))

    def test_detach(self):
        x = hm.tensor([2], requires_grad=True)
        with hm.no_grad():
            y = x.relu()
        self.assertFalse(y.requires_grad)
        self.assertFalse((x * x).detach().requires_grad)
        with self.assertRaises(RuntimeError):
            y.backward()

    def test_validation(self):
        for bad in [[], [[1], [2, 3]], [[], []]]:
            with self.assertRaises(ValueError):
                hm.tensor(bad)
        with self.assertRaises(ValueError):
            hm.ones((3, 3)) @ hm.ones((1, 2))
        with self.assertRaises(ValueError):
            hm.ones((3, 2)) + hm.ones(3)
        with self.assertRaises(ValueError):
            hm.ones((2, 2), requires_grad=True).backward()
        with self.assertRaises(ValueError):
            nn.cross_entropy(hm.ones((2, 2)), [0, 2])
        with self.assertRaises(ValueError):
            hm.zeros((1, 0, 3))
        with self.assertRaises(ValueError):
            with hm.backend("missing"):
                pass
        self.assertEqual(hm.get_backend(), "reference")

    def test_abi_defends_lengths_and_edges(self):
        for plan in ([0, 2, 2], [0, 1, 1, 3, 0, 9], [0, 1, 1, 77, 0, 0], [0, 1]):
            with self.assertRaises(ValueError):
                _native.evaluate(array("Q", plan), array("f", [1]), 1, True, "reference")

    def test_state_round_trip(self):
        model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
        x = hm.ones((1, 2))
        expected = model(x).item()
        saved = model.state_dict()
        self.assertEqual(len(saved), 4)
        model(x).backward()
        hm.optim.Adam(model.parameters()).step()
        model.load_state_dict(saved)
        self.assertEqual(expected, model(x).item())

    def test_thread_isolation(self):
        def task(i):
            with hm.backend(hm.available_backends()[i % len(hm.available_backends())]):
                x = hm.tensor([[i]], requires_grad=True)
                (x @ x).backward()
                return x.grad.item()
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(task, range(80))), [2 * i for i in range(80)])

    def test_xor(self):
        for backend in hm.available_backends():
            with hm.backend(backend):
                hm.manual_seed(42)
                net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
                opt = hm.optim.Adam(net.parameters(), lr=0.03)
                x = hm.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
                y = hm.tensor([[0], [1], [1], [0]])
                for _ in range(120):
                    opt.zero_grad()
                    loss = nn.mse_loss(net(x), y)
                    loss.backward()
                    opt.step()
                self.assertLess(nn.mse_loss(net(x), y).item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
