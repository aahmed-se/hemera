"""Tensor, differentiation, and training contracts for both native backends."""
import math
import unittest
from array import array

import hemera as hm
from hemera import _native, nn


class TensorTests(unittest.TestCase):
    def test_nd_roundtrip_and_reductions(self):
        data = [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]
        x = hm.tensor(data, requires_grad=True)
        self.assertEqual(x.shape, (2, 2, 3))
        self.assertEqual(x.tolist(), data)
        self.assertEqual(x.mean((0, -1)).tolist(), [5, 8])
        self.assertEqual(x.sum(1).tolist(), [[5, 7, 9], [17, 19, 21]])
        self.assertEqual(x.sum((0, 2), keepdim=True).tolist(), [[[30], [48]]])
        self.assertEqual(x.mean(keepdim=True).shape, (1, 1, 1))
        self.assertEqual(x.mT.reshape(2, -1).tolist()[0], [1, 4, 2, 5, 3, 6])
        x.mean((0, 1)).backward([4, 8, 12])
        self.assertEqual(x.grad.tolist(), [[[1, 2, 3]] * 2] * 2)

    def test_broadcast_gradients(self):
        a = hm.ones(2, 1, 3, requires_grad=True)
        b = hm.tensor([[3], [7]], requires_grad=True)
        (a * b + b).sum().backward()
        self.assertEqual(a.grad.tolist(), [[[10] * 3]] * 2)
        self.assertEqual(b.grad.tolist(), [[12], [12]])

    def test_vector_products(self):
        x = hm.tensor([2, 3], requires_grad=True)
        m = hm.tensor([[[1, 2], [0, 1]], [[2, 0], [0, 1]]])
        self.assertEqual((x @ x).shape, ())
        self.assertEqual((x @ x).item(), 13)
        self.assertEqual((x @ m).tolist(), [[2, 7], [4, 3]])
        self.assertEqual((m @ x).tolist(), [[8, 3], [4, 3]])
        (x @ x).backward()
        self.assertEqual(x.grad.tolist(), [4, 6])

    def test_batched_matmul(self):
        for backend in hm.available_backends():
            with self.subTest(backend=backend), hm.backend(backend):
                a = hm.tensor([[[[1, 2]]], [[[3, 4]]]], requires_grad=True)
                b = hm.tensor([[[[1], [0]], [[0], [1]], [[1], [1]]]], requires_grad=True)
                y = a @ b
                self.assertEqual(y.shape, (2, 3, 1, 1))
                self.assertEqual(y.reshape(-1).tolist(), [1, 2, 3, 3, 4, 7])
                y.backward(hm.tensor([1, 2, 3, 4, 5, 6]).reshape(y.shape))
                self.assertEqual(a.grad.reshape(-1).tolist(), [4, 5, 10, 11])
                self.assertEqual(b.grad.reshape(-1).tolist(), [13, 18, 17, 24, 21, 30])

    def test_invalid_dimensions(self):
        x = hm.ones(2, 3, 4)
        for f in (lambda: x.reshape(-1, -1), lambda: x.reshape(5, -1),
                  lambda: x.sum((0, -3)), lambda: x @ hm.ones(3, 4, 2),
                  lambda: hm.ones((1,) * 33), lambda: hm.tensor([[[1]], [[2, 3]]]),
                  lambda: hm.ones(4097, 1) + hm.ones(4097)):
            with self.assertRaises(ValueError):
                f()
        with self.assertRaises(IndexError):
            x.mean(-4)

    def test_abi_bounds(self):
        for plan in ([0, 3, 1], [0, 0, 18, 0, 2, 1], [0, 0, 14, 0, 1],
                     [0, 0, 77, 0, 0], [0, 0, 3, 0, 4], [0, 0, 6]):
            with self.assertRaises(ValueError):
                _native.evaluate(array("Q", plan), array("f", [1]), 1, True, "reference")
        with self.assertRaises(ValueError):
            _native.evaluate(array("Q", [0, 0]), array("f", [1]), 1, True,
                             "reference", array("f", [1, 2]))


class AutogradTests(unittest.TestCase):
    def test_vector_jacobian_accumulates(self):
        x = hm.tensor([2, 3], requires_grad=True)
        y = x * x + x
        hm.autograd.backward(y, hm.tensor([2, -1]))
        y.backward([1, 1])
        self.assertEqual(x.grad.tolist(), [15, 0])
        with self.assertRaises(ValueError):
            y.backward([[1, 2]])
        with self.assertRaises(ValueError):
            y.backward()

    def test_gradcheck_isolated_from_parameters(self):
        x = hm.tensor([0.2, 0.3], requires_grad=True)
        w = hm.tensor([[0.5, -0.3], [-0.4, 0.8]], requires_grad=True)
        bias = nn.Parameter([0.1, 0.6])
        x.sum().backward()
        fn = lambda inputs, weight: (inputs @ weight.mT + bias).softmax()
        self.assertTrue(hm.autograd.gradcheck(fn, (x, w)))
        self.assertEqual(x.grad.tolist(), [1, 1])
        self.assertIsNone(w.grad)
        self.assertIsNone(bias.grad)

    def test_gradcheck_detects_detached_path(self):
        x = hm.tensor([1, 2], requires_grad=True)
        broken = lambda a: a * a.detach()
        self.assertFalse(hm.gradcheck(broken, x, raise_exception=False))
        with self.assertRaisesRegex(RuntimeError, "Jacobian mismatch"):
            hm.gradcheck(broken, x)
        with self.assertRaises(ValueError):
            hm.gradcheck(broken, x, eps=0)
        with self.assertRaises(ValueError):
            hm.gradcheck(broken, x.detach())

    def test_gradcheck_composite_losses(self):
        hm.manual_seed(1)
        a = hm.randn(2, 1, 2, 3, requires_grad=True)
        b = hm.randn(1, 2, 3, 2, requires_grad=True)
        for backend in hm.available_backends():
            with self.subTest(backend=backend), hm.backend(backend):
                fn = lambda x, w: ((x @ w).mT.tanh() + 0.2).mean((0, 2))
                self.assertTrue(hm.gradcheck(fn, (a, b)))
                self.assertTrue(hm.gradcheck(lambda x: nn.cross_entropy(x.reshape(4, 3), [0, 1, 2, 1]), a))


class TrainingTests(unittest.TestCase):
    def test_bce_logits_extremes(self):
        logits = hm.tensor([1000, -1000, 0, 0], requires_grad=True)
        loss = nn.BCEWithLogitsLoss()(logits, [0, 1, 1, 0])
        self.assertAlmostEqual(loss.item(), 500 + math.log(2) / 2, delta=5e-5)
        loss.backward()
        self.assertEqual(logits.grad.tolist(), [0.25, -0.25, -0.125, 0.125])
        a = hm.tensor([-0.2, 0.0, 0.7], requires_grad=True)
        b = hm.tensor([0.0, 0.25, 1.0], requires_grad=True)
        self.assertTrue(hm.gradcheck(nn.BCEWithLogitsLoss(), (a, b)))
        with self.assertRaises(ValueError):
            nn.BCEWithLogitsLoss()(logits, [1])

    def test_modules_and_batch_dimensions(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(6, 2), nn.Softmax())
        probs = model(hm.ones(4, 2, 3))
        self.assertEqual(probs.shape, (4, 2))
        for value in probs.sum(-1).tolist():
            self.assertAlmostEqual(value, 1.0, places=5)
        dense = nn.Linear(3, 2)
        self.assertEqual(dense(hm.ones(3)).shape, (2,))
        self.assertEqual(nn.LogSoftmax()(dense(hm.ones(4, 5, 3))).shape, (4, 5, 2))

    def test_momentum_and_adam_state(self):
        x, y = nn.Parameter([1]), nn.Parameter([1])
        opt = hm.optim.SGD([x, x], lr=0.1, momentum=0.5)
        for _ in range(2):
            opt.zero_grad()
            x.sum().backward()
            opt.step()
        self.assertAlmostEqual(x.item(), 0.75, places=6)
        opt = hm.optim.Adam([x, y], lr=0.05, betas=(0.6, 0.9), eps=1e-6)
        for _ in range(3):
            opt.zero_grad()
            x.sum().backward()
            opt.step()
        self.assertAlmostEqual(x.item(), 0.6, places=5)
        self.assertNotIn(y, opt.moments)
        self.assertEqual(opt.moments[x][2], 3)

    def test_optimizer_validation(self):
        p = nn.Parameter([1.0])
        for kwargs in ({"betas": (0.9, 1.0)}, {"eps": 0}, {"betas": (0.5,)},
                       {"eps": float("nan")}, {"lr": -1}):
            with self.assertRaises(ValueError):
                hm.optim.Adam([p], **kwargs)
        with self.assertRaises(ValueError):
            hm.optim.SGD([p], momentum=-0.1)


if __name__ == "__main__":
    unittest.main()
