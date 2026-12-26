"""Exercise identical stream graphs on the reference engine and all local GPUs."""
import math
from itertools import product
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import streams
from mini_gpt.resident import train


DEVICES = ["cpu"] + [d for d in ("metal", "webgpu") if d in hm.available_backends()]


class Training(unittest.TestCase):
    def same(self, got, expected, tolerance=2e-5):
        self.assertEqual(got.shape, expected.shape)
        for a, b in zip(got.cpu()._read(), expected._read(), strict=True):
            self.assertTrue(math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance), (a, b))

    def test_matmul_reverse_all_transposes_and_shared_weight(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device) as s:
                for ta, tb in product((False, True), repeat=2):
                    a = hm.tensor([[[1., -2., 3.], [2., 1., -1.]], [[3., 1., -4.], [1., 1., 1.]]])
                    b = hm.tensor([[1., 0.], [3., 4.], [-2., 5.]])
                    seed = hm.tensor([[[1., -1.], [1., 0.]], [[2., 1.], [4., -3.]]])
                    a, b = (a.mT if ta else a), (b.mT if tb else b)
                    u, v = s.parameter(a), s.parameter(b)
                    x, y = hm.tensor(a, requires_grad=True), hm.tensor(b, requires_grad=True)
                    z = (x.mT if ta else x) @ (y.mT if tb else y)
                    z.backward(seed)
                    out = u.matmul(v, transpose_left=ta, transpose_right=tb)
                    out.backward(s.upload(seed))
                    self.same(out, z)
                    self.same(u.grad, x.grad)
                    self.same(v.grad, y.grad)

    def test_loss_and_optimizer_slots_match_host_across_steps(self):
        for device, kind in product(DEVICES, ["momentum", "adam", "adamw"]):
            with self.subTest(device=device, kind=kind), hm.Stream(device, max_pending=3) as s:
                def make(params):
                    if kind == "momentum":
                        return hm.optim.SGD(params, lr=0.05, momentum=0.8)
                    if kind == "adam":
                        return hm.optim.Adam(params, lr=0.05, betas=(0.7, 0.98))
                    return hm.optim.AdamW(params, lr=0.05, weight_decay=0.25)

                x = hm.tensor([[1., -1.], [0.25, 0.75]])
                t = hm.tensor([[0., 0.5, 0.5], [0.1, 0., 0.9]])
                w = hm.tensor([[0.5, -0.5, 1.], [0.5, 0.25, 0.75]], requires_grad=True)
                b = hm.zeros(3, requires_grad=True)
                host = make([w, b])
                a, target = s.upload(x), s.upload(t)
                u, bias = s.parameter(w.detach()), s.parameter(b.detach())
                unused = s.parameter(hm.ones(1))
                opt = make([u, bias, u, unused])
                for _ in range(3):
                    host.zero_grad()
                    opt.zero_grad()
                    self.assertIsNone(u.grad)
                    objective = hm.nn.cross_entropy((x @ w + b).silu(), t)
                    objective.backward()
                    host.step()
                    loss = hm.nn.cross_entropy((a @ u + bias).silu(), target)
                    loss.backward()
                    opt.step()
                s.synchronize()
                self.assertEqual(s.stats.downloads, 0)
                self.assertIsNone(unused.grad)
                self.assertEqual(unused.cpu().item(), 1)
                for param, ref in ((u, w), (bias, b)):
                    self.same(param, ref)
                    self.same(param.grad, ref.grad)
                    if kind == "momentum":
                        self.same(opt.velocity[param], hm.tensor(host.velocity[ref]).reshape(ref.shape))
                    else:
                        self.assertEqual(opt.moments[param][2], 3)
                        self.assertNotIn(unused, opt.moments)
                        for i in (0, 1):
                            self.same(opt.moments[param][i], hm.tensor(host.moments[ref][i]).reshape(ref.shape))

    def test_shared_subexpressions_accumulation_and_graph_versions(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device) as s:
                w = s.parameter(hm.tensor([[1., -2.]]))
                opt = hm.optim.SGD([w], lr=0.125)
                x = w * w
                loss = (x + x).mean()
                loss.backward()
                loss.backward()
                self.same(w.grad, hm.tensor([[4., -8.]]))
                old = w.cpu_async()
                opt.step()
                self.same(w, hm.tensor([[0.5, -1.]]))
                self.assertEqual(old.wait().tolist(), [[1., -2.]])
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    loss.backward()
                opt.zero_grad()
                self.assertIsNone(w.grad)
                with hm.no_grad():
                    self.assertFalse((w @ w.matmul(w, transpose_left=True)).requires_grad)
                    w.copy_(hm.ones(1, 2))
                self.same(w, hm.ones(1, 2))

    def test_stable_logsoftmax_and_mse(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device) as s:
                x = s.parameter(hm.tensor([[1000., -1000.]]))
                loss = hm.nn.cross_entropy(x, s.upload(hm.tensor([[0., 1.]])))
                loss.backward()
                self.assertEqual(loss.cpu().item(), 2000.)
                self.same(x.grad, hm.tensor([[1., -1.]]))
                x.zero_grad()
                hm.nn.mse_loss(x, s.upload(hm.ones(1, 2))).backward()
                self.same(x.grad, hm.tensor([[999., -1001.]]))

    def test_validation_before_submitting_gradients(self):
        with hm.Stream("cpu") as s, hm.Stream("cpu") as other:
            x = s.parameter(hm.ones(2, 2))
            w = s.upload(hm.ones(2, 2))
            v = other.parameter(hm.ones(2, 2))
            with self.assertRaises(hm.DeviceError):
                hm.optim.Adam([x, v])
            with self.assertRaises(ValueError):
                hm.optim.SGD([w])
            with self.assertRaises(ValueError):
                hm.optim.AdamW([x + x])
            with self.assertRaises(ValueError):
                hm.optim.AdamW([x, hm.ones(2, 2, requires_grad=True)])
            with self.assertRaises(hm.DeviceError):
                s.upload(hm.ones(2), dtype=hm.float16, requires_grad=True)
            with self.assertRaises(hm.DeviceError):
                x + v
            with self.assertRaises(ValueError):
                x * s.upload(hm.ones(2))
            with self.assertRaises(hm.ShapeError):
                hm.nn.cross_entropy(x, s.upload(hm.ones(2)))
            with self.assertRaises(ValueError):
                x.backward()
            with self.assertRaises(ValueError):
                x.backward(s.upload(hm.ones(1)))
            with self.assertRaises(RuntimeError):
                x.copy_(hm.ones(2, 2))
            with self.assertRaises(RuntimeError):
                w.addmm_(x, x)
            with self.assertRaises(RuntimeError):
                w.backward()
            with self.assertRaises(RuntimeError):
                (x + x).copy_(hm.ones(2, 2))
            with self.assertRaises(ValueError):
                s.parameter(hm.ones(2, 1, 1)) @ s.upload(hm.ones(1, 1, 1))
            loss = (x @ w).sum()
            w.copy_(hm.zeros(2, 2))
            before = s.stats.submitted
            with self.assertRaisesRegex(RuntimeError, "changed"):
                loss.backward()
            self.assertIsNone(x.grad)
            self.assertEqual(s.stats.submitted, before)
            loss = (x @ w).sum()
            w.close()
            with self.assertRaises(RuntimeError):
                loss.backward()

    def test_resident_decoder_reads_only_two_final_scalars(self):
        for device in DEVICES:
            with self.subTest(device=device):
                calls = []
                download = streams._download

                def observe(slot):
                    calls.append(slot.shape)
                    return download(slot)

                with patch.object(streams, "_download", observe):
                    start, end, stats = train(device, steps=3, length=12)
                self.assertLess(end, start)
                self.assertEqual(calls, [(), ()])
                self.assertEqual(stats.downloads, 2)
                self.assertEqual(stats.completed, stats.submitted)
                self.assertGreater(stats.reuses, 0)
