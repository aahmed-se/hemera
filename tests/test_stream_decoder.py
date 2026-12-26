"""Numerics, ownership and token contracts for the resident decoder."""
import math
from array import array
import unittest

import hemera as hm

DEVICES = ["cpu", *(name for name in ("metal", "webgpu") if name in hm.available_backends())]


class StreamDecoder(unittest.TestCase):
    def same(self, actual, expected, tol=3e-5):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        for x, y in zip(actual.cpu()._read(), expected._read(), strict=True):
            self.assertTrue(math.isclose(x, y, abs_tol=tol, rel_tol=tol), (x, y))

    def test_weighted_norm_rotary_and_swiglu(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device, max_pending=3) as s:
                a = hm.tensor([i / 7 - 1 for i in range(48)]).reshape(2, 2, 3, 4)
                g = hm.tensor([1., -0.2, 0.5, 2.])
                b = hm.tensor([i / 19 - 1 for i in range(48)]).reshape(a.shape)
                seed = hm.tensor([i / 23 for i in range(48)]).reshape(a.shape)
                x, gain, up = [hm.tensor(t, requires_grad=True) for t in (a, g, b)]
                sx, sg, su = [s.parameter(t) for t in (a, g, b)]
                norm = hm.nn.rms_norm(x, gain, eps=1e-4)
                snorm = hm.nn.rms_norm(sx, sg, eps=1e-4)
                rot = hm.nn.rotary_embedding(norm, base=256)
                srot = hm.nn.rotary_embedding(snorm, base=256)
                ref = hm.nn.swiglu(rot, up)
                actual = hm.nn.swiglu(srot, su)
                ref.backward(seed)
                actual.backward(s.upload(seed))
                self.same(snorm, norm)
                self.same(srot, rot)
                self.same(actual, ref)
                for leaf, host in ((sx, x), (sg, gain), (su, up)):
                    self.same(leaf.grad, host.grad)

    def test_integer_snapshot_byte_count_and_reuse(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device) as s:
                values = array("i", [0, -100, 3, 16777215])
                cpu = hm.from_buffer(values, shape=(2, 2), copy=False).mT
                tokens = s.tokens(cpu)
                values[0] = 47
                self.assertEqual(tokens.dtype, hm.int32)
                self.assertEqual(tokens.nbytes, 16)
                self.same(tokens, hm.tensor([[0, 3], [-100, 16777215]], dtype=hm.int32))
                tokens.close()
                again = s.upload(hm.tensor([[3, 9], [2, 8]], dtype=hm.int64))
                self.same(again, hm.tensor([[3, 9], [2, 8]], dtype=hm.int32))
                self.assertEqual(s.stats.reuses, 1)
                self.assertFalse(again.requires_grad)

    def test_repeated_embedding_and_ignored_targets(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device) as s:
                table = hm.tensor([[.25, .5, .75], [-.25, 1., .5], [0., 0., .1], [-.1, .3, -.2]],
                                  requires_grad=True)
                idx = hm.tensor([[3, 0, 3], [1, 1, 3]], dtype=hm.int64)
                labels = hm.tensor([[0, 2, -100], [1, 0, -100]], dtype=hm.int32)
                sw = s.parameter(table.detach())
                gathered = sw.gather_rows(s.tokens(idx))
                ref = table.gather_rows(idx)
                loss = hm.nn.token_cross_entropy(gathered, s.tokens(labels)) * 1.7
                expected = hm.nn.token_cross_entropy(ref, labels) * 1.7
                loss.backward()
                expected.backward()
                self.assertEqual(s.stats.downloads, 0)
                self.same(gathered, ref)
                self.same(loss, expected)
                self.same(sw.grad, table.grad)

    def test_extreme_logits_and_zero_gradient_on_ignored_rows(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device) as s:
                x = s.parameter(hm.tensor([[10000., -10000.], [0., 0.], [1., 2.]]))
                ids = s.tokens(hm.tensor([1, 0, -100], dtype=hm.int32))
                loss = hm.nn.token_cross_entropy(x, ids)
                loss.backward()
                self.assertAlmostEqual(loss.cpu().item(), (20000 + math.log(2)) / 2, delta=1e-3)
                self.same(x.grad, hm.tensor([[.5, -.5], [-.25, .25], [0., 0.]]))
                zero = s.parameter(hm.zeros(3, 2))
                hm.nn.rms_norm(zero).sum().backward()
                self.same(zero.grad, hm.ones(3, 2) * 1000.)

    def test_contracts_reject_invalid_data_before_dispatch(self):
        with hm.Stream("cpu") as s, hm.Stream("cpu") as other:
            x = s.parameter(hm.ones(2, 3))
            invalid = s.tokens(hm.tensor([1, 3], dtype=hm.int32))
            ignored = s.tokens(hm.tensor([-100, -100], dtype=hm.int32))
            foreign = other.tokens(hm.tensor([0, 1], dtype=hm.uint8))
            rank = s.tokens(hm.zeros(2, 2, dtype=hm.int32))
            before = s.stats.submitted
            for values in ([-1], [-101], [16777216], [2**53]):
                with self.assertRaises(ValueError):
                    s.tokens(hm.tensor(values, dtype=hm.int64))
            for op in (lambda: s.tokens(hm.ones(2)), lambda: x.gather_rows(ignored),
                       lambda: x.gather_rows(invalid), lambda: x.gather_rows(foreign),
                       lambda: hm.nn.token_cross_entropy(x, foreign),
                       lambda: hm.nn.token_cross_entropy(x, ignored),
                       lambda: hm.nn.token_cross_entropy(x, invalid),
                       lambda: hm.nn.token_cross_entropy(x, rank), lambda: rank @ rank,
                       lambda: rank.exp(), lambda: rank.copy_(hm.ones(2, 2)),
                       lambda: hm.nn.rotary_embedding(x), lambda: hm.nn.rms_norm(x, eps=0),
                       lambda: hm.nn.rms_norm(x, invalid), lambda: hm.nn.swiglu(x, rank)):
                with self.assertRaises(ValueError):
                    op()
            self.assertEqual(before, s.stats.submitted)
            self.assertIsNone(x.grad)
