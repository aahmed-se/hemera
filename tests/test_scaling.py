"""Memory scaling, mixed precision and explicit Metal storage."""
from array import array
import copy
import math
import struct
import unittest

import hemera as hm
from hemera import _native, nn


def half(value):
    return struct.unpack("e", struct.pack("e", value))[0]


class StreamingAttention(unittest.TestCase):
    def test_rectangular_gqa_matches_dense_with_padding_and_broadcast(self):
        hm.manual_seed(108)
        shapes = [(2, 2, 3, 4, 2), (2, 2, 1, 5, 2), (1, 2, 1, 5, 3)]
        inputs = [hm.randn(shape, requires_grad=True) for shape in shapes]
        mask = hm.tensor([[1, 0, 1, 0, 0], [1, 1, 1, 1, 1]])
        seed = hm.randn(2, 2, 3, 4, 3)
        for causal in (False, True):
            def run(method):
                for x in inputs:
                    x.zero_grad()
                y = nn.scaled_dot_product_attention(*inputs, is_causal=causal, key_padding_mask=mask,
                                                    implementation=method)
                y.backward(seed)
                return [y._read(), *(x.grad._read() for x in inputs)]
            for actual, expected in zip(run("streaming"), run("dense"), strict=True):
                self.assertLess(max(abs(x - y) for x, y in zip(actual, expected, strict=True)), 2e-6)

    def test_long_sequence_exceeds_dense_product_limit(self):
        x = hm.ones(4097, 1, requires_grad=True)
        with self.assertRaises(ValueError):
            nn.scaled_dot_product_attention(x, x, x, implementation="dense")
        y = nn.scaled_dot_product_attention(x, x, x, is_causal=True)
        self.assertAlmostEqual(y.mean().backward_and_item(), 1.0, places=5)
        self.assertAlmostEqual(x.grad.sum().item(), 1.0, places=5)

    def test_invalid_shape_mask_and_graph(self):
        a = hm.ones(1, 3, 2)
        with self.assertRaises(ValueError):
            nn.scaled_dot_product_attention(a, a, hm.ones(1, 2, 2))
        with self.assertRaises(ValueError):
            nn.scaled_dot_product_attention(a, a, a, key_padding_mask=[[0, 1, 2]]).tolist()
        for op in ([30, 0, 0, 0], [30, 0, 0, 2, 0, 0], [30, 0, 0, 0, 2, 1],
                   [30, 0, 0, 0, 0, 3], [32, 0, 0]):
            with self.assertRaises(ValueError):
                _native.evaluate(array("Q", [0, 2, 1, 1, *op]), array("f", [1]), 1, True, "reference")


class MixedPrecision(unittest.TestCase):
    def test_capture_restore_and_fp32_adjoint(self):
        for backend in hm.available_backends():
            with self.subTest(backend=backend), hm.backend(backend):
                a = nn.Parameter([[1.0002, 0.33, -1.7]])
                b = nn.Parameter([[0.5], [1.2], [1.7]])
                full = (a @ b).item()
                with hm.autocast():
                    with hm.autocast(enabled=False):
                        plain = a @ b
                    y = a @ b
                self.assertEqual(plain.item(), full)
                self.assertEqual((a @ b).item(), full)
                ref = sum(half(x) * half(z) for x, z in zip(a._read(), b._read()))
                self.assertAlmostEqual(y.item(), ref, delta=2e-6)
                self.assertNotAlmostEqual(y.item(), full, places=5)
                y.backward(hm.tensor([[1e-9]]))
                for g, original in ((a.grad, b), (b.grad, a)):
                    for v, x in zip(g._read(), original._read()):
                        self.assertAlmostEqual(v, half(x) * 1e-9, delta=2e-15)
                self.assertGreater(a.tolist()[0][0], 1.0)

    def test_overflow_rejected_and_precision_scope_reset(self):
        x = hm.tensor([[70000.0]])
        with self.assertRaisesRegex(ValueError, "FP16"), hm.autocast():
            (x @ x).item()
        self.assertTrue(math.isfinite((x @ x).item()))

    def test_gradients_and_parameters_match_for_small_decoder(self):
        hm.manual_seed(123)
        cfg = nn.DecoderConfig(vocab_size=12, width=8, hidden=16, heads=2, kv_heads=1, layers=1)
        state = nn.CausalLM(cfg).state_dict()
        baseline = None
        for backend in hm.available_backends():
            model = nn.CausalLM(cfg)
            model.load_state_dict(state)
            with hm.backend(backend), hm.autocast():
                loss = model.loss(hm.tensor([[1, 3, 2]]), hm.tensor([[3, 2, 1]]))
                value = loss.backward_and_item()
                hm.optim.AdamW(model.parameters(), lr=0.001).step()
                actual = [value] + [x for p in model.parameters() for src in (p.grad, p) for x in src._read()]
            if baseline is None:
                baseline = actual
            self.assertLess(max(abs(x-y) for x, y in zip(actual, baseline, strict=True)), 3e-5)


@unittest.skipUnless(_native.HAS_METAL, "Requires an accessible Metal GPU")
class Residency(unittest.TestCase):
    def test_half_storage_and_fp32_result(self):
        with hm.metal.tensor([[1, 0.1, 3], [0, 1, 0]], dtype="float16") as x:
            self.assertEqual(x.nbytes, 12)
            self.assertEqual(x.cpu().tolist()[0][1], half(0.1))
            with x.matmul(x, transpose_right=True) as y:
                self.assertEqual(y.dtype, "float32")
                self.assertAlmostEqual(y.cpu().tolist()[0][0], 10 + half(0.1)**2, places=5)
        x.close()
        with self.assertRaises(RuntimeError):
            x.cpu()

    def test_resident_sgd(self):
        from examples.resident import fit
        for value, expected in zip(fit()._read(), (2, -1, 3, 1)):
            self.assertAlmostEqual(value, expected, delta=0.0006)

    def test_storage_guards_and_batched_chain(self):
        a = hm.metal.tensor(hm.ones(2, 2))
        b = hm.metal.tensor(hm.ones(2, 3, 2))
        self.assertEqual(((b @ a) @ a).cpu().sum().item(), 48)
        with self.assertRaises(ValueError):
            a.addmm_(a, a)
        with self.assertRaises(TypeError):
            copy.copy(a)
        with self.assertRaises(ValueError):
            hm.metal.tensor(nn.Parameter([[1.0]]))

    def test_linear_cache_refreshes_on_update_and_precision_change(self):
        with hm.backend("metal"):
            m = nn.Linear(2, 2, bias=False)
            x = hm.ones(2, 2)
            expected = m(x).sum().backward_and_item()
            first = m.weight._node.resident
            self.assertEqual(first.nbytes, 16)
            m(x).sum().backward()
            self.assertIs(m.weight._node.resident, first)
            with hm.autocast():
                m(x).sum().item()
                self.assertEqual(m.weight._node.resident.nbytes, 8)
            hm.optim.SGD(m.parameters(), lr=0.01).step()
            self.assertIsNone(m.weight._node.resident)
            self.assertAlmostEqual(m(x).sum().item(), expected - 0.32, places=5)
            self.assertIsNot(m.weight._node.resident, first)
