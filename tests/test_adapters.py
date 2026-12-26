"""Packed weights, frozen decoder training and adapter checkpoint contracts."""
from array import array
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import _native, nn

FORMATS = ("int8", "int4", "nf4")


class Adapters(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(23)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.cfg = nn.DecoderConfig(width=8, hidden=12, layers=1, heads=2, kv_heads=1, context_length=6)
        self.base = nn.CausalLM(self.cfg)
        self.x = hm.tensor([[2, 3, 4, 5]], dtype=hm.int32)
        self.y = hm.tensor([[3, 4, 5, 6]], dtype=hm.int32)

    def close(self, actual, expected, tol=2e-5):
        self.assertEqual(actual.shape, expected.shape)
        for a, b in zip(actual._read(), expected._read(), strict=True):
            self.assertTrue(math.isclose(a, b, abs_tol=tol, rel_tol=tol), (a, b))

    def test_exact_codes_absmax_and_odd_tail(self):
        x = hm.tensor([[-1., 0., 1.], [0., 0., 0.], [1., -1., -1.]])
        for kind, codes in (("int8", [0, 127, 254, 127, 127, 127, 254, 0, 0]),
                            ("int4", [0x70, 0x7e, 0x77, 0x0e, 0x00]),
                            ("nf4", [0x70, 0x7f, 0x77, 0x0f, 0x00])):
            w = hm.quantize(x, kind, block_size=2)
            self.assertEqual(w.codes, bytes(codes))
            self.assertEqual(list(w.scales), [1., 1., 0., 0., 1., 1.])
            self.assertTrue(w.scales.readonly)
            self.assertEqual(w.nbytes, len(codes) + 24)
            self.close(w.dequantize(), x, 0)
            path = self.root / kind
            w.save(path)
            self.assertEqual(hm.QuantizedWeight.load(path), w)

    def test_nearest_levels_and_row_reset(self):
        w = hm.tensor([[0.5, -0.5, 1.0], [-0.5, -0.25, 0.0]])
        nf4 = hm.quantize(w, "nf4")
        self.assertEqual(nf4.codes, bytes([0x2c, 0x0f, 0x72]))
        self.close(nf4.dequantize(), hm.tensor([[0.44070983, -0.52507305, 1.0], [-0.5, -0.26253653, 0.]]))
        self.assertEqual(hm.quantize(w, "int4").codes[:1], b"\x3b")

    def test_batched_input_adjoint_and_gradcheck(self):
        for kind in FORMATS:
            w = hm.quantize(hm.randn(5, 3).T, kind, block_size=3)
            for shape in [(5,), (2, 5), (2, 3, 5)]:
                x = hm.randn(*shape, requires_grad=True)
                y = w.linear(x)
                g = hm.randn(*y.shape)
                ref = hm.tensor(x, requires_grad=True)
                dense = ref @ w.dequantize().T
                dense.backward(g)
                with patch.object(hm.QuantizedWeight, "dequantize", side_effect=AssertionError):
                    self.close(y, dense)
                    y.backward(g)
                    y.backward(g)
                    self.close(x.grad, ref.grad * 2)
            self.assertTrue(hm.gradcheck(w.linear, hm.randn(1, 5, requires_grad=True)))

    def test_numeric_and_wire_validation(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                hm.quantize(hm.tensor([[value]]))
        for kind, block in [("float", 4), ("int4", 0), ("nf4", True), ("int8", 2**64)]:
            with self.assertRaises(ValueError):
                hm.quantize(hm.ones(1, 2), kind, block_size=block)
        for bad in (hm.ones(2), hm.ones(1, 2, dtype=hm.int32)):
            with self.assertRaises(ValueError):
                hm.quantize(bad)
        w = hm.quantize(hm.ones(1, 3))
        for codes in (b"", b"\x1f\x00", b"\x00\x10"):
            with self.assertRaises(ValueError):
                replace(w, codes=codes)
        with self.assertRaises(ValueError):
            replace(w, _scales=array("f", [-1.]).tobytes())
        with self.assertRaises(hm.ShapeError):
            w.linear(hm.randn(2, 2))
        for words in ([3, 1], [3, 1, 0], [3, 3, 1], [3, 1, 64, 0], [3, 1, 64, 0, 255],
                      [3, 2, 64, 0x7f800000, 0], [3, 1, 64, 0, 0x1000]):
            with self.assertRaises(ValueError):
                _native.dequantize(1, 3, array("Q", words))

    def test_packed_is_not_a_floating_point_tape_leaf(self):
        x = hm.ones(1, 64, requires_grad=True)
        w = hm.quantize(hm.randn(32, 64), "nf4")
        with hm.profile_storage() as stats:
            w.linear(x).sum().backward()
        self.assertEqual(stats.tape_input_bytes, x.nbytes)
        self.assertEqual(w.nbytes, 32 * (32 + 4))

    def test_layer_bias_and_lora_freezing(self):
        layer = nn.Linear(5, 4)
        layer.bias = nn.Parameter(hm.randn(4))
        x = hm.randn(2, 3, 5, requires_grad=True)
        for base in (layer, nn.QuantizedLinear.from_linear(layer, "int4")):
            model = nn.LoRALinear(base, rank=2, alpha=3)
            self.assertEqual(list(dict(model.named_parameters())), ["lora_a", "lora_b"])
            self.close(model(x), base(x))
            model(x).square().mean().backward()
            self.assertIsNone(layer.weight.grad)
            self.assertIsNone(layer.bias.grad)
            self.assertFalse(any(model.lora_a.grad._read()))
            self.assertTrue(any(model.lora_b.grad._read()))
            hm.optim.SGD(model.parameters(), lr=0.1).step()
            self.close(model(x), model.merge()(x))

    def test_quantized_decoder_and_all_target_training(self):
        original = self.base(self.x).tolist()
        for kind in (None, *FORMATS):
            frozen = self.base if kind is None else nn.QuantizedLM(self.base, kind)
            model = nn.AdapterLM(self.base, rank=2, format=kind,
                                 targets=("q", "k", "v", "out", "gate", "up", "down")).eval()
            self.close(model(self.x), frozen(self.x))
            self.assertEqual(len(list(model.parameters())), 14)
            self.assertTrue(all(n.endswith(("lora_a", "lora_b")) for n in model.state_dict()))
            stats = model.storage_report()
            self.assertEqual(stats["trainable_parameters"], sum(p.numel() for p in model.parameters()))
            opt = hm.optim.AdamW(model.parameters(), lr=0.012)
            losses = []
            with patch.object(hm.QuantizedWeight, "dequantize", side_effect=AssertionError):
                for _ in range(12):
                    opt.zero_grad()
                    losses.append(model.loss(self.x, self.y).backward_and_item())
                    opt.step()
            self.assertLess(losses[-1], losses[0])
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
            self.close(model(self.x), model.merge()(self.x))
            self.assertEqual(self.base(self.x).tolist(), original)
            self.assertTrue(all(p.grad is None for p in self.base.parameters()))

    def test_adapter_only_reload_wrong_weight_and_corruption(self):
        model = nn.AdapterLM(self.base, format="nf4", rank=2, alpha=3, dropout=0.2)
        model.loss(self.x, self.y).backward()
        hm.optim.SGD(model.parameters(), lr=0.1).step()
        path = self.root / "adapter.safetensors"
        model.save_adapter(path)
        self.assertEqual(set(hm.load_safetensors(path)), set(model.state_dict()))
        fresh = nn.AdapterLM.load_adapter(self.base, path).eval()
        self.close(model.eval()(self.x), fresh(self.x), 0)
        self.assertEqual(model.generate([1, 2], 4), fresh.generate([1, 2], 4))
        with self.assertRaisesRegex(ValueError, "base weights"):
            nn.AdapterLM.load_adapter(nn.CausalLM(self.cfg), path)
        bad = model.state_dict()
        bad.pop(next(iter(bad)))
        hm.save_safetensors(bad, path, metadata=hm.safetensors_metadata(path))
        with self.assertRaises(ValueError):
            nn.AdapterLM.load_adapter(self.base, path)

    def test_exact_resume_and_recipe_binding(self):
        hm.prepare_tokens(self.root / "ids", ["abcd efgh " * 16])
        data = hm.TokenDataset(self.root / "ids", batch_size=2, context_length=5, shuffle=True)

        def trainer(alpha=4, kind="nf4"):
            m = nn.AdapterLM(self.base, rank=2, format=kind, alpha=alpha, dropout=0.2)
            return hm.Trainer(m, hm.optim.AdamW(m.parameters(), lr=0.01), data)

        a = trainer()
        path = self.root / "state"
        a.train(2)
        a.save(path)
        hm.save_checkpoint(self.root / "state.json", a.model)
        losses = a.train(3)
        for other in (trainer(alpha=7), trainer(kind="int4")):
            with self.assertRaises(ValueError):
                other.load(path)
            with self.assertRaises(ValueError):
                hm.load_checkpoint(self.root / "state.json", other.model)
        b = trainer()
        b.load(path)
        self.assertEqual(losses, b.train(3))
        for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
            self.close(p, q, 0)

    def test_configuration_errors(self):
        for kw in (dict(rank=0), dict(rank=6), dict(alpha=math.nan), dict(dropout=1.0),
                   dict(targets=()), dict(targets=("q", "q")), dict(targets=["bad"])):
            with self.assertRaises(ValueError):
                nn.AdapterLM(self.base, **kw)
        for model in (nn.CausalLM(self.cfg, checkpoint_blocks=True),
                      nn.CausalLM(replace(self.cfg, tie_embeddings=False))):
            with self.assertRaises(ValueError):
                nn.AdapterLM(model)

    def test_standalone_packed_decoder_load_and_adapter_pairing(self):
        packed = self.root / "packed.safetensors"
        path = self.root / "adapter.safetensors"
        for kind in FORMATS:
            q = nn.QuantizedLM(self.base, kind, block_size=5)
            q.save(packed)
            model = nn.AdapterLM(self.base, format=kind, rank=2, block_size=5)
            model.loss(self.x, self.y).backward()
            hm.optim.AdamW(model.parameters()).step()
            model.save_adapter(path)
            with (patch.object(hm.QuantizedWeight, "dequantize", side_effect=AssertionError),
                  patch.object(nn.Linear, "__init__", side_effect=AssertionError)):
                restored = nn.QuantizedLM.load(packed)
                self.assertEqual(q.storage_report(), restored.storage_report())
                self.assertFalse(list(restored.parameters()))
                self.close(q(self.x), restored(self.x), 0)
                tuned = nn.AdapterLM.load_adapter(restored, path)
                self.close(tuned(self.x), model.eval()(self.x), 0)
                invalid = restored.state_dict()
                invalid["blocks.0.ffn.down.codes"] = hm.ones(1)
                with self.assertRaises(ValueError):
                    restored.load_state_dict(invalid)
                self.close(q(self.x), restored(self.x), 0)
