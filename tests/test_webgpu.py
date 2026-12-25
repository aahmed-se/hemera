"""Vulkan device selection and portable WebGPU shader checks."""
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import webgpu


class Selection(unittest.TestCase):
    def test_nvidia_requires_vulkan_and_correct_vendor(self):
        for vendor, backend, expected in ((0x10DE, "Vulkan", True), (0x10DE, "D3D12", False),
                                          (0x1002, "Vulkan", False), (0, "Metal", False)):
            info = {"vendor_id": vendor, "backend_type": backend}
            self.assertEqual(webgpu._matches(info, "nvidia"), expected)

    def test_no_implicit_substitution(self):
        with patch.object(webgpu, "_adapters", return_value=()):
            self.assertNotIn("nvidia", hm.available_backends())
            with self.assertRaisesRegex(ValueError, "No nvidia adapter"), hm.backend("nvidia"):
                self.fail("Unavailable GPU accepted")
        with self.assertRaises(ValueError), hm.backend("webgpu", device=-1):
            self.fail("Invalid index accepted")


@unittest.skipUnless(webgpu.adapters(), "Requires wgpu and a hardware adapter")
class PortableCompute(unittest.TestCase):
    def test_partial_tiles_and_broadcast_adjoints(self):
        hm.manual_seed(15)
        x = hm.randn(2, 1, 17, 19, requires_grad=True)
        y = hm.randn(1, 3, 19, 11, requires_grad=True)
        seed = hm.randn(2, 3, 17, 11)

        def evaluate(backend):
            x.zero_grad()
            y.zero_grad()
            with hm.backend(backend):
                z = x @ y
                z.backward(seed)
                return z._read() + x.grad._read() + y.grad._read()

        for mixed in (False, True):
            with hm.autocast(enabled=mixed):
                ref = evaluate("reference")
                for name in webgpu._backends():
                    actual = evaluate(name)
                    self.assertLess(max(abs(u - v) for u, v in zip(ref, actual, strict=True)), 2e-5)

    def test_odd_half_storage_and_resident_update(self):
        with (webgpu.tensor([[1, 2, 3]], dtype="float16") as x,
              webgpu.tensor([[1.0]]) as dest):
            self.assertEqual(x.cpu().tolist(), [[1, 2, 3]])
            self.assertEqual(x.nbytes, 6)
            self.assertEqual(x.matmul(x, transpose_right=True).cpu().item(), 14)
            dest.addmm_(x, x, transpose_right=True, alpha=-0.5, beta=2)
            self.assertEqual(dest.cpu().item(), -5)
            with self.assertRaises(ValueError):
                dest.addmm_(dest, dest)
        with self.assertRaises(RuntimeError):
            dest.cpu()

    def test_cached_weight_switches_device_and_invalidates(self):
        layer = hm.nn.Linear(3, 2, bias=False)
        x = hm.ones(2, 3)
        with hm.backend("webgpu"), hm.autocast():
            loss = layer(x).sum().backward_and_item()
            first = layer.weight._node.resident
            self.assertEqual(first.nbytes, 12)
            self.assertAlmostEqual(layer(x).sum().item(), loss, places=5)
            self.assertIs(first, layer.weight._node.resident)
            with hm.backend("reference"):
                self.assertAlmostEqual(layer(x).sum().item(), loss, places=5)
            if "metal" in hm.available_backends():
                with hm.backend("metal"):
                    self.assertAlmostEqual(layer(x).sum().item(), loss, places=5)
                self.assertAlmostEqual(layer(x).sum().item(), loss, places=5)
            hm.optim.SGD(layer.parameters(), lr=0.125).step()
            self.assertIsNone(layer.weight._node.resident)
            self.assertAlmostEqual(layer(x).sum().item(), loss - 3, delta=0.005)

    def test_callback_failure_is_reported(self):
        with hm.backend("webgpu"), patch.object(webgpu._Engine, "product", side_effect=RuntimeError("dispatch failed")):
            with self.assertRaisesRegex(RuntimeError, "dispatch failed"):
                (hm.ones(2, 2) @ hm.ones(2, 2)).sum().item()
