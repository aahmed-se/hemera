"""Check placement independently of driver availability, then exercise live GPUs."""
import copy
import os
import pickle
from threading import RLock
from types import SimpleNamespace
from typing import Annotated
import unittest
from unittest.mock import Mock, patch

import hemera as hm


@hm.check_shapes
def device_project[*B, K, N](x: hm.DeviceTensor[*B, K], w: hm.DeviceTensor[K, N]) -> hm.DeviceTensor[*B, N]:
    return x @ w


@hm.check_shapes
def cpu_identity[B, N](x: hm.Tensor[B, N]) -> hm.Tensor[B, N]:
    return x


@hm.check_shapes
def optional(x: Annotated[hm.DeviceTensor, hm.Shape("M N", device="gpu", dtype=hm.float16)] | None = None):
    return x


def mock_gpu(index=0, *, engine=None, half=False, shape=(2, 2)):
    # Simulate metadata without importing wgpu or touching a driver.
    if engine is None:
        engine = SimpleNamespace(pid=os.getpid(), lock=RLock(), placement=hm.Device("webgpu", index), product=Mock())
    return hm.webgpu.GPUTensor._owned(engine, object(), shape, half)


class Placement(unittest.TestCase):
    def test_hosts_keep_ownership_and_dtype_conversions(self):
        x = hm.tensor([1, 2, 3], device="cpu")
        self.assertIsInstance(x.device, hm.Device)
        self.assertIs(x, x.to("cpu"))
        self.assertIs(x, x.cpu())
        self.assertIsNone(x.cached_device)
        with hm.backend("parallel"):
            self.assertEqual(hm.require_same_device(x, x[1:], x + 3, x.to("float16")), "cpu")
            self.assertEqual(x.to(dtype=hm.int64, device="cpu").dtype, hm.int64)
        with self.assertRaises(TypeError):
            x.to("cpu", device="metal")
        with self.assertRaises(TypeError):
            x.to(hm.float16, dtype=hm.float32)

    def test_selector_indices_and_alias_resolution(self):
        for invalid in ("cuda", "cpu:0", "metal:2", "gpu", "webgpu:-1", "vulkan:", "nvidia:1:2"):
            with self.assertRaises(hm.DeviceError):
                hm.Device(invalid)
        with self.assertRaises(hm.DeviceError):
            hm.Device("webgpu", True)
        with self.assertRaises(ValueError):
            hm.Shape("x", device="$")
        apple = SimpleNamespace(info=dict(backend_type="Metal", vendor_id=1))
        discrete = SimpleNamespace(info=dict(backend_type="Vulkan", vendor_id=0x10DE))
        with patch.object(hm.webgpu, "_adapters", return_value=(apple, discrete)):
            self.assertEqual(hm.Device("nvidia").resolve(), "webgpu:1")
            self.assertEqual(hm.Device("vulkan", 0).resolve(), "webgpu:1")
            self.assertEqual(hm.Device("webgpu").resolve(), "webgpu:0")
            with hm.backend("webgpu:1"):
                estimate = hm.plan(hm.nn.DecoderConfig())
                self.assertEqual(estimate.hardware.device, "webgpu:1")
                estimate.validate()
            remote = hm.plan(hm.nn.DecoderConfig(), device="nvidia:1")
            remote.validate(require_available=False)
            with self.assertRaisesRegex(ValueError, "index 1"):
                remote.validate()

            @hm.check_shapes(x=hm.Shape("M N", device="nvidia:0"))
            def project(x):
                return x

            gpu = mock_gpu(1)
            self.assertIs(project(gpu), gpu)
            self.assertIs(gpu.to("vulkan"), gpu)
            with self.assertRaises(hm.ShapeError):
                project(mock_gpu(0))

    def test_upload_rejects_invalid_storage_before_reading(self):
        tracked = hm.ones(2, requires_grad=True)
        integers = hm.ones(2, dtype=hm.int32)
        with patch.object(hm.Tensor, "_read", side_effect=AssertionError("read")):
            for x in (tracked, integers, hm.ones(2, dtype=hm.bfloat16)):
                with self.assertRaises(hm.DeviceError):
                    hm.upload(x, "webgpu")
            with self.assertRaises(hm.DeviceError):
                hm.tensor(tracked, device="metal")
            with self.assertRaises(hm.DeviceError):
                hm.randn(4, device="nvidia", requires_grad=True)
            with self.assertRaises(hm.DeviceError):
                hm.zeros(4, device="metal", dtype=hm.int32)
            with self.assertRaises(hm.DeviceError):
                hm.tensor([1], device="metal", requires_grad=True)
            with self.assertRaises(hm.DeviceError):
                hm.upload(tracked, "cpu")

    def test_device_contracts_reject_before_function_dispatch(self):
        cpu = hm.ones(2, 2)
        gpu = mock_gpu()
        another = mock_gpu(1)
        never = Mock()

        @hm.check_shapes(x=hm.Shape("M K", device="$worker"), w=hm.Shape("K N", device="$worker"))
        def bound(x, w):
            never()

        bound(cpu, cpu)
        never.assert_called_once()
        never.reset_mock()
        for a, b in ((cpu, gpu), (gpu, another), (gpu, mock_gpu())):
            with self.assertRaisesRegex(hm.ShapeError, "worker"):
                bound(a, b)
        never.assert_not_called()
        with self.assertRaisesRegex(hm.ShapeError, "DeviceTensor"):
            device_project(cpu, cpu)
        with self.assertRaises(hm.ShapeError):
            cpu_identity(gpu)
        with self.assertRaisesRegex(hm.ShapeError, "axis"):
            device_project(gpu, mock_gpu(shape=(3, 4)))
        self.assertIsNone(optional())
        half = mock_gpu(half=True)
        self.assertIs(optional(half), half)
        with self.assertRaisesRegex(hm.ShapeError, "dtype"):
            optional(gpu)
        gpu._engine.product.assert_not_called()

    def test_returns_and_transfer_contracts(self):
        cpu, gpu = hm.ones(2, 2), mock_gpu()

        @hm.check_shapes(x=hm.Shape("B N", device="cpu"), returns=hm.Shape("B N", device="webgpu:0"))
        def transfer(x):
            return gpu

        @hm.check_shapes(x=hm.Shape("B N", device="$owner"), returns=hm.Shape("B N", device="$owner"))
        def wrong(x):
            return gpu

        self.assertIs(transfer(cpu), gpu)
        with self.assertRaisesRegex(hm.ShapeError, "return"):
            wrong(cpu)
        with self.assertRaisesRegex(hm.ShapeError, "device cpu"):
            transfer(gpu)
        with self.assertRaisesRegex(hm.ShapeError, "GPU tensor"):
            hm.check_shapes(x=hm.Shape("M N", device="gpu"))(lambda x: x)(cpu)

    def test_ownership_and_no_implicit_copies(self):
        cpu, a, b = hm.ones(2, 2), mock_gpu(), mock_gpu(1)
        with patch.object(hm.webgpu.GPUTensor, "cpu", side_effect=AssertionError("download")):
            for op in (lambda: cpu @ a, lambda: a @ cpu, lambda: a @ b, lambda: hm.tensor(a),
                       lambda: a.addmm_(b, b), lambda: b.addmm_(a, a), lambda: a.to("metal"),
                       lambda: a.to("webgpu:0", dtype=hm.float16)):
                with self.assertRaises(hm.DeviceError):
                    op()
        a._engine.product.assert_not_called()
        b._engine.product.assert_not_called()
        with self.assertRaises(TypeError):
            copy.copy(a)
        with self.assertRaises(TypeError):
            pickle.dumps(a)
        a._engine.pid += 1
        self.assertTrue(a.closed)
        with self.assertRaises(RuntimeError):
            a.cpu()
        b.close()
        b.close()
        for op in (lambda: b.to("cpu"), lambda: hm.require_same_device(b), lambda: optional(b)):
            with self.assertRaises(RuntimeError):
                op()

    def test_preflight_rejects_bad_products(self):
        a = mock_gpu()
        half = mock_gpu(engine=a._engine, half=True)
        large = mock_gpu(engine=a._engine, shape=(4097, 1))
        with self.assertRaises(ValueError):
            a @ half
        with self.assertRaises(ValueError):
            a.addmm_(a, a)
        with self.assertRaises(ValueError):
            large.matmul(large, transpose_right=True)
        with self.assertRaises(TypeError):
            a.matmul(a, transpose_left=1)
        a._engine.product.assert_not_called()


_DEVICES = [d for d in ("metal", "webgpu") if d in hm.available_backends()]


@unittest.skipUnless(_DEVICES, "Requires a Metal or WebGPU device")
class Resident(unittest.TestCase):
    def test_upload_broadcast_transpose_and_accumulate(self):
        for gpu in _DEVICES:
            for dtype in (hm.float16, hm.float32):
                with self.subTest(device=gpu, dtype=dtype):
                    x = hm.randn(2, 1, 3, 5).to(dtype)
                    y = hm.randn(1, 4, 7, 5).to(dtype)
                    ref = x @ y.mT
                    with (x.to(gpu) as a, hm.upload(y, gpu) as b,
                          hm.zeros(2, 4, 3, 7, device=gpu) as dest,
                          a.matmul(b, transpose_right=True) as product):
                        self.assertEqual(a.device, hm.Device(gpu).resolve())
                        self.assertEqual(a.dtype, dtype)
                        self.assertEqual(a.nbytes, x.nbytes)
                        self.assertEqual(product.dtype, hm.float32)
                        self.assertIs(a.to(a.device), a)
                        self.assertFalse(a.closed)
                        self.assertIs(dest.addmm_(a, b, transpose_right=True, alpha=2.0), dest)
                        self.assertEqual(product.shape, ref.shape)
                        for actual, scale in [(product.to("cpu"), 1), (dest.cpu(), 2)]:
                            self.assertLess(max(abs(u - v * scale) for u, v in
                                                zip(actual._read(), ref._read(), strict=True)), 1e-4)
                    self.assertTrue(a.closed)

    def test_parameter_cache_tracks_liveness(self):
        for gpu in _DEVICES:
            with hm.backend(gpu):
                layer = hm.nn.Linear(2, 2, bias=False)
                p, x = layer.weight, hm.ones(2, 2)
                self.assertIsNone(p.cached_device)
                loss = layer(x).sum().backward_and_item()
                self.assertEqual(p.device, "cpu")
                self.assertEqual(p.cached_device, hm.Device(gpu).resolve())
                p._node.resident.close()
                self.assertIsNone(p.cached_device)
                self.assertAlmostEqual(layer(x).sum().item(), loss)
                self.assertIsNotNone(p.cached_device)
                hm.optim.SGD(layer.parameters()).step()
                self.assertIsNone(p.cached_device)

    def test_typed_device_round_trip(self):
        for gpu in _DEVICES:
            with (hm.tensor([[1, 2]], device=gpu) as x, hm.ones(2, 1, device=gpu) as w,
                  device_project(x, w) as result):
                self.assertEqual(result.to("cpu").item(), 3)
                self.assertEqual(hm.require_same_device(x, w, result), x.device)
                self.assertEqual(result.to("cpu", dtype=hm.float16).dtype, hm.float16)

    @unittest.skipUnless(len(_DEVICES) > 1, "Requires native Metal and WebGPU")
    def test_native_metal_and_webgpu_have_distinct_owners(self):
        with hm.ones(2, 2, device="metal") as a, hm.ones(2, 2, device="webgpu") as b:
            with self.assertRaises(hm.DeviceError):
                a @ b
            with self.assertRaises(hm.DeviceError):
                b.addmm_(a, a)
            with b.cpu().to("metal") as copied, a @ copied as result:
                self.assertEqual(result.cpu().sum().item(), 8)
