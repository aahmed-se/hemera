"""Contracts for typed owners, shared layouts and differentiable views."""
from array import array
import gc
import mmap
from pathlib import Path
import tempfile
import unittest

import hemera as hm


class Buffers(unittest.TestCase):
    def test_borrow_pins_exporter_and_copies_are_independent(self):
        src = array("f", [1, 2, 3, 4])
        shared = hm.from_buffer(src, shape=(2, 2), copy=False)
        owned = hm.from_buffer(src, shape=(2, 2))
        view = shared[:, 1]
        del shared
        src[1] = 17
        self.assertEqual(view.tolist(), [17, 4])
        self.assertEqual(owned.tolist(), [[1, 2], [3, 4]])
        self.assertEqual((view.nbytes, view.storage_nbytes), (8, 16))
        with self.assertRaises(BufferError):
            src.append(5)
        del view
        src.append(5)

    def test_scoped_storage_accounting(self):
        with hm.profile_storage() as stats:
            a = hm.from_buffer(array("f", [1, 2, 3, 4]), copy=False)
            b = a.view(2, 2).T
            self.assertEqual(b.sum().item(), 10)
            hm.zeros(5, dtype=hm.float16)
        self.assertEqual(stats.owned_bytes, 10)
        self.assertEqual(stats.borrowed_bytes, 16)
        self.assertEqual(stats.views, 2)
        self.assertEqual(stats.tape_input_bytes, 16)

    def test_memory_mapped_inputs(self):
        with mmap.mmap(-1, 8) as page:
            page[:] = array("f", [1, 2]).tobytes()
            t = hm.from_buffer(page, copy=False, dtype=hm.float32)
            exported = memoryview(t)
            self.assertTrue(exported.readonly)
            self.assertEqual(exported.format, "f")
            del t
            page[:] = array("f", [4, 5]).tobytes()
            self.assertEqual(exported.tolist(), [4, 5])
            exported.release()

    def test_readonly_and_shapes(self):
        t = hm.from_buffer(array("i", [1, 2, 3, 4]).tobytes(), dtype=hm.int32, shape=(2, 2), copy=False)
        self.assertEqual(memoryview(t).tolist(), [[1, 2], [3, 4]])
        self.assertEqual(memoryview(t[1, 1]).tolist(), 4)
        with self.assertRaises(BufferError):
            memoryview(t.T)
        with self.assertRaises(ValueError):
            hm.from_buffer(b"bad", dtype=hm.int32)
        with self.assertRaises(ValueError):
            hm.from_buffer(array("f", [1]), shape=(4,))
        with self.assertRaises(TypeError):
            hm.from_buffer(array("i", [1]), dtype=hm.float32)
        with self.assertRaises(BufferError):
            hm.from_buffer(memoryview(b"abcdef")[::2], copy=False)
        self.assertEqual(hm.from_buffer(memoryview(b"abcdef")[::2]).tolist(), [97, 99, 101])

    def test_bulk_copy_and_dtype_inference(self):
        mv = memoryview(array("f", range(12))).cast("B").cast("f", [3, 4])
        x = hm.tensor(mv)
        mv[0, 0] = 3
        self.assertEqual(x[0, 0].item(), 0)
        self.assertEqual(x.shape, (3, 4))
        self.assertEqual(hm.from_buffer(array("q", [2**54 + 3])).item(), 2**54 + 3)
        self.assertEqual(hm.from_buffer(b"ab").dtype, hm.uint8)

    def test_mutated_borrow_is_detected_before_backward(self):
        values = array("f", [4, 3])
        a = hm.from_buffer(values, copy=False)
        b = hm.ones(2, requires_grad=True)
        loss = (a * b).sum()
        self.assertEqual(loss.item(), 7)
        values[0] = 0
        with self.assertRaisesRegex(RuntimeError, "borrowed buffer"):
            loss.backward()
        self.assertIsNone(b.grad)
        (a * b).sum().backward()
        self.assertEqual(b.grad.tolist(), [0, 3])


class Layouts(unittest.TestCase):
    def test_reshape_offset_and_strides(self):
        x = hm.tensor([[1, 2, 3], [4, 5, 6]])
        for view in (x.T, x[:, :2], x.view(3, 2), x[1, None, ...], x[-1]):
            self.assertTrue(x.shares_storage(view))
        self.assertEqual(x.T.strides, (1, 3))
        self.assertEqual(x[1:].view(-1).storage_offset, 3)
        self.assertFalse(x.T.is_contiguous())
        self.assertFalse(x.T.contiguous().shares_storage(x))
        self.assertEqual(x.T.reshape(6).tolist(), [1, 4, 2, 5, 3, 6])
        with self.assertRaises(BufferError):
            x.T.view(6)
        self.assertFalse(x.reshape(2, 3, copy=True).shares_storage(x))
        self.assertEqual(x[::-1, ::-2].tolist(), [[6, 4], [3, 1]])
        self.assertEqual(x[None, ..., -1].tolist(), [[3, 6]])

    def test_bad_slices(self):
        x = hm.ones(2, 3)
        for key in (3, -4, (0, 0, 0), (..., ...)):
            with self.assertRaises(IndexError):
                x[key]
        for key in (slice(0, 0), slice(None, None, 0)):
            with self.assertRaises(ValueError):
                x[key]

    def test_gradients_and_overlap(self):
        x = hm.tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
        loss = (x[:, 1:].sum() + x[:, ::-2].sum() + x.T[1, 0])
        loss.backward()
        self.assertEqual(x.grad.tolist(), [[1, 2, 2], [1, 1, 2]])
        self.assertTrue(hm.gradcheck(lambda a: (a * 0.5).T[::-1, :].contiguous().view(6), x))
        x.zero_grad()
        x.T[0, 1].backward()
        self.assertEqual(x.grad.tolist(), [[0, 0, 0], [1, 0, 0]])
        with hm.no_grad():
            self.assertFalse(x[1].requires_grad)

    def test_packed_gradient_accumulation(self):
        leaves = [hm.tensor([i, 2], requires_grad=True) for i in range(5)]
        constant = hm.tensor([7, 4])
        def loss():
            return sum((x * constant).sum() for x in leaves)
        loss().backward()
        loss().backward()
        for x in leaves:
            self.assertEqual(x.grad.tolist(), [14, 8])
        leaves[3].zero_grad()
        loss().backward()
        self.assertEqual(leaves[3].grad.tolist(), [7, 4])
        self.assertEqual(leaves[4].grad.tolist(), [21, 12])
        self.assertEqual(constant.tolist(), [7, 4])

    def test_parameter_version(self):
        p = hm.tensor([1, 2, 3], requires_grad=True)
        view = p[::-1]
        view.sum().backward()
        hm.optim.SGD([p], lr=1).step()
        self.assertEqual(view.tolist(), [3, 2, 1])
        self.assertEqual(p.tolist(), [0, 1, 2])
        with self.assertRaises(RuntimeError):
            view.sum().backward()


class Types(unittest.TestCase):
    def test_exact_integers_and_promotion(self):
        n = 2**57 + 3
        x = hm.tensor([[n, 1], [2, 3]], dtype=hm.int64)
        self.assertEqual((x + hm.tensor([1, 2], dtype=hm.int64)).tolist(), [[n+1, 3], [3, 5]])
        self.assertEqual(x.sum(0).tolist(), [n+2, 4])
        self.assertEqual((x - 1).sum().item(), n+2)
        with self.assertRaises(OverflowError):
            hm.tensor([256], dtype=hm.uint8)
        with self.assertRaises(ValueError):
            hm.tensor([0.2]).to(hm.int32)
        with self.assertRaises(ValueError):
            hm.tensor([2], dtype=hm.bool)
        with self.assertRaises(TypeError):
            hm.ones(1, dtype=hm.int32, requires_grad=True)
        with self.assertRaises(TypeError):
            x + hm.ones(2)
        with self.assertRaises(OverflowError):
            hm.ones(3, 2).gather_rows(x).tolist()

    def test_half_storage_and_optimizer(self):
        for dtype in (hm.float16, hm.bfloat16):
            x = hm.tensor([[1, 2]], dtype=dtype, requires_grad=True)
            self.assertEqual(x.nbytes, 4)
            out = x @ x.T
            self.assertEqual(out.dtype, hm.float32)
            self.assertEqual(out.backward_and_item(), 5)
            self.assertEqual(x.grad.tolist(), [[2, 4]])
            self.assertEqual(x.grad.dtype, hm.float32)
            hm.nn.clip_grad_norm_([x], 10)
            hm.optim.SGD([x], lr=0.5).step()
            self.assertEqual(x.dtype, dtype)
            self.assertEqual(x.tolist(), [[0, 0]])
        with self.assertRaisesRegex(ValueError, "FP16"):
            hm.tensor([70000], dtype=hm.float16)

    def test_bfloat_autocast(self):
        x = hm.tensor([[1.00390625, 1.01171875]], requires_grad=True)
        w = hm.ones(2, 1)
        with hm.autocast(hm.bfloat16):
            result = x @ w
        self.assertEqual(result.backward_and_item(), 2.015625)
        self.assertEqual(x.grad.tolist(), [[1, 1]])
        self.assertNotEqual((x @ hm.tensor([[2], [1]])).item(), 3.015625)

    def test_batch_preserves_types_and_shapes(self):
        x, y = hm.ByteCorpus(b"abcdef", context_length=2, batch_size=3).batch(0)
        self.assertEqual(x.dtype, hm.int32)
        a, b = next(iter(hm.DataLoader(hm.TensorDataset(x, y), batch_size=2)))
        self.assertEqual((a.dtype, b.dtype), (hm.int32, hm.int32))
        e = hm.nn.Embedding(256, 4)
        e(a).sum().backward()
        self.assertEqual(e.weight.grad.sum().item(), 16)
        q = hm.ones(1, 2, 2)
        mask = hm.tensor([[True, True]], dtype=hm.bool)
        self.assertIs(mask[0, 1].item(), True)
        self.assertEqual(hm.nn.scaled_dot_product_attention(q, q, q, key_padding_mask=mask).sum().item(), 0)

    def test_checkpoints_and_contracts(self):
        @hm.check_shapes(ids=hm.Shape("batch time", dtype=hm.int32))
        def first(ids):
            return ids[:, 0]
        self.assertEqual(first(hm.ones(2, 3, dtype=hm.int32)).shape, (2,))
        with self.assertRaises(hm.ShapeError):
            first(hm.ones(2, 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "typed.json"
            values = {str(dtype): hm.ones(3, dtype=dtype) for dtype in hm.DType}
            values["big"] = hm.tensor(2**60 + 5, dtype=hm.int64)
            hm.save(values, path)
            saved = hm.load(path)
            for k, x in values.items():
                self.assertEqual(saved[k].dtype, x.dtype)
                self.assertEqual(saved[k].tolist(), x.tolist())


class Interop(unittest.TestCase):
    def test_dlpack_lifetime_and_single_consumption(self):
        for version in (None, (1, 0)):
            data = array("i", [1, 2])
            x = hm.from_buffer(data, copy=False)
            capsule = x.__dlpack__(max_version=version)
            y = hm.from_dlpack(capsule)
            with self.assertRaises(ValueError):
                hm.from_dlpack(capsule)
            del x, capsule
            gc.collect()
            data[1] = 42
            self.assertEqual(y.tolist(), [1, 42])
            pinned = memoryview(y)
            del y
            gc.collect()
            self.assertEqual(pinned.tolist(), [1, 42])
            pinned.release()
            gc.collect()
            data.append(1)

    def test_dlpack_copies_and_errors(self):
        t = hm.ones(2, 3)
        self.assertEqual(hm.from_dlpack(t, copy=True).tolist(), t.tolist())
        with self.assertRaises(BufferError):
            hm.from_dlpack(t.T, copy=False)
        with self.assertRaises(BufferError):
            hm.ones(2, requires_grad=True).__dlpack__()
        with self.assertRaises(BufferError):
            t.__dlpack__(dl_device=(2, 0))
        with self.assertRaises(ValueError):
            hm.from_dlpack(None)
        capsule = t.__dlpack__()
        del capsule
        gc.collect()

    def test_numpy_when_installed(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy unavailable")
        a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        x = hm.from_numpy(a, copy=False)
        v = x[..., ::-2].transpose(0, 2).numpy(copy=False)
        self.assertFalse(v.flags.writeable)
        self.assertTrue(np.shares_memory(a, v))
        np.testing.assert_equal(v, a[..., ::-2].swapaxes(0, 2))
        self.assertFalse(np.shares_memory(a, x.numpy()))
        np.testing.assert_equal(np.from_dlpack(x), a)
        with self.assertRaises(BufferError):
            hm.from_numpy(a.T, copy=False)
        np.testing.assert_equal(hm.from_numpy(a.T).numpy(), a.T)
