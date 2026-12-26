"""Deterministic ordering checks, followed by the same numerical cases on available GPUs."""
from array import array
import asyncio
import copy
from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event as Gate
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import streams
from examples.pipeline import project_batches


DEVICES = ["cpu"] + [d for d in ("metal", "webgpu") if d in hm.available_backends()]


def pause(started, resume):
    started.set()
    if not resume.wait(10):
        raise TimeoutError("Test worker did not receive the release signal")


class Ordering(unittest.TestCase):
    def test_overlapping_work_and_queued_ownership(self):
        started, resume = Gate(), Gate()
        run = streams._multiply

        def blocked(*args):
            pause(started, resume)
            run(*args)

        with hm.Stream("cpu") as stream, patch.object(streams, "_multiply", blocked):
            x = stream.upload(hm.ones(2, 3))
            w = stream.upload(hm.ones(3, 2))
            y = x @ w
            try:
                self.assertTrue(started.wait(5))
                with self.assertRaises(TimeoutError):
                    y.wait(0)
                self.assertFalse(y.event.done())
                # Both transfer workers can run while the compute worker is busy.
                z = stream.upload(hm.ones(2, 3) * 4)
                self.assertEqual(z.cpu_async().wait(5).sum().item(), 24)
                first = y.cpu_async()
                x.close()
                w.close()
                y.close()
                self.assertEqual(stream.stats.pooled_bytes, 0)
                self.assertFalse(first.done())
                self.assertEqual(stream.stats.reuses, 0)
            finally:
                resume.set()
            self.assertEqual(first.wait(5).tolist(), [[3, 3], [3, 3]])
            self.assertEqual(stream.stats.pooled_bytes, 64)
            self.assertEqual(z.cpu().sum().item(), 24)
            self.assertIsInstance(stream.stats, hm.StreamStats)
        self.assertEqual(stream.stats.pooled_bytes, 0)
        self.assertTrue(z.closed)
        self.assertTrue(first.done())
        self.assertEqual(first.wait().sum().item(), 12)

    def test_copy_waits_for_earlier_reader_and_snapshots_views(self):
        started, resume = Gate(), Gate()
        run = streams._download

        def blocked(slot):
            pause(started, resume)
            return run(slot)

        with hm.Stream("cpu") as stream, patch.object(streams, "_download", blocked):
            x = stream.upload(hm.ones(2, 2))
            before = x.cpu_async()
            try:
                self.assertTrue(started.wait(5))
                data = array("f", [2, 3, 4, 5])
                view = hm.from_buffer(data, shape=(2, 2), copy=False).mT
                x.copy_(view)
                data[0] = 123
                self.assertFalse(x.event.done())
                after = x.cpu_async()
                x.close()
                self.assertEqual(stream.stats.pooled_bytes, 0)
            finally:
                resume.set()
            self.assertEqual(before.wait(5).tolist(), [[1, 1], [1, 1]])
            self.assertEqual(after.wait(5).tolist(), [[2, 4], [3, 5]])

    def test_failure_propagates_to_dependents_and_close(self):
        started, resume = Gate(), Gate()

        def fail(*args):
            pause(started, resume)
            raise ValueError("simulated GPU failure")

        stream = hm.Stream("cpu")
        with patch.object(streams, "_multiply", fail), patch.object(streams, "_download") as read:
            x = stream.upload(hm.ones(2, 2))
            y = x @ x
            try:
                self.assertTrue(started.wait(5))
                event = y.cpu_async()
                y.close()
                x.close()
            finally:
                resume.set()
            for operation in (lambda: event.wait(5), stream.synchronize, stream.close):
                with self.assertRaisesRegex(ValueError, "simulated GPU failure"):
                    operation()
            read.assert_not_called()
        self.assertEqual(stream.stats.pooled_bytes, 0)
        self.assertEqual(stream.stats.completed, stream.stats.submitted)
        stream.close()

    def test_backpressure_and_close_during_execution(self):
        started, resume, second, retry = Gate(), Gate(), Gate(), Gate()
        run = streams._copy

        def blocked(*args):
            pause(started, resume)
            run(*args)

        with ThreadPoolExecutor(2) as callers, patch.object(streams, "_copy", blocked):
            stream = hm.Stream("cpu", max_pending=1)
            a = stream.upload(hm.ones(2, 2))

            def submit():
                second.set()
                return stream.upload(hm.ones(2, 2))

            def close_again():
                retry.set()
                stream.close()

            try:
                self.assertTrue(started.wait(5))
                pending = callers.submit(submit)
                self.assertTrue(second.wait(5))
                closing = callers.submit(stream.close)
                with self.assertRaisesRegex(RuntimeError, "Closed"):
                    pending.result(5)
                self.assertFalse(closing.done())
                also_closing = callers.submit(close_again)
                self.assertTrue(retry.wait(5))
                with self.assertRaises(TimeoutError):
                    also_closing.result(0.05)
            finally:
                resume.set()
            closing.result(5)
            also_closing.result(5)
            self.assertEqual(stream.stats.peak_pending, 1)
            self.assertTrue(a.closed)
            self.assertEqual(stream.stats.pooled_bytes, 0)

    def test_wait_cancellation_keeps_buffer_lease(self):
        started, resume = Gate(), Gate()
        run = streams._download

        def blocked(slot):
            pause(started, resume)
            return run(slot)

        async def observe(event):
            return await event

        async def cancel(event):
            task = asyncio.create_task(observe(event))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(event.done())
            self.assertEqual(stream.stats.pooled_bytes, 0)
            resume.set()
            self.assertEqual((await event).sum().item(), 4)

        with hm.Stream("cpu") as stream, patch.object(streams, "_download", blocked):
            x = stream.upload(hm.ones(2, 2))
            event = x.cpu_async()
            x.close()
            try:
                self.assertTrue(started.wait(5))
                asyncio.run(cancel(event))
            finally:
                resume.set()
            self.assertEqual(stream.stats.pooled_bytes, 16)

    def test_stream_contracts_and_ownership_boundaries(self):
        @hm.check_shapes
        def twice[M, N](x: hm.StreamTensor[M, N]) -> hm.StreamTensor[M, N]:
            return x

        with hm.Stream("cpu") as s, hm.Stream("cpu") as other:
            x = s.upload(hm.ones(2, 2))
            self.assertIs(twice(x), x)
            self.assertEqual(x.device, "cpu")
            self.assertEqual(hm.require_same_device(x), "cpu")
            with self.assertRaises(hm.ShapeError):
                twice(hm.ones(2, 2))
            with self.assertRaises(hm.ShapeError):
                hm.check_shapes(x=hm.Shape("M N", device="gpu"))(lambda x: x)(x)
            for outside in (other.upload(hm.ones(2, 2)), hm.ones(2, 2)):
                with self.assertRaises(hm.DeviceError):
                    x.matmul(outside)
            with self.assertRaises(hm.DeviceError):
                hm.tensor(x)
            with self.assertRaises(TypeError):
                copy.copy(x)
            with self.assertRaises(ValueError):
                x.copy_(hm.zeros(1))
            with self.assertRaises(ValueError):
                x.addmm_(x, x)
            with self.assertRaises(hm.DeviceError):
                s.upload(hm.ones(2, 2, requires_grad=True))
            with self.assertRaises(hm.DeviceError):
                s.upload(hm.ones(2), dtype=hm.bfloat16)
            with self.assertRaises(hm.DeviceError):
                s.upload(hm.zeros(3, dtype=hm.int32), dtype=hm.float32)
            event = x.event
            with patch.object(s, "_pid", os.getpid() + 1):
                self.assertTrue(x.closed)
                with self.assertRaises(RuntimeError):
                    s.synchronize()
            with patch.object(event, "_pid", os.getpid() + 1):
                with self.assertRaises(RuntimeError):
                    event.wait()
            x.close()
            with self.assertRaises(RuntimeError):
                x.cpu_async()
        for bad in (dict(max_pending=True), dict(max_pending=0), dict(pool_bytes=-1)):
            with self.assertRaises(ValueError):
                hm.Stream("cpu", **bad)

    def test_fp16_error_is_not_silently_reused(self):
        for device in DEVICES:
            with self.subTest(device=device):
                stream = hm.Stream(device)
                x = stream.upload(hm.ones(1), dtype=hm.float16).wait()
                x.copy_(hm.tensor([90000.0]))
                with self.assertRaises((ValueError, OverflowError)):
                    x.event.wait(5)
                with self.assertRaises((ValueError, OverflowError)):
                    stream.close()
                self.assertEqual(stream.stats.pooled_bytes, 0)


class Products(unittest.TestCase):
    def test_reused_product_overwrites_nonfinite_storage(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device) as s:
                a = s.upload(hm.ones(1, 2))
                b = s.upload(hm.ones(2, 1))
                s.upload(hm.tensor([[float("nan")]])).wait().close()
                self.assertEqual((a @ b).cpu().item(), 2)
                self.assertEqual(s.stats.reuses, 1)

    def test_reuse_and_ordering(self):
        for device in DEVICES:
            for dtype in (hm.float16, hm.float32):
                with self.subTest(device=device, dtype=dtype), hm.Stream(device, max_pending=4) as s:
                    a = s.upload(hm.tensor([[1.0, 2.0, 3.0]]), dtype=dtype)
                    b = s.upload(hm.tensor([[4.0, 5.0, 6.0]]), dtype=dtype)
                    y = a.matmul(b, transpose_right=True)
                    before = y.cpu_async()
                    y.addmm_(a, b, alpha=-0.5, beta=0.75, transpose_right=True)
                    middle = y.cpu_async()
                    a.copy_(hm.tensor([[0., 2., 1.]]))
                    y.addmm_(a, b, beta=0, transpose_right=True)
                    after = y.cpu_async()
                    y.close()
                    self.assertEqual([e.wait(10).item() for e in (before, middle, after)], [32, 8, 16])
                    # A fresh logical tensor can use y's physical allocation.
                    with a.matmul(b, transpose_right=True) as z:
                        self.assertEqual(z.cpu().item(), 16)
                    self.assertEqual(s.stats.reuses, 1)
                    a.close()
                    with s.upload(hm.ones(1, 3), dtype=dtype) as changed:
                        self.assertEqual(changed.cpu().tolist(), [[1, 1, 1]])
                    self.assertEqual(s.stats.reuses, 2)
                    self.assertLessEqual(s.stats.peak_pending, 4)
                    self.assertEqual(s.stats.completed, s.stats.submitted)
                    self.assertEqual(before.wait().item(), 32)

    def test_batched_mixed_precision_and_pool_cap(self):
        for device in DEVICES:
            with self.subTest(device=device), hm.Stream(device, pool_bytes=12) as s:
                x = s.upload(hm.ones(2, 1, 2, 3), dtype=hm.float16)
                w = s.upload(hm.ones(1, 4, 3, 5), dtype=hm.float16)
                z = x @ w
                self.assertEqual(z.shape, (2, 4, 2, 5))
                self.assertEqual(z.dtype, hm.float32)
                self.assertEqual(z.cpu().sum().item(), 240)
                for buffer in (x, w, z):
                    buffer.close()
                self.assertEqual(s.stats.pooled_bytes, 0)
                for _ in range(3):
                    s.upload(hm.ones(3)).wait().close()
                self.assertEqual(s.stats.reuses, 2)
                self.assertEqual(s.stats.pooled_bytes, 12)

    def test_double_buffered_pipeline(self):
        for device in DEVICES:
            with self.subTest(device=device):
                values = project_batches(device, 12)
                self.assertEqual([x.sum().item() for x in values], [4096 * (i + 1) for i in range(12)])
