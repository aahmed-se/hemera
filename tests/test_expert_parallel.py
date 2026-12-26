"""Local stream ownership, end-to-end routed gradients and portable training state."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hemera as hm
from mini_gpt import pretrain


class ExpertParallelTests(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(23)
        self.m = hm.nn.MoE(4, 7, hm.nn.MoEConfig(shared_experts=1))
        self.x = hm.randn(2, 4, 4, requires_grad=True)
        self.cpu = ("cpu", "cpu")

    def close(self, a, b, tol=4e-5):
        for left, right in zip(a, b, strict=True):
            for x, y in zip(left, right, strict=True):
                self.assertTrue(math.isclose(x, y, abs_tol=tol, rel_tol=tol), (x, y))

    def evaluate(self, precision=None):
        self.m.zero_grad()
        self.x.zero_grad()
        valid = hm.tensor([[1., 1., 0., 0.], [1., 1., 1., 0.]])
        with hm.autocast(precision or "float16", enabled=precision is not None):
            y, routes = self.m.forward_with_routing(self.x, valid=valid)
            loss = y.square().mean() + routes.auxiliary_loss
        loss.backward_and_item(scale=0.75)
        return [v._read()[:] for v in (y, routes.indices, routes.counts, routes.weights,
                                        self.x.grad, *(p.grad for p in self.m.parameters()))]

    def test_top_k_mask_mixed_precision_and_custom_placement(self):
        for k, precision in [(1, None), (2, "float16"), (4, "bfloat16")]:
            self.m = hm.nn.MoE(4, 7, hm.nn.MoEConfig(top_k=k, shared_experts=1))
            expected = self.evaluate(precision)
            with hm.ExpertParallel(self.m, self.cpu, placement=[1, 1, 0, 0]) as ep:
                self.close(expected, self.evaluate(precision))
                self.assertEqual(ep.stats[0].experts, (2, 3))
                self.assertEqual(sum(s.backward_rows for s in ep.stats), 8 * k)
                self.assertEqual(sum(s.rows for s in ep.stats), 16 * k)
                self.assertEqual(sum(s.activation_bytes for s in ep.stats), 24 * k * 4 * 8)

    def test_idle_experts_no_upload_zero_grad_and_version_invalidation(self):
        m = hm.nn.MoE(4, 3, hm.nn.MoEConfig(top_k=1))
        m.router.load_state_dict({"weight": hm.zeros(4, 4)})
        with hm.ExpertParallel(m, self.cpu) as ep:
            loss = m(self.x).sum()
            loss.backward()
            loss.backward()
            self.assertEqual(ep.stats[1].rows, 0)
            self.assertEqual(ep.stats[1].weight_bytes, 0)
            self.assertEqual(ep.stats[0].weight_bytes, 3 * 4 * 3 * 4)
            for e in m.experts[1:]:
                for p in e.parameters():
                    self.assertFalse(any(p.grad._read()))
            m.experts[0].load_state_dict(m.experts[0].state_dict())
            with self.assertRaisesRegex(RuntimeError, "changed"):
                loss.backward()
            with hm.no_grad():
                m(self.x).tolist()
            self.assertEqual(ep.stats[0].weight_bytes, 2 * 3 * 4 * 3 * 4)

    def test_same_layer_twice_and_repeated_backward(self):
        def evaluate():
            self.m.zero_grad()
            self.x.zero_grad()
            loss = (self.m(self.x) + self.m(self.x * 0.5)).sum()
            loss.backward()
            loss.backward()
            return [p.grad._read()[:] for p in (self.x, *self.m.parameters())]
        expected = evaluate()
        with hm.ExpertParallel(self.m, self.cpu):
            self.close(expected, evaluate())

    def test_gradcheck_and_scope(self):
        with hm.ExpertParallel(self.m, self.cpu):
            x = hm.randn(1, 4, requires_grad=True)
            self.assertTrue(hm.gradcheck(self.m, x))
            self.assertTrue(all(p.grad is None for p in self.m.parameters()))
            pending = self.m(x)
            with self.assertRaises(RuntimeError), hm.ExpertParallel(self.m, self.cpu):
                self.fail()
        with self.assertRaisesRegex(RuntimeError, "inside"):
            pending.tolist()
        self.m(x).tolist()

    def test_overlap_and_failure_does_not_commit_gradients(self):
        self.m = hm.nn.MoE(4, 3, hm.nn.MoEConfig(experts=2, top_k=2))
        original = hm.StreamTensor.backward
        barrier = Barrier(2, timeout=5)

        def fail_after_grad(t, seed):
            original(t, seed)
            if barrier.wait() == 0:
                raise RuntimeError("worker failed")

        expected = self.evaluate()
        self.m.zero_grad()
        self.x.zero_grad()
        with hm.ExpertParallel(self.m, self.cpu):
            with patch.object(hm.StreamTensor, "backward", fail_after_grad):
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    self.m(self.x).sum().backward()
            self.assertTrue(all(p.grad is None for p in (self.x, *self.m.parameters())))
            self.close(expected, self.evaluate())

    def test_invalid_placement_and_adapter_alias(self):
        with self.assertRaises(ValueError):
            hm.ExpertParallel(hm.nn.Linear(2, 3), self.cpu)
        for mapping in [[0], [0, 0, 0, 0], [0, 1, 0, True], [0, 1, 1, 2]]:
            with self.assertRaises(ValueError):
                hm.ExpertParallel(self.m, self.cpu, placement=mapping)
        adapter = SimpleNamespace(info={"backend_type": "Vulkan", "vendor_id": 0x10DE})
        with patch.object(hm.webgpu, "_adapters", return_value=(adapter,)):
            with self.assertRaises(hm.DeviceError):
                hm.ExpertParallel(self.m, ["nvidia:0", "vulkan:0"])
            with self.assertRaises(ValueError):
                hm.ExpertParallel(self.m, ["nvidia:0", "nvidia:1"])
            with hm.ExpertParallel(self.m, self.cpu), hm.backend("nvidia"):
                with self.assertRaises(hm.DeviceError):
                    self.m(self.x).tolist()

    def test_cli_offline_plan_and_validation(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as log, redirect_stderr(StringIO()):
            args = ["--plan-only", "--expert-devices", "nvidia:0", "nvidia:1", "--out", tmp]
            pretrain.main([*args, "--preset", "moe"])
            self.assertIn("Experts [1, 3]", log.getvalue())
            self.assertFalse(list(Path(tmp).iterdir()))
            for extra in [[], ["--preset", "moe", "--devices", "cpu", "cpu"],
                          ["--preset", "moe", "--backend", "metal"]]:
                with self.assertRaises(SystemExit):
                    pretrain.main(args + extra)

    def test_cli_split_resume_and_portable_checkpoint(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            run = Path(tmp) / "split"
            whole = Path(tmp) / "whole"
            args = ["--preset", "moe", "--optimizer", "muon", "--accumulate", "2",
                    "--precision", "bfloat16", "--expert-devices", *self.cpu]
            pretrain.main([*args, "--steps", "2", "--out", str(whole)])
            pretrain.main([*args, "--steps", "1", "--out", str(run)])
            pretrain.main(["--resume", "--expert-devices", *self.cpu, "--steps", "1", "--out", str(run)])
            for filename in ("model.safetensors", "trainer.safetensors"):
                self.assertEqual((run / filename).read_bytes(), (whole / filename).read_bytes())
            pretrain.main(["--resume", "--steps", "1", "--out", str(run)])

    def test_cpu_coordinators(self):
        for backend in ("parallel", "accelerate"):
            if backend in hm.available_backends():
                with hm.backend(backend):
                    expected = self.evaluate()
                    with hm.ExpertParallel(self.m, self.cpu):
                        self.close(expected, self.evaluate())

    @unittest.skipUnless("metal" in hm.available_backends(), "needs Metal")
    def test_metal(self):
        expected = self.evaluate()
        with hm.ExpertParallel(self.m, ["cpu", "metal"]):
            self.close(expected, self.evaluate())

    @unittest.skipUnless(hm.webgpu.adapters(), "needs WebGPU")
    def test_webgpu(self):
        expected = self.evaluate()
        with hm.ExpertParallel(self.m, ["cpu", "webgpu:0"]):
            self.close(expected, self.evaluate())

    @unittest.skipUnless(len(hm.webgpu.adapters()) >= 2, "needs two hardware WebGPU adapters")
    def test_two_gpu(self):
        expected = self.evaluate()
        with hm.ExpertParallel(self.m, ["webgpu:0", "webgpu:1"]) as ep:
            self.close(expected, self.evaluate())
            self.assertTrue(all(s.gradient_bytes for s in ep.stats))
