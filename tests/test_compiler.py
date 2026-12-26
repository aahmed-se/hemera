"""Graph guards, cache lifetime, compiler rewrites and device parity."""
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import nn
from mini_gpt import pretrain
from mini_gpt.model import CONFIG


class CompilerTests(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(43)

    def close(self, a, b, tol=3e-5):
        self.assertEqual(a.shape, b.shape)
        for x, y in zip(a._read(), b._read(), strict=True):
            self.assertTrue(math.isclose(x, y, abs_tol=tol, rel_tol=tol), (x, y))

    def test_fused_forward_backward_and_numerical_check(self):
        def loss(x, y, w):
            return nn.rms_norm(nn.swiglu(x, y), w).square().mean()

        function = hm.compile(loss)
        for dims in ((2, 3), (3, 4, 5)):
            args = [hm.randn(*shape, requires_grad=True) for shape in (dims, dims, dims[-1:])]
            out = loss(*args)
            out.backward_and_item(scale=-0.3)
            grads = [x.grad for x in args]
            for x in args:
                x.zero_grad()
            y = function(*args)
            self.close(out, y)
            y.backward_and_item(scale=-0.3)
            for g, x in zip(grads, args):
                self.close(g, x.grad)
        self.assertEqual(function.stats.plans, 2)
        self.assertEqual(function.stats.hits, 2)
        self.assertEqual(function.stats.swiglu, 4)
        self.assertEqual(function.stats.weighted_rms, 4)
        self.assertEqual(function.stats.square_reduce, 4)
        self.assertTrue(hm.gradcheck(function, [hm.randn(2, 4, requires_grad=True) for _ in range(2)]
                                     + [hm.randn(4, requires_grad=True)]))

    def test_cache_rebinds_live_values_and_skips_lowering(self):
        @hm.compile
        def step(x, shift):
            return (x + shift).square().sum()

        self.assertEqual(step(hm.ones(2), 1.).item(), 8.)
        with patch("hemera.compiler._lower", side_effect=AssertionError("unexpected recompile")):
            self.assertEqual(step(hm.zeros(2), 3.).item(), 18.)
        self.assertEqual(step.stats.hits, 1)
        step.compiler.clear()
        self.assertEqual(step.stats.plans, 0)
        self.assertEqual(step(hm.zeros(2), 3.).item(), 18.)
        self.assertEqual(step.stats.misses, 2)

    def test_alias_guard_dag_fanout_and_topology(self):
        f = hm.compile(lambda x, y: (x * y).sum())
        x, y = hm.ones(7), hm.ones(7) * 2.
        self.assertEqual(f(x, x).item(), 7.)
        self.assertEqual(f(x, y.detach()).item(), 14.)
        self.assertEqual(f.stats.square_reduce, 1)
        self.assertEqual(f.stats.plans, 2)

        @hm.compile
        def shared(x, b):
            unit = x.silu()
            return unit * b + unit

        self.close(shared(x, y), x.silu() * y + x.silu())
        self.assertEqual(shared.stats.swiglu, 0)
        branch = hm.compile(lambda t: t.square().sum() if t.item() > 0 else t.exp().sum())
        self.assertEqual(branch(hm.tensor([2.])).item(), 4.)
        self.assertAlmostEqual(branch(hm.tensor([-2.])).item(), math.exp(-2))
        self.assertEqual(branch.stats.misses, 2)

    def test_epsilon_guard_and_gradient(self):
        f = hm.compile(lambda x, w, e: (x * (x.square().mean(-1, keepdim=True) + e).rsqrt()) * w)
        w, x = hm.ones(3), hm.randn(4, 3)
        self.close(f(x, w, 1e-6), nn.rms_norm(x, w))
        self.close(f(x, w, 0.1), nn.rms_norm(x, w, 0.1))
        self.assertEqual(f.stats.weighted_rms, 1)
        eps = hm.tensor(1e-6, requires_grad=True)
        f(x, w, eps).sum().backward()
        self.assertNotEqual(eps.grad.item(), 0.)
        self.assertEqual(f.stats.weighted_rms, 1)

    def test_bound_and_concurrent_replay(self):
        with self.assertRaises(ValueError):
            hm.GraphCompiler(max_plans=0)
        f = hm.compile(lambda x: x.square().mean(), max_plans=2)
        for n in (2, 3, 2, 5, 3):
            self.assertEqual(f(hm.ones(n)).item(), 1.)
        self.assertEqual((f.stats.plans, f.stats.hits, f.stats.evictions), (2, 1, 2))
        with ThreadPoolExecutor(max_workers=4) as pool:
            actual = list(pool.map(lambda i: f(hm.tensor([i, i, i])).item(), range(16)))
        self.assertEqual(actual, [i*i for i in range(16)])

    def test_borrowed_and_retired_guards(self):
        f = hm.compile(lambda t: t.square().sum())
        buf = array("f", [2., 4.])
        x = hm.from_buffer(buf, copy=False, requires_grad=True)
        old = f(x)
        self.assertEqual(old.item(), 20.)
        buf[0] = 3.
        with self.assertRaisesRegex(RuntimeError, "borrowed buffer changed"):
            old.backward()
        self.assertEqual(f(x).item(), 25.)
        w = nn.Parameter(hm.randn(3, 3))
        previous = f(w)
        previous.backward()
        hm.optim.SGD([w], lr=0.1).step()
        with self.assertRaisesRegex(RuntimeError, "parameter changed"):
            previous.backward()
        self.close(f(w), w.square().sum())

    def test_dropout_seeds_rebound_and_checkpoint_replay(self):
        for checkpoint in (True, False):
            m = nn.CausalLM(replace(CONFIG, dropout=0.3), checkpoint_blocks=checkpoint)
            x = hm.tensor([[4, 9, 12, 8]], dtype=hm.int32)
            f = hm.compile(m.loss)
            hm.manual_seed(61)
            expected = [m.loss(x, x).item() for _ in range(3)]
            hm.manual_seed(61)
            actual = [f(x, x).backward_and_item() for _ in range(3)]
            self.assertEqual(expected, actual)
            self.assertEqual(f.stats.hits, 2)
            self.assertNotEqual(actual[0], actual[1])

    def test_inference_and_profiler(self):
        f = hm.compile(lambda x: nn.swiglu(x, x).square().sum())
        x = hm.randn(7, requires_grad=True)
        with hm.profiler.profile() as p, hm.no_grad():
            result = f(x)
            self.assertFalse(result.requires_grad)
            self.assertTrue(result.is_leaf)
            self.close(result, f(x))
        events = [e["args"] for e in p.trace()["traceEvents"] if e.get("cat") == "compiler"]
        self.assertEqual([e["cache"] for e in events], ["miss", "hit"])
        self.assertLess(events[0]["instructions"], events[0]["graph_nodes"])
        self.assertEqual(events[0]["square_reduce"], 1)
        native = [e["args"]["ops"] for e in p.trace()["traceEvents"] if e.get("cat") == "native"]
        self.assertEqual(native[0], {"swiglu": 1, "sum_square": 1})

    def test_quantized_fallback_does_not_capture_weights(self):
        x = hm.ones(2, 3, requires_grad=True)
        f = hm.compile(lambda q: q.linear(x))
        for i in (1, 3):
            q = hm.quantize(hm.ones(4, 3)*i, "int4")
            self.close(f(q), q.linear(x))
        self.assertEqual((f.stats.plans, f.stats.fallbacks), (0, 2))

    def test_resident_stream_dispatch_and_gradients(self):
        x, y, seed = hm.randn(3, 17), hm.randn(3, 17), hm.randn(3, 17)

        def run(device, fn):
            with hm.Stream(device) as s:
                a, b = s.parameter(x), s.parameter(y)
                z = fn(a, b)
                z.backward(s.upload(seed))
                values = [t.cpu() for t in (z, a.grad, b.grad)]
                return values, s.stats.submitted

        for device in ("cpu", "metal", "webgpu"):
            if device != "cpu" and device not in hm.available_backends():
                continue
            ref, before = run(device, nn.swiglu)
            compiled = hm.compile(nn.swiglu)
            actual, after = run(device, compiled)
            self.assertEqual(compiled.stats.stream_swiglu, 1)
            self.assertLess(after, before)
            for a, b in zip(actual, ref, strict=True):
                self.close(a, b)

    def test_backends_axes_and_precision(self):
        f = hm.compile(lambda x, w, axis: (x @ w.T).sum(axis))
        w = nn.Parameter(hm.randn(4, 4))
        x = hm.randn(4, 4)
        for backend in hm.available_backends():
            with hm.backend(backend):
                for precision in ("float32", "float16", "bfloat16"):
                    with hm.autocast("float16" if precision == "float32" else precision,
                                     enabled=precision != "float32"):
                        for axis in (0, 1):
                            self.close(f(x, w, axis), (x @ w.T).sum(axis))
        self.assertEqual(f.stats.misses, len(hm.available_backends()) * 6)

    def test_moe_cache_rebinds_placement_and_preserves_gradients(self):
        m = nn.CausalLM(replace(CONFIG, hidden=32, moe=nn.MoEConfig(), dropout=0.))
        x = hm.tensor([[1, 2, 3, 4, 5]])
        f = hm.compile(m.loss)
        m.loss(x, x).backward()
        grads = [p.grad for p in m.parameters()]
        for placement in [(1, 1, 0, 0), (0, 1, 0, 1)]:
            m.zero_grad()
            with hm.ExpertParallel(m, ("cpu", "cpu"), placement=placement):
                f(x, x).backward()
            for p, g in zip(m.parameters(), grads):
                self.close(g, p.grad)
        self.assertEqual(f.stats.hits, 1)
        self.assertGreater(f.stats.stream_swiglu, 0)

    def test_compiled_moe_resume(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as log:
            a, b = (Path(tmp) / name for name in ("a", "b"))
            args = ["--preset", "moe", "--precision", "bfloat16", "--optimizer", "muon", "--pack"]
            flags = ["--compile", "--expert-devices", "cpu", "cpu"]
            pretrain.main([*args, *flags, "--steps", "3", "--out", str(a)])
            pretrain.main([*args, *flags, "--steps", "1", "--out", str(b)])
            pretrain.main(["--resume", *flags, "--steps", "2", "--out", str(b)])
            self.assertIn("Graph plans 1   Hits 2", log.getvalue())
            for f in ("trainer.safetensors", "model.safetensors"):
                self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())
            pretrain.main(["--resume", "--steps", "1", "--out", str(b)])
