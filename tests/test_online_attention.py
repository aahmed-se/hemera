"""Resident online softmax, reverse replay and score allocation bounds."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from hemera._grouped_attention import GroupedAttention
from mini_gpt import benchmark_attention, train_indexed, verify_indexed


class OnlineTests(unittest.TestCase):
    def setUp(self):
        hm.manual_seed(58)

    def close(self, got, expected, tol=3e-5):
        self.assertEqual(got.shape, expected.shape)
        self.assertTrue(all(map(math.isfinite, got._read())))
        self.assertLess(max(abs(x-y) for x, y in zip(got._read(), expected._read(), strict=True)), tol)

    def test_rectangular_causal_and_unmasked_with_partial_gradients(self):
        for m, n, causal, tracked in [(35, 279, True, (True, True, True)),
                                      (154, 131, True, (True, False, True)),
                                      (3, 257, False, (False, True, False)),
                                      (1, 129, False, (False, False, True)),
                                      (1, 1, True, (True, True, True))]:
            with self.subTest(m=m, n=n), hm.Stream("cpu") as s:
                data = (hm.randn(m, 4), hm.randn(n, 4), hm.randn(n, 7))
                seed = hm.randn(m, 7)
                expected = [hm.nn.Parameter(x) for x in data]
                ref = hm.nn.scaled_dot_product_attention(*expected, is_causal=causal, implementation="dense")
                ref.backward(seed)
                xs = [s.upload(x, requires_grad=flag) for x, flag in zip(data, tracked, strict=True)]
                out = hm.nn.scaled_dot_product_attention(*xs, is_causal=causal, implementation="online")
                out.backward(s.upload(seed))
                self.close(out.cpu(), ref)
                for t, base in zip(xs, expected, strict=True):
                    if t.requires_grad:
                        self.close(t.grad.cpu(), base.grad)
                    else:
                        self.assertIsNone(t.grad)

    def test_late_maximum_rescales_mass_and_numerator(self):
        with hm.Stream("cpu") as s:
            query = s.parameter(hm.ones(2, 1))
            key = s.parameter(hm.tensor([[-1000.]] * 128 + [[1000.], [1000.]]))
            value = s.parameter(hm.tensor([[50.]] * 128 + [[2.], [4.]]))
            y = hm.nn.scaled_dot_product_attention(query, key, value, implementation="online")
            y.sum().backward()
            self.close(y.cpu(), hm.tensor([[3.], [3.]]))
            self.close(value.grad.cpu(), hm.tensor([[0.]] * 128 + [[1.], [1.]]))
            self.close(key.grad.cpu(), hm.tensor([[0.]] * 128 + [[-1.], [1.]]))

    def grouped(self, device, kv, tile, time=141):
        cfg = hm.nn.DecoderConfig(width=16, heads=4, kv_heads=kv, context_length=time)
        data = [hm.randn(2, time, d) for d in (16, 4*kv, 4*kv)]
        seed = hm.randn(2, time, 16)

        def run(backend, mode):
            with hm.Stream(backend, webgpu_batch_size=16) as s:
                plan = GroupedAttention(s, replace(cfg, attention=mode), 2, time, tile)
                xs = [s.parameter(x) for x in data]
                grad = s.upload(seed)
                before = s.stats
                y = plan(*xs)
                y.backward(grad)
                s.synchronize()
                self.assertEqual(s.stats.download_bytes, 0)
                self.assertEqual(s.stats.uploads, before.uploads)
                return [z.cpu() for z in (y, *(x.grad for x in xs))]

        ref = run("cpu", "streaming")
        for actual, expected in zip(run(device, "online"), ref, strict=True):
            self.close(actual, expected)

    def test_batched_mqa_gqa_mha_odd_tiles_and_tails(self):
        for kv, tile in [(1, 23), (2, 33), (4, 256)]:
            with self.subTest(kv=kv):
                self.grouped("cpu", kv, tile)

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal_batched_gqa(self):
        self.grouped("metal", 2, 48)

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_webgpu_batched_gqa(self):
        self.grouped("webgpu", 2, 48)

    def test_causal_isolation_and_repeated_backward(self):
        with hm.Stream("cpu") as s:
            q = s.parameter(hm.randn(145, 6))
            k = s.parameter(hm.randn(145, 6))
            v = hm.randn(145, 5)

            def run(value):
                return hm.nn.scaled_dot_product_attention(q, k, s.upload(value),
                                                          is_causal=True, implementation="online")

            out = run(v)
            later = hm.tensor(v.tolist()[:129] + [[-200.] * 5] * 16)
            self.assertEqual(out.cpu().tolist()[:129], run(later).cpu().tolist()[:129])
            loss = out.sum()
            loss.backward()
            first = q.grad.cpu()
            loss.backward()
            self.close(q.grad.cpu(), first * 2.)
            with hm.no_grad():
                q.copy_(hm.randn(145, 6))
            with self.assertRaisesRegex(RuntimeError, "changed"):
                loss.backward()

    def test_sharded_and_resident_checkpoint_replay(self):
        cfg = hm.nn.DecoderConfig(vocab_size=32, width=8, hidden=12, heads=2, kv_heads=1,
                                  context_length=134, attention="online")
        ids = hm.tensor([[i % 32 for i in range(134)]], dtype=hm.int32)
        for adapter in (False, True):
            with self.subTest(adapter=adapter), hm.Stream("cpu") as a, hm.Stream("cpu") as b:
                base = hm.nn.CausalLM(cfg)
                if adapter:
                    base = hm.nn.AdapterLM(base, format="nf4", rank=2, targets=("q", "v"), block_size=4).eval()
                dense = hm.ResidentLM(base, a)
                sharded = hm.ShardedLM(base, (a, b), checkpoint_blocks=True, loss_chunk_size=64)
                results = []
                for net in (dense, sharded):
                    x = net.input_stream.tokens(ids)
                    y = net.output_stream.tokens(ids)
                    loss = net.loss(x, y)
                    loss.backward()
                    results.append([loss.cpu(), *(p.grad.cpu() for p in net.parameters())])
                for x, y in zip(*results, strict=True):
                    self.close(x, y)

    def test_auto_and_score_bound(self):
        with hm.Stream("cpu") as s:
            cfg = hm.nn.DecoderConfig(width=8, heads=2, kv_heads=1)
            self.assertIsNone(GroupedAttention(s, cfg, 1, 1023, 32).online)
            self.assertIsNone(GroupedAttention(s, cfg, 1, 1024, 32).online)
            self.assertIsNotNone(GroupedAttention(s, replace(cfg, attention="online"), 1, 1024, 32).online)
        report = benchmark_attention.compare("cpu", 512)
        self.assertEqual(report["online"]["largest_score_bytes"], 32 * 128 * 2 * 4)
        self.assertEqual(report["streaming"]["largest_score_bytes"], 32 * 512 * 2 * 4)
        self.assertEqual(report["online"]["score_products"], 3 * 4 * (1 + 2 + 3 + 4))

    def test_indexed_resume_and_export(self):
        with TemporaryDirectory() as root, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            args = ["--out", root, "--steps", "1", "--eval-batches", "1"]
            train_indexed.main([*args, "--attention", "online"])
            plan = json.loads((Path(root) / "plan.json").read_text())
            self.assertEqual(plan["config"]["attention"], "online")
            with self.assertRaises(SystemExit):
                train_indexed.main([*args, "--resume", "--attention", "streaming"])
            train_indexed.main([*args, "--resume", "--export"])
            self.assertTrue(verify_indexed.verify(Path(root))["verified"])
