"""Pipeline schedules, gradient publication, device transfers and portable resume."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import hemera as hm
from hemera._pipeline import _schedule
from tests.test_sharded_lm import optimizer, run, source


def pairs(net, n):
    batches = []
    for i in range(n):
        row = [1 + i, 2, 3, 4, 1][: 5 - i % 3]
        labels = row[1:] + [-100 if i % 2 else 1]
        x = hm.tensor([row], dtype=hm.int32)
        y = hm.tensor([labels], dtype=hm.int32)
        batches.append((net.input_stream.tokens(x), net.output_stream.tokens(y)))
    return batches


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))

    def model(self, devices=("cpu", "cpu"), *, tied=True, adapter=None, replay=True):
        streams = [self.stack.enter_context(hm.Stream(d, webgpu_batch_size=16)) for d in devices]
        return hm.ShardedLM(
            source(len(devices), tied=tied, adapter=adapter),
            streams,
            checkpoint_blocks=replay,
            loss_chunk_size=2 if replay else None,
            tile_rows=3,
        )

    def compare(self, devices, n, *, precision=None, kind="adamw", **options):
        net = self.model(devices, **options)
        batches = pairs(net, n)
        total = sum(y._slot.valid_tokens for _, y in batches)
        opt = optimizer(net, kind)
        with hm.autocast(precision or "float16", enabled=bool(precision)):
            # Match the initial cached attention shape in both windows.
            with hm.no_grad():
                net.loss(*batches[-1])
            initial = sum(s.stats.upload_bytes for s in net.streams)
            losses = []
            for x, y in batches:
                part = net.loss(x, y) * (y._slot.valid_tokens / total)
                part.backward()
                losses.append(part.cpu().item())
            expected = [p.grad.cpu()._read() for p in net.parameters()]
            net.zero_grad()
            before = [s.stats for s in net.streams]
            uploads = sum(s.upload_bytes for s in before) - initial
            traffic, reverse = net.forward_bytes, net.backward_bytes
            res = net.pipeline_backward(batches)
        self.assertIsInstance(res, hm.PipelineResult)
        self.assertFalse(res.loss.requires_grad)
        self.assertIs(res.loss._stream, net.output_stream)
        self.assertEqual(res.microbatches, n)
        self.assertEqual(
            res.peak_saved,
            tuple(min(n, len(devices) - i + int(net.config.tie_embeddings)) for i in range(len(devices))),
        )
        hops = len(devices) - 1 + int(net.config.tie_embeddings)
        moved = hops * 4 * net.config.width * sum(x.numel() for x, _ in batches)
        self.assertEqual(net.forward_bytes - traffic, moved)
        self.assertEqual(net.backward_bytes - reverse, moved)
        for key, size in (("download_bytes", 2 * moved), ("upload_bytes", uploads)):
            self.assertEqual(
                sum(getattr(s.stats, key) - getattr(b, key) for s, b in zip(net.streams, before)), size
            )
        self.assertAlmostEqual(res.loss.cpu().item(), sum(losses), delta=1e-5)
        for p, ref in zip(net.parameters(), expected, strict=True):
            self.assertIs(p.grad._stream, p._stream)
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(p.grad.cpu()._read(), ref, strict=True)),
                0 if set(devices) == {"cpu"} else 2e-5,
            )
        opt.step()
        self.assertTrue(all(stage["optimizer_bytes"] for stage in net.shard_report(opt)))

    def test_tied_variable_tokens_and_precision(self):
        self.compare(["cpu", "cpu"], 5, precision="bfloat16")

    def test_untied_uncheckpointed_muon(self):
        self.compare(["cpu"] * 3, 4, tied=False, replay=False, kind="muon")

    def test_short_windows_and_packed_bases(self):
        for i, fmt in enumerate(("int4", "nf4", "int8")):
            with self.subTest(fmt=fmt):
                self.compare(["cpu"] * 3, i + 1, adapter=fmt)

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_webgpu(self):
        self.compare(["cpu", "webgpu"], 4, precision="float16")
        self.compare(["webgpu", "cpu"], 3, adapter="nf4")

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal(self):
        self.compare(["metal", "cpu"], 3)

    def test_two_webgpu_devices(self):
        if len(hm.webgpu.adapters()) < 2:
            self.skipTest("Requires two WebGPU adapters")
        self.compare(["webgpu:0", "webgpu:1"], 4)

    def test_real_worker_overlap_and_profile(self):
        net = self.model()
        barrier = Barrier(2, timeout=10)
        calls = [0, 0]
        original = net._stage_blocks

        def meet(rank, x):
            calls[rank] += 1
            if calls[rank] == 2 - rank:
                barrier.wait()
            return original(rank, x)

        with patch.object(net, "_stage_blocks", meet), hm.profiler.profile() as trace:
            stats = net.pipeline_backward(pairs(net, 4))
        self.assertEqual(stats.peak_concurrency, 2)
        self.assertGreater(stats.overlap_ns, 0)
        self.assertLessEqual(stats.overlap_ns, stats.elapsed_ns)
        rows = [e for e in trace.trace()["traceEvents"] if e.get("cat") == "pipeline"]
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({r["tid"] for r in rows}), 2)
        self.assertEqual(calls, [4, 4])

    def test_worker_failure_discards_gradients_and_allows_retry(self):
        net = self.model(["cpu"] * 3)
        batches = pairs(net, 5)
        net.loss(*batches[0]).backward()
        old = [p.grad for p in net.parameters()]
        previous = net._stage_blocks
        visits = 0

        def fail(rank, x):
            nonlocal visits
            if rank == 2:
                visits += 1
                if visits == 4:
                    raise RuntimeError("test stage failure")
            return previous(rank, x)

        with (
            patch.object(net, "_stage_blocks", fail),
            self.assertRaisesRegex(RuntimeError, "test stage failure"),
        ):
            net.pipeline_backward(batches)
        self.assertEqual(old, [p.grad for p in net.parameters()])
        values = [g.cpu()._read() for g in old]
        net.pipeline_backward(batches[:1])
        for p, ref in zip(net.parameters(), values, strict=True):
            self.assertEqual(p.grad.cpu()._read().tolist(), [2 * x for x in ref])

    def test_reject_invalid_windows_before_execution(self):
        net = self.model()
        pair = pairs(net, 1)[0]
        bad = net.input_stream.tokens(hm.tensor([[1, 2]], dtype=hm.int32))
        with patch.object(net, "_stage_blocks", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                net.pipeline_backward([])
            with self.assertRaises(ValueError):
                net.pipeline_backward([pair, (bad, pair[1])])
            with hm.no_grad(), self.assertRaises(RuntimeError):
                net.pipeline_backward([pair])
            with self.assertRaises(ValueError):
                net.pipeline_backward(
                    [pair, (pair[0], net.streams[1].tokens(hm.tensor([[1]], dtype=hm.int32)))]
                )
        self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_schedule_order_and_graph_bound(self):
        for stages in (2, 3, 7, 64):
            for tied in (True, False):
                for n in (1, 2, 5, 67):
                    for rank in range(stages):
                        seen = {"forward": [], "backward": [], "head": []}
                        live = peak = 0
                        for action, i in _schedule(rank, stages, n, tied):
                            seen[action].append(i)
                            live += int(action == "forward") - int(action == "backward")
                            self.assertGreaterEqual(live, 0)
                            peak = max(live, peak)
                        self.assertEqual(peak, min(n, stages - rank + int(tied)))
                        self.assertEqual(seen["forward"], list(range(n)))
                        self.assertEqual(seen["backward"], list(range(n)))
                        self.assertEqual(seen["head"], list(range(n)) if tied and not rank else [])

    def test_cli_plan_profile_and_sequential_restart(self):
        args = [
            "--layers",
            3,
            "--width",
            16,
            "--hidden",
            29,
            "--length",
            6,
            "--accumulation",
            4,
            "--checkpoint-blocks",
            "--loss-chunk-size",
            5,
        ]
        with patch("hemera.Stream", side_effect=AssertionError):
            plan = run(*args, "--devices", "nvidia:0", "nvidia:1", "--pipeline", "--plan-only")
            self.assertEqual(plan["placement"]["pipeline"]["peak_saved"], [3, 2])
        with self.assertRaises(SystemExit):
            run("--devices", "cpu", "cpu", "--pipeline")
        with self.assertRaises(SystemExit):
            run("--device", "cpu", "--pipeline", "--accumulation", 2)
        profile = self.root / "profile"
        saved = self.root / "saved"
        result = run(
            *args,
            "--devices",
            "cpu",
            "cpu",
            "--pipeline",
            "--steps",
            1,
            "--checkpoint-dir",
            saved,
            "--profile",
            profile,
        )
        self.assertEqual(result["pipeline"]["peak_saved"], [3, 2])
        self.assertIn("Pipeline overlap", (profile / "report.html").read_text())
        summary = json.loads((profile / "summary.json").read_text())
        self.assertEqual(summary["ranks"][0]["steps"][0]["pipeline"], result["pipeline"])
        resumed = run(
            *args,
            "--devices",
            "cpu",
            "cpu",
            "cpu",
            "--steps",
            1,
            "--checkpoint-dir",
            saved,
            "--resume",
            "--export",
            self.root / "resumed.safetensors",
        )
        reference = run(
            *args, "--devices", "cpu", "cpu", "--steps", 2, "--export", self.root / "ref.safetensors"
        )
        self.assertEqual(resumed["start_step"], 1)
        self.assertEqual(resumed["validation_after"], reference["validation_after"])
        self.assertEqual(
            (self.root / "ref.safetensors").read_bytes(), (self.root / "resumed.safetensors").read_bytes()
        )

    def test_benchmark_uses_equivalent_updates(self):
        from mini_gpt import benchmark_pipeline
        from contextlib import redirect_stdout
        import io

        with redirect_stdout(io.StringIO()) as output:
            benchmark_pipeline.main(
                "--width 16 --hidden 29 --layers 2 --length 5 --steps 1 --repeats 1 --accumulation 3".split()
            )
        result = json.loads(output.getvalue())
        self.assertTrue(result["identical_parameters"])
        self.assertEqual(result["runs"]["pipeline"][0]["tokens"], 30)
        self.assertEqual(
            result["runs"]["sequential"][0]["training_download_bytes"],
            result["runs"]["pipeline"][0]["training_download_bytes"],
        )

    def test_changed_parameter_discards_window(self):
        net = self.model()
        original = net._stage_blocks
        first = next(net.parameters())

        def mutate(rank, x):
            if rank == 1:
                # Simulate a stale tape even if the changed stage already finished.
                first._version += 1
            return original(rank, x)

        with patch.object(net, "_stage_blocks", mutate), self.assertRaisesRegex(RuntimeError, "changed"):
            net.pipeline_backward(pairs(net, 2))
        self.assertTrue(all(p.grad is None for p in net.parameters()))
