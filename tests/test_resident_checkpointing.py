"""Activation replay and token-chunked vocabulary loss on resident streams."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from mini_gpt import benchmark_checkpointing, train_resident


def model(*, tied=True, layers=3, replay=False, adapter=None):
    hm.manual_seed(50)
    cfg = hm.nn.DecoderConfig(
        width=8,
        hidden=13,
        heads=2,
        kv_heads=1,
        vocab_size=37,
        layers=layers,
        context_length=12,
        tie_embeddings=tied,
    )
    base = hm.nn.CausalLM(cfg, checkpoint_blocks=replay)
    if adapter:
        return hm.nn.AdapterLM(base, format=adapter, rank=2, targets=("q", "v", "down"), block_size=7).eval()
    return base


def batch(stream):
    # The first three labels are masked. Later chunks cross a batch boundary.
    x = hm.tensor([[1, 2, 3, 4, 5], [2, 1, 5, 3, 6]], dtype=hm.int32)
    y = hm.tensor([[-100, -100, -100, 5, 6], [1, 5, 3, -100, 0]], dtype=hm.int32)
    return stream.tokens(x), stream.tokens(y)


def run(entry, *args):
    with redirect_stdout(io.StringIO()) as buf:
        entry(list(map(str, args)))
        return json.loads(buf.getvalue())


class Checkpointing(unittest.TestCase):
    def close(self, a, b, tol=2e-5):
        self.assertEqual(a.shape, b.shape)
        for x, y in zip(a._read(), b._read(), strict=True):
            self.assertAlmostEqual(x, y, delta=tol)

    def compare(self, device, base, precision=None, chunks=(3,), replay=True):
        with hm.Stream(device, webgpu_batch_size=12) as s:
            d = batch(s)

            def evaluate(checkpoint, size):
                net = hm.ResidentLM(base, s, checkpoint_blocks=checkpoint, loss_chunk_size=size, tile_rows=3)
                with hm.no_grad():
                    self.assertFalse(net.loss(*d).requires_grad)
                s.synchronize()
                before = s.stats
                with hm.autocast(precision or "float16", enabled=bool(precision)):
                    loss = net.loss(*d)
                s.synchronize()
                retained = s.stats.live_bytes - before.live_bytes
                (loss * 0.25).backward()
                s.synchronize()
                self.assertEqual(s.stats.upload_bytes, before.upload_bytes)
                self.assertEqual(s.stats.downloads, before.downloads)
                return loss.cpu(), [p.grad.cpu() for p in net.parameters()], retained

            loss, grads, held = evaluate(False, None)
            for size in chunks:
                actual, got, retained = evaluate(replay, size)
                self.close(actual, loss)
                for p, q in zip(grads, got, strict=True):
                    self.close(p, q)
                if replay:
                    self.assertLess(retained, held)

    def test_tied_untied_odd_chunks_and_masked_chunk(self):
        self.compare("cpu", model(), chunks=(None, 1, 3, 4, 9, 10, 12))
        self.compare("cpu", model(tied=False), precision="float16", chunks=(None, 3))
        self.compare("cpu", model(tied=False), chunks=(2, 7), replay=False)

    def test_adapters_and_autocast_capture(self):
        for kind in ("nf4", "int4", "int8"):
            with self.subTest(kind=kind):
                self.compare("cpu", model(adapter=kind), precision="bfloat16", chunks=(None, 3))

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_webgpu(self):
        self.compare("webgpu", model(), chunks=(None, 3))
        self.compare("webgpu", model(adapter="nf4"), precision="bfloat16")

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal(self):
        self.compare("metal", model(layers=1), chunks=(3,))

    def test_source_setting_override_and_no_grad(self):
        with hm.Stream("cpu") as s:
            base = model(replay=True)
            net = hm.ResidentLM(base, s)
            explicit = hm.ResidentLM(base, s, checkpoint_blocks=False)
            self.assertTrue(net.checkpoint_blocks)
            self.assertFalse(explicit.checkpoint_blocks)
            d = batch(s)
            with patch.object(net, "_block", wraps=net._block) as calls:
                with hm.no_grad():
                    result = net(d[0])
                    self.assertFalse(result.requires_grad)
                    self.assertIsNone(result._node)
                self.assertEqual(calls.call_count, 3)
                calls.reset_mock()
                loss = net.loss(*d)
                loss.backward()
                self.assertEqual([c.args[0] for c in calls.call_args_list], [0, 1, 2, 2, 1, 0])
            self.close(result.cpu(), explicit(d[0]).cpu(), 0.0)

    def test_stale_parameter_fails_before_replay_or_partial_grads(self):
        with hm.Stream("cpu") as s:
            net = hm.ResidentLM(model(), s, checkpoint_blocks=True, loss_chunk_size=3)
            loss = net.loss(*batch(s))
            w = dict(net.named_parameters())["blocks.0.ffn.up.weight"]
            with hm.no_grad():
                w.copy_(w.cpu())
            before = s.stats.submitted
            with self.assertRaisesRegex(RuntimeError, "changed"):
                loss.backward()
            self.assertEqual(before, s.stats.submitted)
            self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_original_shape_reused_repeated_backward_and_shared_head(self):
        with hm.Stream("cpu") as s:
            base = model()
            net = hm.ResidentLM(base, s, checkpoint_blocks=True, loss_chunk_size=4, tile_rows=2)
            reference = hm.ResidentLM(base, s, tile_rows=2)
            d = batch(s)
            loss = net.loss(*d)
            other = s.tokens(hm.tensor([[2, 3]], dtype=hm.int32))
            with hm.no_grad():
                net(other)
            before = s.stats.upload_bytes
            (loss * 0.5).backward()
            (loss * 0.5).backward()
            self.assertEqual(before, s.stats.upload_bytes)
            reference.loss(*d).backward()
            for a, b in zip(net.parameters(), reference.parameters(), strict=True):
                self.close(a.grad.cpu(), b.grad.cpu())

    def test_bound_only_training_logits_and_invalid_settings(self):
        with hm.Stream("cpu") as s:
            base = model()
            for options in (
                dict(checkpoint_blocks=1),
                dict(loss_chunk_size=0),
                dict(loss_chunk_size=False),
                dict(loss_chunk_size=-1),
                dict(loss_chunk_size=1.5),
            ):
                with self.assertRaises((ValueError, TypeError)):
                    hm.ResidentLM(base, s, **options)
            net = hm.ResidentLM(base, s, checkpoint_blocks=True, loss_chunk_size=3)
            d = batch(s)
            # The vocabulary matrix fits, while 10 x 37 logits exceed the simulated limit.
            with patch("hemera.tensor._LIMIT", 300):
                with self.assertRaises(ValueError):
                    net(d[0])
                net.loss(*d).backward()
            self.assertEqual(net(d[0]).shape, (2, 5, 37))
            ignored = s.tokens(hm.tensor([[-100] * 5] * 2, dtype=hm.int32))
            with self.assertRaises(ValueError):
                net.loss(d[0], ignored)

    def test_live_bytes_reset_reuse_and_shutdown(self):
        with hm.Stream("cpu") as s:
            t = s.upload(hm.ones(2, 3))
            u = t.square()
            s.synchronize()
            self.assertEqual(s.stats.live_bytes, 48)
            u.close()
            self.assertEqual(s.stats.live_bytes, 24)
            self.assertEqual(s.stats.peak_live_bytes, 48)
            self.assertEqual(s.stats.pooled_bytes, 24)
            s.reset_peak_memory_stats()
            self.assertEqual(s.stats.peak_live_bytes, 24)
            temp = t.square()
            temp.close()
            s.synchronize()
            self.assertEqual(s.stats.live_bytes, 24)
            self.assertEqual(s.stats.peak_live_bytes, 48)
        t.close()
        self.assertEqual(s.stats.live_bytes, 0)
        self.assertEqual(s.stats.pooled_bytes, 0)
        with self.assertRaises(RuntimeError):
            s.reset_peak_memory_stats()

    def test_cli_resume_compatibility_and_profiler(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ("--adapter", "nf4", "--steps", 1, "--length", 6)
            state = root / "training.json"
            run(train_resident.main, *args, "--checkpoint", state)
            plain = run(
                train_resident.main,
                *args,
                "--checkpoint",
                state,
                "--resume",
                "--export",
                root / "a.safetensors",
            )
            run(train_resident.main, *args, "--checkpoint", state)
            replay = run(
                train_resident.main,
                *args,
                "--checkpoint",
                state,
                "--resume",
                "--checkpoint-blocks",
                "--export",
                root / "b.safetensors",
            )
            self.assertEqual(plain["validation_after"], replay["validation_after"])
            self.assertEqual((root / "a.safetensors").read_bytes(), (root / "b.safetensors").read_bytes())
            chunk = run(
                train_resident.main,
                *args,
                "--checkpoint",
                state,
                "--resume",
                "--checkpoint-blocks",
                "--loss-chunk-size",
                5,
                "--profile",
                root / "prof",
            )
            self.assertEqual(chunk["start_step"], 2)
            self.assertEqual(chunk["training_download_bytes"], 0)
            self.assertEqual(chunk["training_upload_bytes"], 96)
            summary = json.loads((root / "prof" / "summary.json").read_text())
            step = summary["ranks"][0]["steps"][0]
            self.assertGreater(step["retained_forward_bytes"], 0)
            self.assertEqual(chunk["peak_live_bytes"], step["peak_live_bytes"])
            self.assertIn("Peak live bytes", (root / "prof" / "report.html").read_text())
            events = json.loads((root / "prof" / "trace.json").read_text())["traceEvents"]
            self.assertEqual(sum(e.get("name") == "block replay" for e in events), 2)

    def test_paired_benchmark(self):
        report = run(
            benchmark_checkpointing.main,
            "--width",
            8,
            "--hidden",
            12,
            "--layers",
            2,
            "--steps",
            1,
            "--length",
            5,
            "--loss-chunk-size",
            3,
            "--repeats",
            1,
        )
        baseline, replay, both = report["summary"].values()
        self.assertLess(replay["retained_forward_bytes"], baseline["retained_forward_bytes"])
        self.assertLess(both["retained_forward_bytes"], replay["retained_forward_bytes"])
        self.assertAlmostEqual(baseline["probe_loss"], both["probe_loss"], delta=1e-4)
