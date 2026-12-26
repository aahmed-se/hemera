"""Batched causal training, device state, checkpoints and queue ordering."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from mini_gpt import train_resident


def decoder(**overrides):
    hm.manual_seed(48)
    settings = dict(width=16, heads=4, kv_heads=2, hidden=29, vocab_size=31, context_length=16, layers=2)
    return hm.nn.CausalLM(hm.nn.DecoderConfig(**(settings | overrides)))


def batch():
    return tuple(
        hm.tensor(x, dtype=hm.int32)
        for x in ([[1, 2, 3, 2, 6], [6, 7, 7, 8, 3]], [[2, 3, 2, -100, 1], [7, 7, 8, 3, 4]])
    )


def update(model, opt, stream):
    opt.zero_grad()
    loss = model.loss(*(stream.tokens(t) for t in batch()))
    loss.backward()
    opt.step()
    return loss


class DecoderTests(unittest.TestCase):
    def close_values(self, a, b, tol=5e-5):
        self.assertEqual(a.shape, b.shape)
        self.assertLess(max(abs(x - y) for x, y in zip(a._read(), b._read(), strict=True)), tol)

    def compare(self, device, kv, tied, tile, layers=2):
        host = decoder(kv_heads=kv, tie_embeddings=tied, layers=layers)
        x, y = batch()
        logits = host(x)
        baseline = host.loss(x, y)
        baseline.backward()
        host_opt = hm.optim.AdamW(host.parameters(), lr=0.003, eps=1e-5)
        with hm.Stream(device, webgpu_batch_size=16) as stream:
            net = hm.ResidentLM(host, stream, tile_rows=tile)
            opt = hm.optim.AdamW(net.parameters(), lr=0.003, eps=1e-5)
            ids, targets = stream.tokens(x), stream.tokens(y)
            with hm.no_grad():
                output = net(ids)
            before = stream.stats
            loss = net.loss(ids, targets)
            loss.backward()
            opt.step()
            stream.synchronize()
            self.assertEqual(stream.stats.download_bytes, 0)
            self.assertEqual(stream.stats.upload_bytes, before.upload_bytes)
            self.close_values(logits, output.cpu())
            self.close_values(baseline, loss.cpu())
            host_opt.step()
            for name, p in host.named_parameters():
                u = dict(net.named_parameters())[name]
                self.close_values(p.grad, u.grad.cpu())
                self.close_values(p, u.cpu())
                for j in (0, 1):
                    self.close_values(
                        hm.tensor(host_opt.moments[p][j]).reshape(p.shape), opt.moments[u][j].cpu()
                    )
            self.assertEqual(len(opt.moments), len(host_opt.moments))

    def test_all_group_sizes_and_tail_queries(self):
        for kv, tied, tile in [(1, False, 2), (2, True, 3), (4, True, 8)]:
            with self.subTest(kv=kv):
                self.compare("cpu", kv, tied, tile)

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_webgpu_reverse_and_adam(self):
        self.compare("webgpu", 2, True, 3)

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal_reverse_and_adam(self):
        self.compare("metal", 2, False, 3, layers=1)

    def test_causal_isolation_and_plans_survive_shape_change(self):
        with hm.Stream("cpu") as stream:
            m = hm.ResidentLM(decoder(), stream, tile_rows=2)
            a, b = batch()
            ids = stream.tokens(a)
            loss = m.loss(ids, stream.tokens(b))
            original = m(ids).cpu().tolist()
            changed = m(stream.tokens(hm.tensor([[1, 2, 3, 8, 9], [8, 8, 8, 8, 8]], dtype=hm.int32)))
            self.assertEqual(original[0][:3], changed.cpu().tolist()[0][:3])
            m(stream.tokens(hm.tensor([[1, 2, 3]], dtype=hm.int32)))
            loss.backward()
            self.assertTrue(all(p.grad is not None for p in m.parameters()))

    def test_accumulation_and_ignored_labels(self):
        with hm.Stream("cpu") as stream:
            m = hm.ResidentLM(decoder(), stream)
            x, y = batch()
            m.loss(stream.tokens(x), stream.tokens(y)).backward()
            full = [p.grad.cpu() for p in m.parameters()]
            m.zero_grad()
            for i, valid in enumerate((4, 5)):
                part = [stream.tokens(hm.tensor([a.tolist()[i]], dtype=hm.int32)) for a in (x, y)]
                (m.loss(*part) * (valid / 9)).backward()
            for p, expected in zip(m.parameters(), full, strict=True):
                self.close_values(p.grad.cpu(), expected)

    def test_invalid_shapes_and_unsupported_models(self):
        with hm.Stream("cpu") as stream, hm.Stream("cpu") as other:
            for model in (decoder(dropout=0.1), decoder(attention="online")):
                with self.assertRaises(ValueError):
                    hm.ResidentLM(model, stream)
            with self.assertRaises(ValueError):
                hm.ResidentLM(decoder(), stream, tile_rows=0)
            net = hm.ResidentLM(decoder(), stream)
            good = stream.tokens(batch()[0])
            for ids in (
                other.tokens(batch()[0]),
                stream.upload(hm.ones(1, 2)),
                stream.tokens(hm.tensor([2], dtype=hm.int32)),
                stream.tokens(hm.tensor([[31]], dtype=hm.int32)),
                stream.tokens(hm.tensor([[-100]], dtype=hm.int32)),
            ):
                with self.assertRaises(ValueError):
                    net(ids)
            with self.assertRaises(ValueError):
                net.loss(good, stream.tokens(hm.tensor([[-100] * 5] * 2, dtype=hm.int32)))
            with self.assertRaises(ValueError):
                net.loss(good, stream.tokens(hm.tensor([[2]], dtype=hm.int32)))

    def test_restore_validates_before_mutation(self):
        with hm.Stream("cpu") as stream:
            net = hm.ResidentLM(decoder(), stream)
            x, y = batch()
            saved = net.loss(stream.tokens(x), stream.tokens(y))
            state = net.state_dict()
            with self.assertRaises(ValueError):
                net.load_state_dict(state | {"norm.weight": hm.ones(3)})
            saved.backward()
            net.load_state_dict(state)
            self.assertTrue(all(p.grad is None for p in net.parameters()))
            with self.assertRaisesRegex(RuntimeError, "changed"):
                saved.backward()

    def test_checkpoint_optimizer_and_host_interop(self):
        with TemporaryDirectory() as tmp, hm.Stream("cpu") as stream:
            path = Path(tmp) / "run.json"
            for make in (
                lambda m: hm.optim.AdamW(m.parameters()),
                lambda m: hm.optim.SGD(m.parameters(), momentum=0.9),
                lambda m: hm.optim.MuonWithAdamW.for_decoder(m),
            ):
                net = hm.ResidentLM(decoder(), stream)
                opt = make(net)
                update(net, opt, stream)
                hm.save_checkpoint(path, net, opt, epoch=1)
                update(net, opt, stream)
                expected = net.state_dict()
                host = decoder()
                host_opt = make(host)
                self.assertEqual(hm.load_checkpoint(path, host, host_opt), 1)
                hm.save_checkpoint(path, host, host_opt, epoch=1)
                restored = hm.ResidentLM(decoder(), stream)
                fresh = make(restored)
                self.assertEqual(hm.load_checkpoint(path, restored, fresh), 1)
                update(restored, fresh, stream)
                for name, p in restored.named_parameters():
                    self.assertEqual(expected[name]._read(), p.cpu()._read())

    def test_cli_restart_and_profile(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.json"
            args = [
                "--length",
                "5",
                "--layers",
                "1",
                "--width",
                "16",
                "--hidden",
                "32",
                "--precision",
                "bfloat16",
                "--optimizer",
                "muon",
                "--accumulation",
                "2",
            ]

            def run(*extra):
                out = io.StringIO()
                with redirect_stdout(out):
                    train_resident.main(args + list(extra))
                return json.loads(out.getvalue())

            a = run("--steps", "2")
            b = run("--steps", "1", "--checkpoint", str(path), "--profile", tmp)
            c = run("--steps", "1", "--checkpoint", str(path), "--resume")
            self.assertEqual(a["validation_after"], c["validation_after"])
            self.assertEqual(b["validation_after"], c["validation_before"])
            self.assertEqual(b["training_download_bytes"], 0)
            self.assertEqual(b["evaluation_download_bytes"], 8)
            self.assertEqual(b["training_upload_bytes"], 2 * 5 * 2 * 8)
            self.assertIn("Resident training", (Path(tmp) / "report.html").read_text())
            with self.assertRaisesRegex(ValueError, "metadata"):
                hm.load_checkpoint(path, decoder(), expected_metadata={"seed": 321})


@unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
class CommandTests(unittest.TestCase):
    def test_group_fences_and_transfers(self):
        with hm.Stream("webgpu", max_pending=12, webgpu_batch_size=8) as stream:
            x = stream.upload(hm.ones(4, 4))
            stream.synchronize()
            # Enqueue the whole chain before allowing the worker to record it.
            with stream._cv:
                a = x + x
                b = a @ x
                c = b * 3
                first = c.cpu_async()
                x.copy_(hm.ones(4, 4) * 2)
                second = (x + c).cpu_async()
            self.assertEqual(first.wait(15).sum().item(), 384)
            self.assertEqual(second.wait(15).sum().item(), 416)
            self.assertEqual(stream.stats.webgpu_submissions, 2)
            self.assertEqual(stream.stats.download_bytes, 128)
            self.assertEqual(stream.stats.upload_bytes, 128)

    def test_failed_group_releases_all_waiters(self):
        stream = hm.Stream("webgpu", webgpu_batch_size=8)
        try:
            x = stream.upload(hm.ones(2, 2))
            stream.synchronize()
            with patch("hemera.streams._multiply", side_effect=RuntimeError("batch failed")):
                with stream._cv:
                    a = x + x
                    b = a @ x
                    c = b + x
                for event in (a.event, b.event, c.event):
                    with self.assertRaisesRegex(RuntimeError, "batch failed"):
                        event.wait(15)
                with self.assertRaisesRegex(RuntimeError, "batch failed"):
                    stream.synchronize()
                self.assertEqual(stream.stats.completed, stream.stats.submitted)
        finally:
            with self.assertRaisesRegex(RuntimeError, "batch failed"):
                stream.close()
