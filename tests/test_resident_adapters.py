"""Frozen stream projections, adapter gradients, exports and restart contracts."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from mini_gpt import train_resident
from mini_gpt.model import DEMO, read_base


def decoder(seed=49, layers=2, dropout=0.0):
    hm.manual_seed(seed)
    return hm.nn.CausalLM(
        hm.nn.DecoderConfig(
            width=8,
            hidden=13,
            heads=2,
            kv_heads=1,
            context_length=8,
            vocab_size=31,
            layers=layers,
            dropout=dropout,
        )
    )


def batch():
    return tuple(
        hm.tensor(t, dtype=hm.int32)
        for t in ([[1, 2, 3, 2, 6], [6, 7, 7, 8, 3]], [[2, 3, 2, -100, 1], [7, 7, 8, 3, 4]])
    )


def adam(model):
    return hm.optim.AdamW(model.parameters(), lr=0.003, eps=1e-5)


def run(*args):
    with redirect_stdout(io.StringIO()) as buf, redirect_stderr(io.StringIO()):
        train_resident.main(list(map(str, args)))
        return json.loads(buf.getvalue())


class ResidentAdapters(unittest.TestCase):
    def close(self, x, y, tol=2e-5):
        self.assertEqual(x.shape, y.shape)
        for a, b in zip(x._read(), y._read(), strict=True):
            self.assertAlmostEqual(a, b, delta=tol)

    def projections(self, device):
        matrix = hm.tensor([[1.0, 0.0, -1.0, 2.0, 1.0], [0.0] * 5, [-2.0, 1.0, 3.0, -0.1, 1.0]])
        with hm.Stream(device) as stream:
            for kind in ("nf4", "int4", "int8"):
                q = hm.quantize(matrix, kind, block_size=3)
                p = stream.packed(q)
                self.assertEqual(p.shape, matrix.shape)
                self.assertEqual(p.nbytes, q.nbytes + (-len(q.codes) % 4))
                x = hm.tensor([[[1.0, -2.0, 3.0, 4.0, -1.0], [0.0, 1.0, -3.0, 2.0, 0.0]]], requires_grad=True)
                seed = hm.tensor([[[1.0, 0.0, -3.0], [-2.0, 1.0, 0.3]]])
                expected = x @ q.dequantize().T
                expected.backward(seed)
                t = stream.parameter(x.detach())
                out = p.linear(t)
                out.backward(stream.upload(seed))
                self.close(out.cpu(), expected)
                self.close(t.grad.cpu(), x.grad)

    def test_odd_row_tail_and_zero_blocks(self):
        self.projections("cpu")

    def test_packed_input_contracts(self):
        with hm.Stream("cpu") as a, hm.Stream("cpu") as b:
            w = hm.tensor([[1.0, 0.0, -1.0]])
            with self.assertRaises(TypeError):
                a.packed(w)
            p = a.packed(hm.quantize(w, "nf4"))
            with self.assertRaises(ValueError):
                p.linear(a.upload(hm.tensor([1.0, 2.0])))
            with self.assertRaises(hm.DeviceError):
                p.linear(b.upload(w))
            with self.assertRaises(hm.DeviceError):
                p.linear(a.tokens(hm.tensor([[1, 2, 3]], dtype=hm.int32)))

    def compare(self, device, kind, targets, layers=2):
        a = hm.nn.AdapterLM(
            decoder(layers=layers), format=kind, rank=2, alpha=3.5, targets=targets, block_size=7
        ).eval()
        ref = adam(a)
        x, y = batch()
        with (
            hm.Stream(device, webgpu_batch_size=16) as stream,
            patch.object(hm.QuantizedWeight, "dequantize", side_effect=AssertionError),
            patch("hemera._native.dequantize", side_effect=AssertionError),
        ):
            net = hm.ResidentLM(a, stream, tile_rows=3)
            opt = adam(net)
            ids, labels = stream.tokens(x), stream.tokens(y)
            with hm.no_grad():
                net.loss(ids, labels)
            stream.synchronize()
            self.assertEqual(stream.stats.downloads, 0)
            self.assertEqual(net.adapter_metadata(), a.adapter_metadata())
            self.assertEqual(list(dict(net.named_parameters())), list(dict(a.named_parameters())))
            self.assertEqual(len(list(net.parameters())), 2 * len(targets) * layers)
            for step in range(2):
                opt.zero_grad()
                ref.zero_grad()
                before = stream.stats
                for _ in range(2):
                    loss = net.loss(ids, labels)
                    (loss * 0.5).backward()
                    baseline = a.loss(x, y)
                    (baseline * 0.5).backward()
                opt.step()
                ref.step()
                stream.synchronize()
                self.assertEqual(stream.stats.upload_bytes, before.upload_bytes)
                self.assertEqual(stream.stats.downloads, before.downloads)
                self.close(loss.cpu(), baseline)
                self.assertEqual(set(opt.moments), set(net.parameters()))
                for p, t in zip(net.parameters(), a.parameters(), strict=True):
                    self.close(p.grad.cpu(), t.grad)
                    self.close(p.cpu(), t)
                if step:
                    self.assertTrue(any(next(net.parameters()).grad.cpu()._read()))
            self.assertTrue(all(t.grad is None and not t.requires_grad for t in net._frozen.values()))

    def test_all_formats_and_projection_subsets(self):
        for kind, targets in (
            (None, ("v",)),
            ("nf4", ("k",)),
            ("nf4", ("q", "v")),
            ("int8", ("down",)),
            ("int4", ("q", "k", "v", "out", "gate", "up", "down")),
        ):
            with self.subTest(kind=kind):
                self.compare("cpu", kind, targets)

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_webgpu_training(self):
        self.projections("webgpu")
        self.compare("webgpu", "nf4", ("q", "v"))

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal_training(self):
        self.projections("metal")
        self.compare("metal", "nf4", ("q", "v"), layers=1)

    def test_adapter_checkpoint_exchange_and_wrong_base(self):
        with TemporaryDirectory() as tmp, hm.Stream("cpu") as stream:

            def source(seed=49):
                return hm.nn.AdapterLM(decoder(seed), format="nf4").eval()

            net = hm.ResidentLM(source(), stream)
            opt = adam(net)
            net.loss(*map(stream.tokens, batch())).backward()
            opt.step()
            state = Path(tmp) / "run.json"
            hm.save_checkpoint(state, net, opt, epoch=1)
            record = json.loads(state.read_text())
            names = [t["name"] for t in record["tensors"]]
            self.assertEqual(names, record["optimizer"]["names"])
            self.assertTrue(all(k.endswith((".lora_a", ".lora_b")) for k in names))
            host = source()
            ref = adam(host)
            self.assertEqual(hm.load_checkpoint(state, host, ref), 1)
            hm.save_checkpoint(state, host, ref, epoch=1)
            fresh = hm.ResidentLM(source(), stream)
            restored = adam(fresh)
            self.assertEqual(hm.load_checkpoint(state, fresh, restored), 1)
            for model, optimizer in ((fresh, restored), (net, opt)):
                optimizer.zero_grad()
                model.loss(*map(stream.tokens, batch())).backward()
                optimizer.step()
            for p, q in zip(fresh.parameters(), net.parameters(), strict=True):
                self.close(p.cpu(), q.cpu(), 0.0)
            wrong = hm.ResidentLM(source(50), stream)
            before = wrong.state_dict()
            with self.assertRaisesRegex(ValueError, "base weights"):
                hm.load_checkpoint(state, wrong, adam(wrong))
            for k, t in wrong.state_dict().items():
                self.close(t, before[k], 0.0)

    def test_edited_base_dropout_and_optimizer_guards(self):
        with hm.Stream("cpu") as stream:
            a = hm.nn.AdapterLM(decoder(dropout=0.1), dropout=0.2, format="nf4")
            with self.assertRaisesRegex(ValueError, "dropout"):
                hm.ResidentLM(a, stream)
            self.assertEqual(stream.stats.uploads, 0)
            net = hm.ResidentLM(a.eval(), stream)
            with self.assertRaises(ValueError):
                hm.optim.MuonWithAdamW.for_decoder(net, lr=0.003)
            a.norm.weight = hm.tensor([2.0] * 8)
            with self.assertRaisesRegex(ValueError, "base weights"):
                hm.ResidentLM(a, stream)
            with self.assertRaises(ValueError):
                hm.ResidentLM(decoder(), stream).save_adapter("unused.safetensors")

    def test_resume_export_and_profile_with_packed_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            packed = root / "base.safetensors"
            hm.nn.QuantizedLM(read_base(DEMO), "nf4", block_size=13).save(packed)
            state = root / "run.json"
            args = (
                "--adapter",
                "nf4",
                "--base",
                packed,
                "--length",
                "6",
                "--targets",
                "q",
                "down",
                "--accumulation",
                "2",
                "--rank",
                "2",
            )
            a, b = root / "a.safetensors", root / "b.safetensors"
            whole = run(*args, "--steps", "2", "--export", a)
            run(*args, "--steps", "1", "--checkpoint", state, "--profile", root / "profile")
            last = run(*args, "--steps", "1", "--checkpoint", state, "--resume", "--export", b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(whole["validation_after"], last["validation_after"])
            self.assertEqual(last["adapter"]["block_size"], 13)
            self.assertEqual(last["training_upload_bytes"], 192)
            self.assertEqual(last["training_download_bytes"], 0)
            self.assertEqual(last["save_download_bytes"], 4 * last["storage"]["trainable_bytes"])
            self.assertIn("Frozen base bytes", (root / "profile" / "report.html").read_text())
            loaded = hm.nn.AdapterLM.load_adapter(read_base(packed), b).eval()
            self.assertEqual(last["adapter"], loaded.adapter_metadata())
            for extra in [("--length", "5"), ("--rank", "1"), ("--alpha", "2")]:
                with self.assertRaises(SystemExit):
                    run(*args, *extra, "--steps", "1", "--checkpoint", state, "--resume")

    def test_cli_rejects_conflicting_settings(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.safetensors"
            hm.nn.QuantizedLM(read_base(DEMO), "nf4").save(base)
            old = base.read_bytes()
            for options in [
                ("--base", base),
                ("--rank", 2),
                ("--adapter", "float32", "--base", base),
                ("--adapter", "nf4", "--base", base, "--export", base),
                ("--adapter", "nf4", "--optimizer", "muon"),
                ("--adapter", "int4", "--base", base),
                ("--adapter", "nf4", "--length", 25),
            ]:
                with self.assertRaises(SystemExit):
                    run(*options, "--steps", "1")
            self.assertEqual(old, base.read_bytes())
