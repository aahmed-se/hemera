"""Matrix contracts, hybrid state, device residency and exact restart."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest

import hemera as hm
from mini_gpt import pretrain
from mini_gpt.compare_optimizers import compare, validation_batches
from mini_gpt.model import CONFIG

DEVICES = ["cpu", *(name for name in ("metal", "webgpu") if name in hm.available_backends())]


class Muon(unittest.TestCase):
    def test_config_and_groups(self):
        m = hm.ones(2, 3, requires_grad=True)
        b = hm.ones(3, requires_grad=True)
        for kwargs in (dict(lr=-1), dict(momentum=-0.1), dict(momentum=1), dict(momentum=math.nan),
                       dict(nesterov=1), dict(ns_steps=True), dict(ns_steps=0), dict(ns_steps=101),
                       dict(eps=1e-80), dict(weight_decay=math.inf), dict(adjust_lr_fn="other")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                hm.optim.Muon([m], **kwargs)
        for t in [b, m + m, hm.ones(2, 3), hm.ones(2, 3, 1, requires_grad=True),
                  hm.ones(2, 3, dtype=hm.float16, requires_grad=True)]:
            with self.assertRaises(ValueError):
                hm.optim.Muon([t])
        with self.assertRaises(ValueError):
            hm.optim.MuonWithAdamW([m], [m, b])
        with self.assertRaises(ValueError):
            hm.optim.MuonWithAdamW([m], [b], lr=0.)
        with hm.Stream("cpu") as s, hm.Stream("cpu") as other:
            a = s.parameter(hm.ones(2, 3))
            for v in (b, other.parameter(hm.ones(3))):
                with self.assertRaises(hm.DeviceError):
                    hm.optim.MuonWithAdamW([a], [v])

    def test_skip_and_decay(self):
        w, unused = [hm.ones(3, 2, requires_grad=True) for _ in range(2)]
        opt = hm.optim.Muon([w, unused], lr=0.1, weight_decay=0.5)
        w.backward(hm.zeros(3, 2))
        opt.step()
        self.assertEqual(set(opt.velocity), {w})
        self.assertEqual(list(opt.velocity[w]), [0.] * 6)
        self.assertEqual(list(w.grad._read()), [0.] * 6)
        for x in w._read():
            self.assertAlmostEqual(x, 0.95)
        self.assertEqual(list(unused._read()), [1.] * 6)
        opt.zero_grad()
        opt.step()
        self.assertIsNone(w.grad)
        self.assertAlmostEqual(w._read()[0], 0.95)

    def test_decoder_routing_memory_schedule(self):
        for tied in (True, False):
            cfg = replace(CONFIG, tie_embeddings=tied)
            model = hm.nn.CausalLM(cfg)
            opt = hm.optim.MuonWithAdamW.for_decoder(model)
            self.assertEqual(len(opt.muon.params), 7 * cfg.layers)
            self.assertIn(model.embedding.weight, opt.adamw.params)
            if not tied:
                self.assertIn(model.head.weight, opt.adamw.params)
            self.assertEqual(set(opt.params), set(model.parameters()))
            self.assertTrue(all(p.ndim == 2 for p in opt.muon.params))
            self.assertTrue(all(p in opt.adamw.params for p in opt.params if p.ndim == 1))
            opt.lr = 0.0015
            self.assertAlmostEqual(opt.muon.lr, 0.01)
            dense = hm.plan(cfg)
            mixed = hm.plan(cfg, optimizer="muon")
            self.assertEqual(mixed.optimizer_bytes, dense.optimizer_bytes - sum(p.nbytes for p in opt.muon.params))
            self.assertEqual(mixed.optimizer_bytes, hm.plan(model, optimizer=opt).optimizer_bytes)
            self.assertGreater(mixed.scratch_bytes, dense.scratch_bytes)
            self.assertEqual(hm.plan(model, optimizer=opt.muon).optimizer_bytes,
                             sum(p.nbytes for p in opt.muon.params))

    def test_stream_updates(self):
        for device in DEVICES:
            for shape, scale, nesterov in [((2, 3), 0., True), ((3, 2), 1e-10, False),
                                            ((5, 5), 1., True), ((17, 19), 1e20, False)]:
                with self.subTest(device=device, shape=shape), hm.Stream(device) as s:
                    init = hm.ones(*shape)
                    w = hm.tensor(init, requires_grad=True)
                    x = s.parameter(init)
                    idle = s.parameter(init)
                    opts = dict(nesterov=nesterov, adjust_lr_fn="match_rms_adamw")
                    ref = hm.optim.Muon([w], **opts)
                    actual = hm.optim.Muon([x, idle], **opts)
                    for step in range(2):
                        g = hm.tensor([scale * math.sin(i + step) for i in range(w.numel())]).reshape(shape)
                        ref.zero_grad()
                        actual.zero_grad()
                        w.backward(g)
                        x.backward(s.upload(g))
                        ref.step()
                        actual.step()
                    s.synchronize()
                    self.assertEqual(s.stats.downloads, 0)
                    self.assertEqual(set(actual.velocity), {x})
                    self.assertEqual(x.grad.cpu().tolist(), g.tolist())
                    for a, b in zip(x.cpu()._read(), w._read(), strict=True):
                        self.assertAlmostEqual(a, b, delta=2e-5)

    def test_json_resume_and_reject_damaged_group(self):
        model = hm.nn.Linear(2, 3)
        opt = hm.optim.MuonWithAdamW([model.weight], [model.bias], muon_lr=0.042, nesterov=False)
        def update():
            opt.zero_grad()
            model(hm.tensor([[2., 1.]])).sum().backward()
            opt.step()
            return [p.tolist() for p in model.parameters()]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.json"
            update()
            opt.lr = 0.
            hm.save_checkpoint(path, model, opt)
            opt.lr = 0.001
            expected = update()
            hm.load_checkpoint(path, model, opt)
            self.assertEqual(opt.lr, 0.)
            opt.lr = 0.001
            self.assertAlmostEqual(opt.muon.lr, 0.014)
            self.assertFalse(opt.muon.nesterov)
            self.assertEqual(expected, update())
            record = json.loads(path.read_text())
            record["optimizer"]["adamw"]["slots"][0][1][0] = -1.0
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                hm.load_checkpoint(path, model, opt)
            self.assertEqual(expected, [p.tolist() for p in model.parameters()])
            self.assertEqual(opt.lr, 0.001)

    def test_packed_resume(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            out = Path(folder) / "split"
            full = Path(folder) / "full"
            cfg = ["--accumulate", "2", "--pack", "--checkpoint-blocks", "--optimizer", "muon",
                   "--muon-lr", "0.013"]
            pretrain.main(["--out", str(out), "--steps", "2", *cfg])
            pretrain.main(["--out", str(out), "--steps", "2", "--resume"])
            pretrain.main(["--out", str(full), "--steps", "4", *cfg])
            for name in ("plan.json", "model.safetensors", "trainer.safetensors"):
                self.assertEqual((out / name).read_bytes(), (full / name).read_bytes())

    def test_paired_validation(self):
        raw = bytes(range(256))
        targets = [x for _, y, _ in validation_batches(raw) for x in y._read() if x != -100]
        self.assertEqual(targets, list(raw[1:]))
        result = compare(2, [7])
        a, b = result["runs"]
        self.assertEqual(a["initial_loss"], b["initial_loss"])
        self.assertLess(b["optimizer_bytes"], a["optimizer_bytes"])
