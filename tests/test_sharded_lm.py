"""Layer placement, local optimizer slots, boundary gradients and portable restart."""

from contextlib import ExitStack, redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from mini_gpt import train_resident


def source(layers=3, tied=True, adapter=None, seed=51):
    hm.manual_seed(seed)
    cfg = hm.nn.DecoderConfig(
        width=8,
        heads=2,
        kv_heads=1,
        hidden=13,
        layers=layers,
        vocab_size=37,
        context_length=8,
        tie_embeddings=tied,
    )
    model = hm.nn.CausalLM(cfg)
    if adapter:
        model = hm.nn.AdapterLM(
            model, format=adapter, block_size=7, rank=2, targets=("q", "v", "down")
        ).eval()
    return model


def batch(net):
    x = hm.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 1, 2]], dtype=hm.int32)
    y = hm.tensor([[2, 3, 4, -100, 6], [7, 8, 1, 2, 3]], dtype=hm.int32)
    return net.input_stream.tokens(x), net.output_stream.tokens(y)


def optimizer(net, kind="adamw"):
    if kind == "muon":
        return hm.optim.MuonWithAdamW.for_decoder(net, lr=0.002, ns_steps=2)
    return hm.optim.AdamW(net.parameters(), lr=0.003, eps=1e-5)


def update(net, opt):
    opt.zero_grad()
    loss = net.loss(*batch(net))
    loss.backward()
    opt.step()
    return loss


def run(*args):
    with redirect_stdout(io.StringIO()) as buf, redirect_stderr(io.StringIO()):
        train_resident.main(list(map(str, args)))
        return json.loads(buf.getvalue())


class ShardedTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))

    def streams(self, *devices):
        return tuple(self.stack.enter_context(hm.Stream(d, webgpu_batch_size=16)) for d in devices)

    def close(self, x, y, tol=0):
        self.assertEqual(x.shape, y.shape)
        for a, b in zip(x._read(), y._read(), strict=True):
            self.assertAlmostEqual(a, b, delta=tol)

    def equal_models(self, a, b, tol=0):
        left, right = a.state_dict(), b.state_dict()
        self.assertEqual(list(left), list(right))
        for k in left:
            self.close(left[k], right[k], tol)

    def compare(self, devices, *, tied=True, adapter=None, kind="adamw", precision=None, steps=2):
        base = source(layers=len(devices), tied=tied, adapter=adapter)
        streams = self.streams(*devices)
        opts = dict(tile_rows=3, loss_chunk_size=3)
        single = hm.ResidentLM(base, self.streams("cpu")[0], **opts)
        sharded = hm.ShardedLM(base, streams, checkpoint_blocks=True, **opts)
        a, b = optimizer(single, kind), optimizer(sharded, kind)
        d, e = batch(single), batch(sharded)
        plan = hm.plan_shards(base, len(devices), batch_size=2, sequence_length=5, optimizer=kind)
        self.assertIs(sharded.output_stream, streams[0 if tied else -1])
        for name, p in sharded.named_parameters():
            index = (
                int(name.split(".")[1])
                if name.startswith("blocks.")
                else (0 if name.startswith("embedding.") or tied else -1)
            )
            self.assertIs(p._stream, streams[index])
        self.assertEqual(
            sum(s.stats.upload_bytes for s in streams), sharded.storage_report()["total_bytes"] + 80
        )
        with hm.no_grad():
            sharded.loss(*e)
        sharded.synchronize()
        tol = 0 if set(devices) == {"cpu"} else 5e-5
        for _ in range(steps):
            a.zero_grad()
            b.zero_grad()
            before = [s.stats for s in streams]
            traffic = sharded.forward_bytes + sharded.backward_bytes
            with hm.autocast(precision or "float16", enabled=bool(precision)):
                loss = single.loss(*d)
                actual = sharded.loss(*e)
            loss.backward()
            actual.backward()
            a.step()
            b.step()
            sharded.synchronize()
            expected = plan["boundary_bytes_per_microbatch"]
            self.assertEqual(sharded.forward_bytes + sharded.backward_bytes - traffic, expected)
            for field in ("upload_bytes", "download_bytes"):
                self.assertEqual(
                    sum(
                        getattr(s.stats, field) - getattr(start, field)
                        for s, start in zip(streams, before, strict=True)
                    ),
                    expected,
                )
            for shard, planned in zip(sharded.shard_report(b), plan["shards"], strict=True):
                self.assertEqual({k: shard[k] for k in planned}, planned)
            self.close(actual.cpu(), loss.cpu(), tol)
            for p, q in zip(sharded.parameters(), single.parameters(), strict=True):
                self.assertIs(p._stream, p.grad._stream)
                self.close(p.grad.cpu(), q.grad.cpu(), tol)
            self.equal_models(sharded, single, tol)

    def test_tied_and_untied_and_hybrid_muon(self):
        self.compare(["cpu", "cpu"], precision="bfloat16")
        self.compare(["cpu", "cpu", "cpu"], tied=False, kind="muon")

    def test_packed_adapters_and_alignment(self):
        for fmt in ("nf4", "int4", "int8"):
            with self.subTest(fmt=fmt), patch("hemera._native.dequantize", side_effect=AssertionError):
                self.compare(["cpu", "cpu"], adapter=fmt, steps=1)

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_webgpu_host_staging(self):
        self.compare(["cpu", "webgpu"], tied=False)
        self.compare(["webgpu", "cpu"], adapter="nf4")

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_metal_host_staging(self):
        self.compare(["cpu", "metal"], steps=1)

    def test_two_distinct_gpu_devices(self):
        if len(hm.webgpu.adapters()) < 2:
            self.skipTest("Requires two WebGPU adapters")
        self.compare(["webgpu:0", "webgpu:1"])

    def test_direct_init_matches_host_no_dense_copy(self):
        for tied in (True, False):
            reference = source(layers=4, tied=tied)
            hm.manual_seed(51)
            with patch.object(hm.nn.CausalLM, "__init__", side_effect=AssertionError):
                net = hm.ShardedLM(reference.config, self.streams("cpu", "cpu"), layer_counts=[1, 3])
            self.equal_models(net, reference)
            self.assertEqual([x["start_layer"] for x in net.shard_report()], [0, 1])
            self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_invalid_placement_and_mixed_ownership(self):
        base = source()
        a, b = self.streams("cpu", "cpu")
        for counts in ([3], [1, 1], [0, 3], [2, True], [-1, 4]):
            with self.assertRaises(ValueError):
                hm.ShardedLM(base, [a, b], layer_counts=counts)
        for streams in ([a], [a, a]):
            with self.assertRaises(ValueError):
                hm.ShardedLM(base, streams)
        self.assertEqual(a.stats.uploads + b.stats.uploads, 0)
        sh = hm.ShardedLM(base, [a, b])
        foreign = hm.ShardedLM(base, self.streams("cpu", "cpu"))
        with self.assertRaises(hm.DeviceError):
            hm.optim.AdamW([next(sh.parameters()), next(foreign.parameters())])
        x, y = batch(sh)
        with self.assertRaises(ValueError):
            sh.loss(x, b.tokens(y.cpu()))
        with self.assertRaises(hm.DeviceError):
            _ = a.upload(hm.ones(2)) + b.upload(hm.ones(2))
        with self.assertRaises(ValueError):
            sh.shard_report(optimizer(foreign))

    def test_stale_stage_fails_before_any_gradient(self):
        net = hm.ShardedLM(source(), self.streams("cpu", "cpu"), checkpoint_blocks=True)
        loss = net.loss(*batch(net))
        param = dict(net.named_parameters())["blocks.0.attention.q.weight"]
        with hm.no_grad():
            param.copy_(param.cpu())
        with self.assertRaisesRegex(RuntimeError, "changed"):
            loss.backward()
        self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_repartition_restart_and_json_exchange(self):
        for kind in ("adamw", "muon"):
            base = source()
            net = hm.ShardedLM(base, self.streams("cpu", "cpu"))
            fresh = hm.ShardedLM(base, self.streams("cpu", "cpu", "cpu"))
            single = hm.ResidentLM(base, self.streams("cpu")[0])
            opt, other, third = [optimizer(n, kind) for n in (net, fresh, single)]
            update(net, opt)
            root = self.root / kind
            with patch.object(net, "state_dict", side_effect=AssertionError):
                hm.save_sharded_checkpoint(root, net, opt, epoch=1, metadata={"trial": kind})
            self.assertEqual(len(list(root.glob("*.safetensors"))), 2)
            self.assertEqual(
                hm.load_sharded_checkpoint(root, fresh, other, expected_metadata={"trial": kind}), 1
            )
            self.assertEqual(hm.load_sharded_checkpoint(root, single, third), 1)
            for n, o in ((net, opt), (fresh, other), (single, third)):
                update(n, o)
            self.equal_models(net, single)
            self.equal_models(net, fresh)
            path = self.root / "run.json"
            hm.save_checkpoint(path, single, third, epoch=2)
            self.assertEqual(hm.load_checkpoint(path, fresh, other), 2)
            for n, o in ((fresh, other), (single, third)):
                update(n, o)
            self.equal_models(fresh, single)
            hm.save_checkpoint(path, fresh, other, epoch=3)
            self.assertEqual(hm.load_checkpoint(path, net, opt), 3)
            self.equal_models(net, fresh)

    def test_partial_save_and_corruption_do_not_change_live_state(self):
        from hemera import _sharded_checkpoint as ck

        net = hm.ShardedLM(source(), self.streams("cpu", "cpu"))
        opt = optimizer(net)
        update(net, opt)
        hm.save_sharded_checkpoint(self.root, net, opt, epoch=1)
        manifest = self.root / "index.json"
        first = manifest.read_bytes()
        save = ck._save_part

        def fail_second(path, part):
            if path.name.endswith("01.safetensors"):
                raise OSError("interrupted")
            return save(path, part)

        with patch.object(ck, "_save_part", fail_second), self.assertRaises(OSError):
            hm.save_sharded_checkpoint(self.root, net, opt, epoch=2)
        self.assertEqual(manifest.read_bytes(), first)
        self.assertEqual(hm.load_sharded_checkpoint(self.root, net, opt), 1)
        state = net.state_dict()
        slots = opt.moments
        p = self.root / "resident-0-01.safetensors"
        p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "checksum"):
            hm.load_sharded_checkpoint(self.root, net, opt)
        self.assertIs(slots, opt.moments)
        for k, v in net.state_dict().items():
            self.close(v, state[k])

    def test_adapter_only_files_and_base_identity(self):
        net = hm.ShardedLM(source(adapter="nf4"), self.streams("cpu", "cpu"))
        opt = optimizer(net)
        update(net, opt)
        hm.save_sharded_checkpoint(self.root, net, opt, epoch=1)
        for p in self.root.glob("*.safetensors"):
            tensors = hm.load_safetensors(p)
            self.assertTrue(all(k.endswith((".lora_a", ".lora_b")) for k in tensors))
        wrong = hm.ResidentLM(source(adapter="nf4", seed=52), self.streams("cpu")[0])
        with self.assertRaisesRegex(ValueError, "adapter base"):
            hm.load_sharded_checkpoint(self.root, wrong, optimizer(wrong))

    def test_offline_plan_and_cli_resume(self):
        with patch("hemera.Stream", side_effect=AssertionError):
            plan = run("--devices", "nvidia:0", "nvidia:1", "--plan-only", "--layers", 6)
            self.assertEqual(sum(plan["placement"]["layer_counts"]), 6)
            with self.assertRaises(SystemExit):
                run("--devices", "webgpu", "webgpu:0", "--plan-only")
        args = (
            "--steps",
            1,
            "--layers",
            3,
            "--length",
            6,
            "--width",
            16,
            "--hidden",
            29,
            "--checkpoint-blocks",
            "--loss-chunk-size",
            5,
            "--accumulation",
            2,
        )
        where = self.root / "parts"
        a, b = self.root / "a.safetensors", self.root / "b.safetensors"
        run(*args, "--steps", 2, "--export", a)
        result = run(
            *args, "--devices", "cpu", "cpu", "--profile", self.root / "prof", "--checkpoint-dir", where
        )
        self.assertIn("Layer placement", (self.root / "prof" / "report.html").read_text())
        self.assertEqual(result["stage_forward_bytes"], 2 * 2 * 6 * 16 * 4 * 2)
        self.assertEqual(result["stage_forward_bytes"], result["stage_backward_bytes"])
        self.assertEqual(result["training_download_bytes"], 2 * result["stage_forward_bytes"])
        after = run(
            *args, "--devices", "cpu", "cpu", "cpu", "--checkpoint-dir", where, "--resume", "--export", b
        )
        self.assertEqual(after["start_step"], 1)
        self.assertEqual(a.read_bytes(), b.read_bytes())
