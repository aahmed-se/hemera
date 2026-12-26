"""Combined replica, pipeline and tensor training with one global indexed cursor."""
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from mini_gpt import train_indexed, verify_indexed


def _build(stack, path, group=None, *, stages=2, degree=2, tied=True, storage="float32",
           accumulation=5, devices=None):
    hm.manual_seed(60 + (group.rank if group else 0))
    cfg = hm.nn.DecoderConfig(layers=2, width=8, heads=2, kv_heads=2, hidden=13, context_length=6,
                              attention="online", tie_embeddings=tied)
    streams = [stack.enter_context(hm.Stream(device)) for device in (devices or ["cpu"] * (degree * stages))]
    opts = dict(loss_chunk_size=4, checkpoint_blocks=True, activation_dtype=storage)
    if degree > 1:
        model = hm.TensorParallelLM(cfg, streams, layer_counts=[1, 1] if stages == 2 else None, **opts)
    elif stages > 1:
        model = hm.ShardedLM(cfg, streams, **opts)
    else:
        model = hm.ResidentLM(hm.nn.CausalLM(cfg), streams[0], **opts)
    opt = hm.optim.AdamW(model.parameters(), eps=1e-5)
    data = hm.TokenDataset(path / "tokens", batch_size=1, context_length=6)
    return hm.ResidentTrainer(model, opt, data, tokenizer_sha256="ab"*32, group=group,
                              pipeline=stages > 1, max_grad_norm=0.2, accumulation_steps=accumulation,
                              schedule=hm.LRSchedule(0.001, 10, 1))


def _values(trainer):
    return [v.cpu()._read() for p in trainer.model.parameters()
            for v in (p, *trainer.optimizer.moments[p][:2])]


def _replica(group, path, stages, degree, gpu=None):
    with ExitStack() as stack:
        devices = None
        if gpu:
            devices = ["cpu", "cpu", "cpu", gpu.format(group.rank)]
        trainer = _build(stack, path, group, stages=stages, degree=degree, devices=devices)
        row = trainer.update()
        trainer.save(path / "saved")
        return row, _values(trainer)


def _overflow(group, path):
    with ExitStack() as stack:
        trainer = _build(stack, path, group, storage="bfloat16")
        backward = trainer._backward
        calls = 0

        def inject(*args):
            nonlocal calls
            result = backward(*args)
            calls += 1
            if group.rank and calls <= 2:
                p = trainer.optimizer.params[-1]
                p._grad = p._stream.upload(hm.ones(*p.shape) * float("inf"))
            return result

        with patch.object(trainer, "_backward", inject):
            try:
                trainer.update()
            except FloatingPointError:
                if trainer.cursor != (0, 0) or trainer.tokens or trainer.optimizer.moments:
                    raise AssertionError("A rejected attempt advanced training")
            else:
                raise AssertionError("A nonfinite worker contribution was accepted")
            row = trainer.update(max_retries=1)
        trainer.save(path / "saved")
        return row


def _lose_peer(group, path, divergent):
    with ExitStack() as stack:
        trainer = _build(stack, path, group, stages=1)
        trainer.load(path / "saved")
        if group.rank:
            if not divergent:
                group.close()
                return
            p = trainer.optimizer.params[0]
            with hm.no_grad():
                p.copy_(hm.zeros(*p.shape))
            try:
                trainer.save(path / "saved")
            except ConnectionError:
                return
            raise AssertionError("Inconsistent replicas wrote a checkpoint")
        if divergent:
            trainer.save(path / "saved")
        else:
            trainer.update()


class ResidentGroupTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        # Five microbatches, crossing one epoch. Ranks get 5+2+5 and 1+4.
        hm.prepare_tokens(self.root / "tokens", ["foobar", "ab", "xyz", "12345"])

    def compare(self, x, y, tol=2e-6):
        self.assertEqual(len(x), len(y))
        for first, second in zip(x, y, strict=True):
            self.assertLess(max(abs(a-b) for a, b in zip(first, second, strict=True)), tol)

    def test_uneven_tokens_and_global_clipping(self):
        for stages, degree in ((1, 1), (2, 1), (1, 2), (2, 2)):
            with self.subTest(stages=stages, degree=degree):
                row, values = hm.distributed.run(_replica, self.root, stages, degree, world_size=2)
                single = _build(self.stack, self.root, stages=1, degree=degree)
                reference = single.update()
                self.assertEqual(row["data_parallel"]["valid_tokens"], [12, 5])
                self.assertEqual(row["data_parallel"]["gradient_bytes"],
                                 2 * sum(p.nbytes for p in single.model.parameters()))
                self.assertGreater(row["gradient_norm"], single.max_grad_norm)
                for key in ("order_hash", "tokens", "next_batch"):
                    self.assertEqual(row[key], reference[key])
                for key in ("loss", "gradient_norm"):
                    self.assertAlmostEqual(row[key], reference[key], delta=1e-5)
                self.compare(values, _values(single))
                restored = _build(self.stack, self.root, stages=1, degree=degree)
                self.assertEqual(restored.load(self.root / "saved"), 1)
                self.assertEqual(_values(restored), values)
                self.assertEqual(restored.update()["order_hash"], single.update()["order_hash"])

    def _gpu_step(self, device):
        row, values = hm.distributed.run(_replica, self.root, 2, 2, device, world_size=2, timeout=120.)
        cpu = _build(self.stack, self.root, stages=1)
        self.assertAlmostEqual(row["loss"], cpu.update()["loss"], delta=2e-5)
        self.compare(values, _values(cpu), tol=5e-5)

    @unittest.skipUnless("metal" in hm.available_backends(), "Metal required")
    def test_shared_metal_adapter(self):
        self._gpu_step("metal")

    @unittest.skipUnless("webgpu" in hm.available_backends(), "WebGPU required")
    def test_shared_webgpu_adapter(self):
        self._gpu_step("webgpu")

    def test_two_webgpu_adapters(self):
        if len(hm.webgpu.adapters()) < 2:
            self.skipTest("Requires two WebGPU adapters")
        self._gpu_step("webgpu:{}")

    def test_vote_rejects_one_bad_worker_and_retries(self):
        row = hm.distributed.run(_overflow, self.root, world_size=2)
        self.assertTrue(row["fp32_retry"])
        self.assertEqual((row["step"], row["tokens"], row["retries"]), (1, 17, 1))
        single = _build(self.stack, self.root, stages=1)
        self.assertAlmostEqual(row["loss"], single.update()["loss"], delta=1e-6)

    def test_disconnect_and_replica_mismatch_preserve_last_bank(self):
        source = _build(self.stack, self.root, stages=1)
        source.update()
        path = self.root / "saved"
        source.save(path)
        before = {f.name: f.read_bytes() for f in path.iterdir()}
        for divergent, error in ((False, ConnectionError), (True, ValueError)):
            with self.assertRaises(error):
                hm.distributed.run(_lose_peer, self.root, divergent, world_size=2, timeout=10.)
            self.assertEqual(before, {f.name: f.read_bytes() for f in path.iterdir()})
        resumed = _build(self.stack, self.root)
        self.assertEqual(resumed.load(path), 1)
        self.assertEqual(_values(source), _values(resumed))
        self.assertEqual(resumed.update()["step"], 2)

    def test_stalled_replica_times_out_before_update(self):
        a, b = socket.socketpair()
        with b, hm.distributed.ProcessGroup(0, 2, [a], timeout=0.05) as group:
            with self.assertRaises(TimeoutError):
                _build(self.stack, self.root, group)
            self.assertEqual(b.recv(1), b"")

    def test_tensor_stages_tied_untied_and_repeated_backward(self):
        for tied in (False, True):
            a = _build(self.stack, self.root, tied=tied, stages=1)
            b = _build(self.stack, self.root, tied=tied)
            batches = [(x, y) for x, y, _ in b._window()[0]]
            for _ in range(2):
                result = b.model.pipeline_backward(batches, window_size=2)
                rows, _ = a._window()
                loss, _ = a._backward(rows, 17)
                self.assertAlmostEqual(loss, result.loss.cpu().item(), delta=1e-6)
                self.compare(*[[p.grad.cpu()._read() for p in t.model.parameters()] for t in (a, b)])
            self.assertEqual(result.peak_saved, (2, 1) if not tied else (2, 2))

    def test_bad_layout_and_partial_windows(self):
        t = _build(self.stack, self.root)
        cfg = t.model.config
        for counts in ([], [0, 2], [True, 1], [2, 1], [1, 1, 1]):
            with self.assertRaises(ValueError):
                hm.TensorParallelLM(cfg, t.streams, layer_counts=counts)
        with self.assertRaises(ValueError):
            hm.TensorParallelLM(cfg, t.streams[:-1], layer_counts=[1, 1])
        a, b = socket.socketpair()
        with b, hm.distributed.ProcessGroup(0, 2, [a], timeout=1.) as group:
            with self.assertRaisesRegex(ValueError, "microbatch"):
                _build(self.stack, self.root, group, accumulation=3)

    def test_indexed_cli_repartition_and_export(self):
        root = self.root / "cli"
        common = ["--out", str(root), "--steps", "1", "--eval-batches", "1", "--export"]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            train_indexed.main([*common, "--devices", "cpu", "cpu", "cpu", "cpu", "--replicas", "2",
                                "--tensor-parallel", "--pipeline", "--layer-counts", "1", "1"])
            self.assertEqual(verify_indexed.verify(root)["step"], 1)
            report = json.loads((root / "result.json").read_text())
            self.assertEqual(report["data_parallel"]["global_accumulation"], 4)
            self.assertEqual(len(report["data_parallel"]["replicas"]), 2)
            train_indexed.main([*common, "--devices", "cpu", "cpu", "--resume"])
            self.assertEqual(verify_indexed.verify(root)["step"], 2)
            self.assertEqual(len((root / "metrics.jsonl").read_text().splitlines()), 2)
            with self.assertRaises(SystemExit):
                train_indexed.main([*common, "--replicas", "2", "--transport", "tcp"])
