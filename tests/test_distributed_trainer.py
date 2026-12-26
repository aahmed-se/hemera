"""Replicated, partitioned and single-process updates on the same token stream."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from hemera import distributed as dist
from mini_gpt import pretrain


CONFIG = hm.nn.DecoderConfig(width=16, hidden=32, heads=2, kv_heads=1, layers=1, context_length=4)
DOCS = ["ab", "abcdef", "abcd", "xy", "uvw", "zy"]  # Seven windows, 13 targets.


def _digest(model):
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p._read())
    return digest.hexdigest()


def _train(group, path, shard, kind="adamw", precision="float32", *, stream=False, inject=False,
           devices=None, save=None, restore=False, steps=3, accumulation=1, dropout=0.):
    rank, size = (group.rank, group.world_size) if group else (0, 1)
    with hm.backend(devices[rank] if devices else "reference"):
        hm.manual_seed(31 + rank)
        cfg = replace(CONFIG, dropout=dropout)
        model = hm.nn.CausalLM(cfg)
        if kind == "muon":
            opt = hm.optim.MuonWithAdamW.for_decoder(model)
        elif kind == "sgd":
            opt = hm.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        else:
            opt = hm.optim.AdamW(model.parameters(), lr=0.001)
        opts = dict(context_length=4, batch_size=1 if group else 3, rank=rank, world_size=size)
        data = (hm.StreamingDataset(lambda: iter(DOCS), source_id="documents", **opts) if stream else
                hm.TokenDataset(path, **opts))
        scaler = hm.GradScaler(64 if inject else 32, growth_interval=2) if precision == "float16" else None
        trainer = hm.Trainer(model, opt, data, precision=precision, scaler=scaler,
                             accumulation_steps=accumulation, max_grad_norm=0.5,
                             schedule=hm.LRSchedule(0.001, 12, 2), group=group, shard_optimizer=shard)
        if restore:
            trainer.load(save)
        if inject and rank == 1:
            backward = scaler.backward
            def fail_once(*args, **kwargs):
                value = backward(*args, **kwargs)
                if not scaler.overflows:
                    next(model.parameters())._node.grad[0] = math.inf
                return value
            scaler.backward = fail_once
        losses = trainer.train(steps)
        if save:
            trainer.save(save)
        state = trainer.shards.local_state_bytes if trainer.shards else trainer.memory_plan().optimizer_bytes
        if trainer.memory_plan().optimizer_bytes != state:
            raise AssertionError("Optimizer footprint differs from live slots")
        if group:
            values = group.all_gather([_digest(model), losses, trainer.tokens, state])
            if any(report[:3] != values[0][:3] for report in values):
                raise AssertionError("Replicas diverged")
            if shard and [report[3] for report in values] != list(trainer.shards.state_bytes_by_rank):
                raise AssertionError("Incorrect slot owner")
            state = sum(report[3] for report in values)
        return (losses, [x for p in model.parameters() for x in p._read()], trainer.tokens, state,
                scaler.state_dict() if scaler else None)


def _worker(group, path, shard, options):
    return _train(group, path, shard, **options)


def _reject_damaged(group, path, directory):
    hm.manual_seed(17)
    model = hm.nn.CausalLM(CONFIG)
    opt = hm.optim.AdamW(model.parameters())
    data = hm.TokenDataset(path, context_length=4, batch_size=1, rank=group.rank, world_size=group.world_size)
    trainer = hm.Trainer(model, opt, data, group=group, shard_optimizer=True,
                         max_grad_norm=0.5, schedule=hm.LRSchedule(0.001, 12, 2))
    before = _digest(model)
    try:
        trainer.load(directory)
    except ValueError as exc:
        if "checksum" not in str(exc) or trainer.step or opt.moments or before != _digest(model):
            raise AssertionError("Checkpoint failure changed live state") from exc
        return
    raise AssertionError("Corrupt checkpoint was accepted")


def _sparse(group):
    class Model(hm.nn.Module):
        def __init__(self):
            self.a = hm.nn.Parameter(hm.ones(65537))
            self.b = hm.nn.Parameter(hm.ones(65536))
            self.unused = hm.nn.Parameter(hm.ones(2))
    model = Model()
    opt = hm.optim.SGD(model.parameters(), momentum=0.8, lr=0.5)
    sharded = dist.ShardedOptimizer(model, opt, group)
    target = model.a if group.rank == 0 else model.b
    (target * 4.).sum().backward()
    group.average_gradients(model, weight=group.rank + 1, allow_unused=True)
    sharded.step()
    if model.unused.grad is not None or model.unused in opt.velocity:
        raise AssertionError("Unused parameter was updated")
    if len(set(group.all_gather(_digest(model)))) != 1:
        raise AssertionError("Chunked updates differ")
    return model.a._read()[-1], model.b._read()[-1]


class DistributedTrainerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "tokens"
        hm.prepare_tokens(self.path, DOCS)

    def run_group(self, shard=True, size=3, **options):
        return dist.run(_worker, self.path, shard, options, world_size=size, timeout=30)

    def test_single_batch_equivalence_uneven_tail_and_empty_ranks(self):
        for stream in (True, False):
            options = dict(kind="sgd", stream=stream, accumulation=2, steps=2)
            single = _train(None, self.path, False, **options)
            sharded = self.run_group(**options)
            self.assertEqual(sharded[2:], single[2:])
            self.assertEqual(sharded[2], sum(len(x) - 1 for x in DOCS))
            for i in (0, 1):
                self.assertLess(max(abs(a - b) for a, b in zip(single[i], sharded[i], strict=True)), 2e-6)

    def test_replicated_and_sharded_are_identical(self):
        for kind in ("adamw", "muon"):
            opts = dict(kind=kind, precision="bfloat16", dropout=0.2)
            replicated = self.run_group(False, **opts)
            sharded = self.run_group(**opts)
            self.assertEqual(replicated[:3], sharded[:3])
            self.assertEqual(replicated[3], 3 * sharded[3])
            self.assertEqual(sharded[3], hm.plan(CONFIG, optimizer=kind).optimizer_bytes)

    def test_overflow_on_one_rank_replays_every_rank(self):
        opts = dict(precision="float16", dropout=0.25, accumulation=2, steps=3)
        reference = self.run_group(**opts)
        retry = self.run_group(**opts, inject=True)
        self.assertEqual(reference[:4], retry[:4])
        self.assertEqual(retry[4], dict(reference[4], overflows=1))

    def test_exact_resume_across_empty_tail_and_epoch(self):
        checkpoint = self.root / "state"
        opts = dict(precision="float16", dropout=0.15, kind="muon")
        first = self.run_group(**opts, save=checkpoint)
        second = self.run_group(**opts, save=checkpoint, restore=True, steps=2)
        full = self.run_group(**opts, steps=5)
        self.assertEqual(first[0] + second[0], full[0])
        self.assertEqual(second[1:], full[1:])
        self.assertEqual(len(list(checkpoint.glob("*.safetensors"))), 6)
        for rank in (1, 2):
            tensors = hm.load_safetensors(checkpoint / f"bank-1-rank-{rank}.safetensors")
            self.assertTrue(all(name.startswith("__optimizer__.") for name in tensors))

    def test_bad_peer_snapshot_cannot_change_other_ranks(self):
        directory = self.root / "bad"
        self.run_group(save=directory)
        peer = directory / "bank-0-rank-1.safetensors"
        peer.write_bytes(peer.read_bytes()[:-4])
        dist.run(_reject_damaged, self.path, directory, world_size=3, timeout=10)

    def test_chunk_boundary_and_unused_parameters(self):
        a, b = dist.run(_sparse, world_size=2)
        self.assertAlmostEqual(a, 1/3, places=6)
        self.assertAlmostEqual(b, -1/3, places=6)

    def test_planning_preserves_total_state_without_allocating_a_decoder(self):
        for cfg in (CONFIG, replace(CONFIG, moe=hm.nn.MoEConfig(shared_experts=1), tie_embeddings=False)):
            for kind in ("adamw", "muon"):
                estimates = dist.plan(cfg, devices=["cpu", "cpu", "cpu"], optimizer=kind, shard_optimizer=True)
                self.assertEqual(sum(e.optimizer_bytes for e in estimates), hm.plan(cfg, optimizer=kind).optimizer_bytes)
                self.assertLess(max(e.optimizer_bytes for e in estimates), hm.plan(cfg, optimizer=kind).optimizer_bytes)
        with redirect_stdout(StringIO()) as log:
            pretrain.main(["--plan-only", "--devices", "nvidia:0", "nvidia:1", "--shard-optimizer",
                           "--out", str(self.root / "unused")])
        self.assertIn("nvidia:1", log.getvalue())
        self.assertFalse((self.root / "unused").exists())

    def test_mini_gpt_resume_and_invalid_configs(self):
        split, whole = self.root / "split", self.root / "whole"
        flags = ["--world-size", "2", "--pack", "--shard-optimizer", "--precision", "float16",
                 "--attention", "online", "--optimizer", "muon", "--checkpoint-blocks"]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            pretrain.main(["--out", str(split), "--steps", "2", *flags])
            pretrain.main(["--out", str(split), "--steps", "1", "--resume"])
            pretrain.main(["--out", str(whole), "--steps", "3", *flags])
            for file in ("model.safetensors", "plan.json"):
                self.assertEqual((split/file).read_bytes(), (whole/file).read_bytes())
            def hashes(path):
                return json.loads((path / "trainer/index.json").read_bytes())["sha256"]
            self.assertEqual(hashes(split), hashes(whole))
            for args in (["--world-size", "0"], ["--shard-optimizer"], ["--devices", "cpu", "--world-size", "2"],
                         ["--resume", "--devices", "cpu", "cpu"]):
                with self.assertRaises(SystemExit):
                    pretrain.main(["--out", str(split), *args])

    def test_mixed_cpu_backends(self):
        self.run_group(devices=["reference", "parallel"], size=2, steps=2, precision="float16")

    def test_cpu_and_gpu_workers(self):
        devices = [d for d in ("metal", "webgpu") if d in hm.available_backends()]
        if not devices:
            self.skipTest("No GPU backend available")
        for device in devices:
            with self.subTest(device=device):
                self.run_group(devices=["reference", device], size=2, kind="muon",
                               steps=2, precision="bfloat16")
