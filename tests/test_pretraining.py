"""Indexed streams, reproducible training, recomputation and pooled CPU execution."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO
import gc
import math
import unittest

import hemera as hm
from mini_gpt import pretrain, score_stream


def batches(it):
    return [(x.tolist(), y.tolist()) for x, y in it]


class Files(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "data.hmt"


class Cache(Files):
    def test_parallel_preparation_and_empty_documents(self):
        docs = ["", "abc", "x", "", "hello 🌎", "abc", "中文", ""]
        tok = hm.BPETokenizer.train(docs, vocab_size=257)
        other = self.root / "other.hmt"
        hm.prepare_tokens(self.path, docs, tokenizer=tok)
        hm.prepare_tokens(other, iter(docs), tokenizer=tok, workers=3)
        self.assertEqual(self.path.read_bytes(), other.read_bytes())
        for width in (1, 2, 7):
            opts = dict(batch_size=2, context_length=width)
            raw = hm.StreamingDataset(lambda: iter(docs), tokenizer=tok, **opts)
            cached = hm.TokenDataset(other, workers=2, **opts)
            self.assertEqual(batches(raw), batches(cached))
            self.assertEqual(cached.documents, len(docs))

    def test_packing_and_mapping_lifetime(self):
        hm.prepare_tokens(self.path, ["ab", "cd", "ef"], eos_id=10)
        data = hm.TokenDataset(self.path, context_length=2, batch_size=2, pack=True)
        with hm.profile_storage() as stats:
            x, y = next(iter(data))
        del data
        gc.collect()
        self.assertEqual(x.tolist(), [[97, 98], [10, 99]])
        self.assertEqual(y.tolist(), [[98, 10], [99, 100]])
        self.assertEqual((stats.owned_bytes, stats.borrowed_bytes), (0, 32))

    def test_shuffle_shards_and_direct_seek(self):
        hm.prepare_tokens(self.path, (chr(i) + "x" for i in range(1, 30)))
        def data(**opts):
            return hm.TokenDataset(self.path, batch_size=3, context_length=1, shuffle=True, seed=7, **opts)
        def ids(ds):
            return [x[0] for a, _ in ds for x in a.tolist()]
        shuffled = data(workers=2)
        first = batches(shuffled)
        self.assertEqual(batches(shuffled.iter_from(0, 4)), first[4:])
        self.assertNotEqual(batches(shuffled), first)
        self.assertEqual(batches(data()), first)
        shards = [data(rank=i, world_size=3) for i in range(3)]
        self.assertEqual(Counter(i for ds in shards for i in ids(ds)), Counter(range(1, 30)))
        self.assertEqual([len(data(rank=i, world_size=3, drop_last=True)) for i in range(3)], [3] * 3)
        with self.assertRaises(ValueError):
            shuffled.iter_from(0, 11)

    def test_corruption_and_failed_writer(self):
        hm.prepare_tokens(self.path, ["valid"])
        original = self.path.read_bytes()
        with self.assertRaises(TypeError):
            hm.prepare_tokens(self.path, ["abc", None], workers=2)
        self.assertEqual(original, self.path.read_bytes())
        for wire in (original[:5], original[:-2], original[:64] + b"X" + original[65:]):
            self.path.write_bytes(wire)
            with self.assertRaises(ValueError):
                hm.TokenDataset(self.path, context_length=3, batch_size=1)
        with self.assertRaises(ValueError):
            hm.prepare_tokens(self.path, ["abc"], eos_id=256)


class Training(Files):
    def model(self, dropout=0.0, checkpoint=False):
        hm.manual_seed(17)
        cfg = hm.nn.DecoderConfig(width=8, hidden=13, heads=2, kv_heads=1, layers=2,
                                  context_length=8, dropout=dropout)
        return hm.nn.CausalLM(cfg, checkpoint_blocks=checkpoint)

    def test_warmup_and_decay_endpoints(self):
        linear = hm.LRSchedule(1.0, 6, 2, decay="linear")
        self.assertEqual([linear(i) for i in range(7)], [0.5, 1, 0.75, 0.5, 0.25, 0, 0])
        cosine = hm.LRSchedule(1, 5, minimum=0.1)
        self.assertAlmostEqual(cosine(2), 0.55)
        self.assertEqual(cosine(100), 0.1)
        self.assertEqual(hm.LRSchedule(2, 1, decay="constant")(0), 2)
        for args in ((0.1, 2, 2), (math.nan, 5, 1), (-1, 3, 0)):
            with self.assertRaises(ValueError):
                hm.LRSchedule(*args)

    def test_microbatches_weight_only_real_targets(self):
        hm.prepare_tokens(self.path, ["abcde", "xy", "abc"])
        models = []
        for size, accum in ((1, 4), (3, 1)):
            model = self.model()
            ds = hm.TokenDataset(self.path, batch_size=size, context_length=4)
            trainer = hm.Trainer(model, hm.optim.SGD(model.parameters(), lr=0.01), ds,
                                 accumulation_steps=accum, max_grad_norm=None)
            loss = trainer.train(1)[0]
            self.assertEqual(trainer.tokens, 7)
            models.append((loss, model))
        self.assertAlmostEqual(models[0][0], models[1][0], places=5)
        for p, q in zip(models[0][1].parameters(), models[1][1].parameters(), strict=True):
            self.assertLess(max(abs(a - b) for a, b in zip(p._read(), q._read())), 1e-6)

    def test_exact_resume_raw_and_indexed(self):
        docs = ["abcdef", "qrstuv", "xyz", "one", "hi"]
        hm.prepare_tokens(self.path, docs)
        for raw in (True, False):
            def new():
                opts = dict(batch_size=1, context_length=4, seed=2)
                data = (hm.StreamingDataset(lambda: iter(docs), source_id="demo", prefetch=1,
                                            shuffle_buffer=3, **opts) if raw else
                        hm.TokenDataset(self.path, shuffle=True, workers=2, **opts))
                model = self.model(0.2, checkpoint=True)
                return hm.Trainer(model, hm.optim.AdamW(model.parameters()), data,
                                  accumulation_steps=2, schedule=hm.LRSchedule(0.005, 20, 3))
            path = self.root / "trainer.safetensors"
            original = new()
            original.train(2)
            original.save(path)
            expected = original.train(5)
            restored = new()
            restored.load(path)
            self.assertEqual(expected, restored.train(5))
            self.assertEqual(restored.tokens, original.tokens)
            self.assertEqual((restored.step, restored.epoch, restored.batch), (7, 1, 6))
            for a, b in zip(restored.model.parameters(), original.model.parameters(), strict=True):
                self.assertEqual(a._read(), b._read())

    def test_mismatch_rejected_before_mutation(self):
        hm.prepare_tokens(self.path, ["example"])
        model = self.model()
        ds = hm.TokenDataset(self.path, context_length=4, batch_size=1)
        trainer = hm.Trainer(model, hm.optim.SGD(model.parameters(), lr=0.02, momentum=0.8), ds)
        trainer.train(1)
        path = self.root / "trainer.safetensors"
        trainer.save(path)
        expected = trainer.train(1)
        trainer.load(path)
        self.assertEqual(trainer.train(1), expected)
        before = model.embedding.weight.tolist()
        ds.seed += 1
        with self.assertRaises(ValueError):
            trainer.load(path)
        self.assertEqual(before, model.embedding.weight.tolist())
        self.assertEqual(trainer.step, 2)

    def test_checkpointed_gradient_matches_all_blocks(self):
        ids = hm.tensor([[1, 2, 3], [3, 2, 1]], dtype=hm.int32)
        targets = hm.tensor([[2, 3, 4], [2, -100, -100]], dtype=hm.int32)
        def evaluate(checkpoint):
            model = self.model(0.25, checkpoint)
            loss = model.loss(ids, targets)
            value = loss.item()
            self.assertEqual(value, loss.backward_and_item(scale=0.25))
            return value, [p.grad._read() for p in model.parameters()]
        for engine in ("reference", "parallel"):
            with hm.backend(engine):
                self.assertEqual(evaluate(False), evaluate(True))
        with self.assertRaises(ValueError):
            self.model(checkpoint=True)(ids, key_padding_mask=hm.zeros(*ids.shape))

    def test_mini_gpt_cli_resume(self):
        out = self.root / "new"
        args = ["--out", str(out), "--steps", "2"]
        with redirect_stdout(StringIO()):
            pretrain.main(args + ["--accumulate", "2", "--pack", "--checkpoint-blocks"])
            pretrain.main(args + ["--resume"])
            pretrain.main(["--out", str(self.root / "full"), "--steps", "4",
                           "--accumulate", "2", "--pack", "--checkpoint-blocks"])
        for name in ("tokenizer.json", "model.safetensors", "trainer.safetensors"):
            self.assertEqual((out / name).read_bytes(), (self.root / "full" / name).read_bytes())
        self.assertTrue(math.isfinite(score_stream.evaluate(out)[1]))


class Execution(unittest.TestCase):
    def test_pool_reuse_and_independent_gradients(self):
        hm.clear_workspace()
        a = hm.tensor([1., 2.], requires_grad=True)
        b = hm.tensor([3., 4.], requires_grad=True)
        with hm.profile_storage() as stats:
            a.square().sum().backward()
            b.square().sum().backward()
        self.assertEqual((stats.workspace_allocated_bytes, stats.workspace_reused_bytes), (8, 8))
        self.assertEqual(a.grad.tolist(), [2, 4])
        self.assertEqual(b.grad.tolist(), [6, 8])
        hm.clear_workspace()

    def test_panel_products_and_accumulation(self):
        hm.manual_seed(27)
        a, w = hm.randn(2, 131, 128, requires_grad=True), hm.randn(80, 128, requires_grad=True)
        def run(backend):
            with hm.backend(backend):
                a.zero_grad()
                w.zero_grad()
                y = a @ w.T
                y.sum().backward()
                y.sum().backward()
                return y._read(), a.grad._read(), w.grad._read()
        self.assertEqual(run("reference"), run("parallel"))

    def test_large_clip_validates_before_writing(self):
        a = hm.ones(65536, requires_grad=True)
        b = hm.ones(1, requires_grad=True)
        a.sum().backward()
        b.backward(hm.tensor([math.nan]))
        with self.assertRaises(ValueError):
            hm.nn.clip_grad_norm_([a, b], 1)
        self.assertEqual(a.grad.tolist()[0], 1.0)
        self.assertEqual(hm.nn.clip_grad_norm_([a], 2), 256.0)
        self.assertAlmostEqual(a.grad.tolist()[0], 2 / 256)
