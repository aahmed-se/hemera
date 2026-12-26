"""File interoperability and bounded language-model training."""
from collections import Counter
import gc
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from mini_gpt import score_stream, stream

FIXTURES = Path(__file__).parent / "fixtures"


class Files(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "model.safetensors"


class Weights(Files):
    def test_external_file_and_owned_copy(self):
        path = FIXTURES / "foreign.safetensors"
        with hm.profile_storage() as stats:
            state = hm.load_safetensors(path, names=["id", "bool"])
        self.assertEqual(stats.borrowed_bytes, 10)
        self.assertEqual(state["bool"].tolist(), [True, False])
        self.assertEqual(state["id"].item(), 2**49)
        self.assertEqual(set(state), {"id", "bool"})
        with hm.profile_storage() as stats:
            other = hm.load(path)
        self.assertEqual((stats.owned_bytes, stats.borrowed_bytes), (12, 0))
        self.assertEqual(other["fp16"].item(), 1.25)
        self.assertEqual(other["fp16"].dtype, hm.float16)
        with self.assertRaises(KeyError):
            hm.load_safetensors(path, names=["missing"])

    def test_all_dtypes_noncontiguous_and_scalar(self):
        state = {str(dt): hm.tensor([[0, 1], [1, 1]], dtype=dt)[:, ::-1] for dt in hm.DType}
        state["β"] = hm.tensor(-2.5)
        state["large"] = hm.tensor([2**60 + 7], dtype=hm.int64)
        hm.save_safetensors(state, self.path, metadata={"origin": "漢字"})
        self.assertEqual(hm.safetensors_metadata(self.path), {"origin": "漢字"})
        loaded = hm.load_safetensors(self.path)
        gc.collect()
        for name, tensor in state.items():
            x = loaded[name]
            self.assertEqual((x.shape, x.dtype, x.tolist()), (tensor.shape, tensor.dtype, tensor.tolist()))
        del loaded, x
        hm.save(state, self.path)
        self.assertEqual(hm.load(self.path)["large"].tolist(), [2**60 + 7])

    def test_invalid_headers_ranges_and_bools(self):
        a = '{"dtype":"BOOL","shape":[1],"data_offsets":[0,1]}'
        b = '{"dtype":"U8","shape":[1],"data_offsets":[2,3]}'
        for header, data in [
            ('{"a":' + a + ',"a":' + a + '}', b"\0"),
            ('{"a":' + a + ',"b":' + a + '}', b"\0\0"),
            ('{"a":' + a + ',"b":' + b + '}', b"\0\0\0"),
            ('{"a":' + a + '}', b"\2"),
            ('{"a":' + a + '}', b""),
            ('{"a":' + a.replace("BOOL", "F32") + '}', b"\0"),
            ('{"a":' + a.replace("[1]", "[true]") + '}', b"\0"),
            ('{"a":' + a.replace("BOOL", "F64") + '}', b"\0"),
            ('{"__metadata__":{"a":1}}', b""),
            ("{}", b"x"),
        ]:
            with self.subTest(header=header), self.assertRaises(ValueError):
                self.path.write_bytes(len(header).to_bytes(8, "little") + header.encode() + data)
                hm.load_safetensors(self.path)
        self.path.write_bytes(b"\xff" * 8)
        with self.assertRaises(ValueError):
            hm.load_safetensors(self.path)
        with self.assertRaises(ValueError):
            hm.save_checkpoint(self.path, hm.nn.Linear(2, 1))
        with self.assertRaises(ValueError):
            hm.save({"__metadata__": hm.ones(1)}, self.path)
        self.assertEqual(self.path.read_bytes(), b"\xff" * 8)


class Arrow(Files):
    def test_multi_batch_stream_and_empty(self):
        path = self.root / "docs.arrow"
        docs = ["", "naïve", "📘", "two\nlines", ""]
        hm.arrow.write_text(path, iter(docs), column="body", batch_size=2)
        self.assertEqual(list(hm.arrow.iter_text(path, column="body")), docs)
        self.assertEqual([len(b["body"]) for b in hm.arrow.iter_batches(path, columns="body")], [2, 2, 1])
        with self.assertRaises(ValueError):
            list(hm.arrow.iter_text(path))
        with self.assertRaises(TypeError):
            hm.arrow.write_text(path, ["a", None], batch_size=1)
        self.assertEqual(list(hm.arrow.iter_text(path, column="body")), docs)
        hm.arrow.write_text(path, [])
        self.assertEqual(list(hm.arrow.iter_text(path)), [])

    def test_file_projection_and_retained_views(self):
        with hm.profile_storage() as stats:
            batches = list(hm.arrow.iter_batches(FIXTURES / "mixed.arrow",
                                                  columns=["x", "n", "i", "u", "b", "long", "text"]))
        self.assertEqual(len(batches), 2)
        self.assertEqual(stats.borrowed_bytes, 2 * 3 * (4 + 4 + 8 + 1))
        self.assertEqual(stats.owned_bytes, 6)
        gc.collect()
        for batch in batches:
            self.assertEqual(batch["text"], ("hi", "", "🎵"))
            self.assertEqual(batch["long"], ("x", "z", "課"))
            for name, dtype, values in (("x", hm.float32, [1.5, -2.5, 0.0]), ("n", hm.int32, [3, -2, 2]),
                                        ("i", hm.int64, [2**55, 0, -7]), ("u", hm.uint8, [12, 200, 255]),
                                        ("b", hm.bool, [True, False, True])):
                self.assertEqual((batch[name].dtype, batch[name].tolist()), (dtype, values))
        with self.assertRaises(BufferError):
            next(hm.arrow.iter_batches(FIXTURES / "mixed.arrow", columns="b", copy=False))
        with hm.profile_storage() as stats:
            next(hm.arrow.iter_batches(FIXTURES / "mixed.arrow", columns="x", copy=True))
        self.assertEqual(stats.owned_bytes, 12)

    def test_invalid_columns_and_truncation(self):
        with self.assertRaisesRegex(ValueError, "nulls"):
            list(hm.arrow.iter_text(FIXTURES / "nullable.arrow"))
        with self.assertRaises(TypeError):
            list(hm.arrow.iter_text(FIXTURES / "mixed.arrow", column="x"))
        with self.assertRaises(ValueError):
            list(hm.arrow.iter_batches(FIXTURES / "mixed.arrow", columns=("x", "x")))
        path = self.root / "docs.arrow"
        hm.arrow.write_text(path, ["abc"])
        wire = path.read_bytes()
        for cut in (0, 1, 8, len(wire) - 12, len(wire) - 1):
            path.write_bytes(wire[:cut])
            with self.assertRaises(ValueError):
                list(hm.arrow.iter_text(path))


class Tokenization(Files):
    def test_ranked_merges_unicode_and_reload(self):
        t = hm.BPETokenizer.train(["aaaa", "aaaa"], vocab_size=258)
        self.assertEqual(t.merges, ((97, 97), (256, 256)))
        self.assertEqual(t.encode("aaaaa"), [257, 97])
        t.save(self.root / "tok.json")
        restored = hm.BPETokenizer.load(self.root / "tok.json")
        for text in ("", "aaaaa", "Hi!\0🌍 mañana こんにちは"):
            self.assertEqual(restored.decode(t.encode(text), errors="strict"), text)
        self.assertEqual(t.decode([255]), "�")
        for bad in (-1, 258):
            with self.assertRaises(ValueError):
                t.decode([bad])

    def test_bounded_training_and_tie_breaks(self):
        def docs():
            yield "cdab"
            raise AssertionError("Read past byte budget")
        t = hm.BPETokenizer.train(docs(), vocab_size=257, max_bytes=4, min_frequency=1)
        self.assertEqual(t.merges, ((97, 98),))
        self.assertEqual(hm.BPETokenizer.train(["a", "a", "a"]).vocab_size, 256)
        for invalid in [[(256, 1)], [(1, 2), (1, 2)], [(1, True)], [(1,)]]:
            with self.assertRaises(ValueError):
                hm.BPETokenizer(invalid)
        self.path.write_text(json.dumps({"format": "unknown", "merges": []}))
        with self.assertRaises(ValueError):
            hm.BPETokenizer.load(self.path)


class Streaming(Files):
    def test_padding_document_boundaries_and_replay(self):
        data = hm.StreamingDataset(lambda: iter(["abcd", "", "x", "qr"]), batch_size=2, context_length=2)
        batches = list(data)
        self.assertEqual(len(batches), 2)
        x, y = batches[0]
        self.assertEqual((x.dtype, y.dtype), (hm.int32, hm.int32))
        self.assertEqual(x.tolist(), [[97, 98], [99, 0]])
        self.assertEqual(y.tolist(), [[98, 99], [100, -100]])
        self.assertEqual(batches[1][1].tolist(), [[114, -100]])
        self.assertEqual(next(iter(data))[0].tolist(), x.tolist())

    def test_deterministic_shuffle_and_shards(self):
        def dataset(**kwargs):
            return hm.StreamingDataset(lambda: (chr(i) + "x" for i in range(21)), context_length=1,
                                       batch_size=3, shuffle_buffer=8, seed=12, **kwargs)
        def order(data):
            return [row[0] for x, _ in data for row in x.tolist()]
        data = dataset(prefetch=2)
        first = order(data)
        self.assertNotEqual(first, order(data))
        data.set_epoch(0)
        self.assertEqual(first, order(data))
        self.assertEqual(first, order(dataset()))
        shards = [order(dataset(world_size=2, rank=i)) for i in range(2)]
        self.assertEqual(Counter(shards[0] + shards[1]), Counter(range(21)))
        for rank in range(2):
            self.assertEqual(order(dataset(world_size=2, rank=rank, drop_last=True)), first[rank:18:2])
        with self.assertRaises(ValueError):
            dataset(rank=2, world_size=2)

    def test_lazy_inputs_and_prefetch_failure(self):
        def docs():
            yield "abc"
            raise RuntimeError("source failed")
        for n in (0, 1):
            it = iter(hm.StreamingDataset(docs, context_length=2, batch_size=1, prefetch=n))
            self.assertEqual(next(it)[1].tolist(), [[98, 99]])
            with self.assertRaisesRegex(RuntimeError, "source failed"):
                next(it)

    def test_early_close_and_line_equivalence(self):
        text = self.root / "docs.txt"
        text.write_bytes(b"abc\r\nxyz\n")
        arrow = self.root / "docs.arrow"
        hm.arrow.write_text(arrow, ["abc\r\n", "xyz\n"])
        opts = dict(batch_size=1, context_length=2, prefetch=1)
        data = hm.StreamingDataset.from_text(text, **opts)
        it = iter(data)
        next(it)
        it.close()
        self.assertEqual([y.tolist() for _, y in data],
                         [y.tolist() for _, y in hm.StreamingDataset.from_arrow(arrow, **opts)])

    def test_train_and_reload(self):
        losses, sample = stream.run(self.root, steps=2, vocab_size=264)
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(math.isfinite(loss) for loss in losses))
        self.assertTrue(sample.startswith("The model "))
        self.assertEqual(hm.safetensors_metadata(self.path)["vocab_size"], "264")
        self.assertEqual(hm.BPETokenizer.load(self.root / "tokenizer.json").vocab_size, 264)
        heldout = self.root / "heldout.txt"
        heldout.write_bytes(b"abc\ndef")
        tokenizer = hm.BPETokenizer.load(self.root / "tokenizer.json")
        initial, final, count, sample = score_stream.evaluate(self.root, heldout)
        self.assertEqual(count, sum(len(tokenizer.encode(s)) - 1 for s in ("abc\n", "def")))
        self.assertTrue(math.isfinite(initial) and math.isfinite(final))
        with self.assertRaises(FileExistsError):
            stream.run(self.root, steps=1)
