"""Small GGUF files built independently of Hemera's reader. No network or ML dependencies."""

from pathlib import Path
from random import Random
from struct import pack
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from hemera import _native
from hemera.hf_tokenizer import _BYTES


def string(text):
    data = text.encode()
    return pack("<Q", len(data)) + data


def value(v):
    if type(v) is str:
        return pack("<I", 8) + string(v)
    if type(v) is tuple:
        tag = 8 if not v or type(v[0]) is str else 5
        return pack("<IIQ", 9, tag, len(v)) + b"".join(value(x)[4:] if tag == 8 else pack("<i", x) for x in v)
    if type(v) is float:
        return pack("<If", 6, v)
    if type(v) is bool:
        return pack("<IB", 7, v)
    return pack("<II", 4, v)


def binary(entries, meta=None, version=3):
    attrs = list((meta or {}).items()) if not isinstance(meta, list) else meta
    header = bytearray(pack("<4sIQQ", b"GGUF", version, len(entries), len(attrs)))
    for key, val in attrs:
        header.extend(string(key) + value(val))
    data = bytearray()
    for name, shape, kind, raw, *override in entries:
        data.extend(bytes(-len(data) % 32))
        header.extend(string(name) + pack("<I", len(shape)))
        for n in reversed(shape):
            header.extend(pack("<Q", n))
        header.extend(pack("<IQ", kind, override[0] if override else len(data)))
        data.extend(raw)
    return header + bytes(-len(header) % 32) + data


def fixture(qwen=False, **overrides):
    arch = "qwen3" if qwen else "llama"
    cfg = {
        "general.architecture": arch,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2" if qwen else "smollm",
        "tokenizer.ggml.tokens": _BYTES + ("he", "hel", "<stop>", "[unused]"),
        "tokenizer.ggml.token_type": (1,) * 258 + (3, 5),
        "tokenizer.ggml.merges": ("h e", "he l"),
        "tokenizer.ggml.eos_token_id": 258,
        "tokenizer.chat_template": "{{ not_executable() }}",
        arch + ".block_count": 1,
        arch + ".embedding_length": 64,
        arch + ".feed_forward_length": 96,
        arch + ".attention.head_count": 4,
        arch + ".attention.head_count_kv": 4,
        arch + ".attention.layer_norm_rms_epsilon": 1e-6,
        arch + ".context_length": 64,
        **overrides,
    }
    rng = Random(41)

    def weight(name, n, k):
        return (
            name + ".weight",
            (n, k),
            2,
            b"".join(pack("<e", 1 / 128) + rng.randbytes(16) for _ in range(n * k // 32)),
        )

    def gain(name, n=64):
        return (name + ".weight", (n,), 1, pack("<e", 1) * n)

    entries = [
        weight("token_embd", 260, 64),
        gain("output_norm"),
        gain("blk.0.attn_norm"),
        gain("blk.0.ffn_norm"),
        weight("blk.0.ffn_gate", 96, 64),
        weight("blk.0.ffn_up", 96, 64),
        weight("blk.0.ffn_down", 64, 96),
    ]
    entries.extend(weight("blk.0.attn_" + key, 64, 64) for key in ("q", "k", "v", "output"))
    if qwen:
        entries.extend(
            (gain("blk.0.attn_q_norm", 16), gain("blk.0.attn_k_norm", 16), weight("output", 260, 64))
        )
    return entries, cfg


class GGUFTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.gguf"

    def test_float_formats_and_mapping_lifetime(self):
        entries = [
            ("a", (2, 2), 0, pack("<4f", 1, 2, 3, 4)),
            ("b", (2,), 1, pack("<2e", 1, -2)),
            ("c", (2,), 30, pack("<2H", 0x3F80, 0xC000)),
        ]
        for version in (2, 3):
            self.path.write_bytes(binary(entries, {"test": True}, version))
            with hm.GGUFFile(self.path) as f:
                self.assertEqual(f.version, version)
                self.assertIs(f.metadata["test"], True)
                self.assertEqual(f["a"].read(left=1).tolist(), [[2], [4]])
                self.assertEqual(f["b"].read().tolist(), [1, -2])
                borrowed = f["c"]
                owned = borrowed.read()
            self.assertEqual(owned.tolist(), [1, -2])
            with self.assertRaises(ValueError):
                borrowed.read()

    def test_ten_block_formats(self):
        # Simple analytically known scale, bias, high-bit and signed cases.
        one = pack("<e", 1)
        two = pack("<e", 2)
        cases = {
            2: (one + b"\xf1" * 16, [-7] * 16 + [7] * 16),
            3: (one + two + b"\xf1" * 16, [3] * 16 + [17] * 16),
            6: (one + b"\xff" * 4 + b"\xf1" * 16, [1] * 16 + [15] * 16),
            7: (one + two + b"\xff" * 4 + b"\xf1" * 16, [19] * 16 + [33] * 16),
            8: (two + b"\xff\x7f" * 16, [-2, 254] * 16),
            10: (b"\x12" * 16 + b"\xff" * 64 + one + two, [4] * 256),
            11: (bytes(32) + b"\x55" * 64 + bytes(12) + one, [96] * 256),
            12: (one + two + b"\x01" * 8 + b"\x11" * 4 + b"\xff" * 128, [13] * 256),
            13: (one + two + b"\x01" * 8 + b"\x11" * 4 + b"\xff" * 160, [29] * 256),
            14: (bytes(128) + b"\xff" * 64 + b"\xfe" * 16 + two, [-64] * 256),
        }
        for kind, (block, expected) in cases.items():
            with self.subTest(kind=kind):
                width = 3 * len(expected)
                self.path.write_bytes(binary([("w", (2, width), kind, block * 6)]))
                with hm.GGUFFile(self.path) as f:
                    t = f["w"]
                    self.assertEqual(t.read().tolist(), [expected * 3] * 2)
                    self.assertEqual(t.read(0, 2, 7, width - 9).tolist(), [(expected * 3)[7:-9]] * 2)
                    self.assertEqual(t.read(1, 2, width - 13, width - 1).tolist(), [expected[-13:-1]])
                    self.assertEqual([i for i, _ in t.blocks(width)], [0, 1])
                    for args in [(0, 1, 0, 0), (-1, 1), (0, 3), (False, 1)]:
                        with self.assertRaises(ValueError):
                            t.read(*args)

    def test_packed_shards_cross_block_boundaries(self):
        for qwen in (False, True):
            self.path.write_bytes(binary(*fixture(qwen)))
            ids = [257, 108, 111, 13, 28, 191]
            with hm.from_gguf(self.path, dtype="float32") as dense:
                expected = dense.logits(ids)._read()
                size = dense.weight_bytes
            for n in (1, 2, 3):
                with hm.from_pretrained(self.path, mesh=hm.DeviceMesh.cpu(n), context_length=32) as m:
                    self.assertEqual(m.format, "gguf")
                    self.assertEqual(m.config.context_length, 32)
                    self.assertEqual(m.tokenizer.encode("hello<stop>"), [257, 108, 111, 258])
                    self.assertEqual(m.tokenizer.decode([259]), "")
                    with self.assertRaises(ValueError):
                        m.tokenizer.apply_chat_template([{"role": "user", "content": "hi"}])
                    self.assertLess(m.weight_bytes, size // 3)
                    self.assertLess(
                        max(abs(x - y) for x, y in zip(expected, m.logits(ids)._read(), strict=True)), 3e-5
                    )
            for fmt in ("int4", "int8"):
                with hm.from_gguf(self.path, mesh=hm.DeviceMesh.cpu(3), dtype=fmt) as m:
                    self.assertEqual(len(m.logits(ids)._read()), 260)

    def test_numbered_files(self):
        entries, cfg = fixture()

        def write(i, items, **extras):
            path = self.path.with_name(f"tiny-{i + 1:05}-of-00002.gguf")
            meta = {"split.count": 2, "split.no": i, "split.tensors.count": len(entries)}
            if i == 0:
                meta.update(cfg)
            meta.update(extras)
            path.write_bytes(binary(items, meta))
            return path

        first = write(0, entries[::2])
        with self.assertRaises(FileNotFoundError):
            hm.GGUFFile(first)
        second = write(1, entries[1::2])
        with hm.from_gguf(first) as net:
            self.assertEqual(len(net.logits([1])._read()), 260)
        with self.assertRaises(ValueError):
            hm.GGUFFile(second)
        for data, extra in [
            (entries[::2], {}),
            (entries[1:3], {}),
            (entries[1::2], {"general.architecture": "qwen3"}),
            (entries[1::2], {"split.no": 0}),
        ]:
            write(1, data, **extra)
            with self.assertRaises(ValueError):
                hm.GGUFFile(first)

    def test_malformed_data(self):
        entry = ("a", (32,), 2, bytes(18))
        invalid = [
            b"GGUF",
            b"FUGG" + bytes(56),
            binary([entry], version=1),
            binary([entry])[:-1],
            binary([entry, entry]),
            binary([entry], [("x", 1), ("x", 2)]),
            binary([entry], {"general.alignment": 0}),
            binary([entry, ("b", (32,), 2, bytes(18), 0)]),
            binary([entry + (1,)]),
            binary([("w", (31,), 2, bytes(18))]),
            binary([("w", (32,), 99, bytes(32))]),
            pack("<4sIQQQ", b"GGUF", 3, 1, 1, 2**64 - 1),
            pack("<4sIQQ", b"GGUF", 3, 1, 1) + string("x") + pack("<IIQ", 9, 8, 2**64 - 1),
        ]
        for i, data in enumerate(invalid):
            self.path.write_bytes(data)
            with self.subTest(i=i), self.assertRaises(ValueError):
                hm.GGUFFile(self.path)

    def test_native_guards(self):
        for k, skip, cols, n in [(99, 0, 32, 18), (2, 32, 32, 18), (2, 0, 32, 17), (2, 1, 32, 18)]:
            with self.assertRaises(ValueError):
                _native.gguf_rows(k, skip, cols, bytearray(n), 1)
        with self.assertRaises((ValueError, OverflowError)):
            _native.gguf_rows(2, 0, 32, bytearray(pack("<e", float("nan")) + bytes(16)), 1)

    def test_reject_incompatible_decoder_and_tokenizer(self):
        for key, bad in [
            ("general.architecture", "mixtral"),
            ("llama.rope.dimension_count", 4),
            ("llama.rope.scaling.type", "yarn"),
            ("llama.attention.key_length", 10),
            ("tokenizer.ggml.model", "llama"),
            ("tokenizer.ggml.pre", "unsupported"),
            ("tokenizer.ggml.eos_token_id", 259),
            ("tokenizer.ggml.add_bos_token", True),
            ("tokenizer.ggml.tokens", ("a", "a")),
            ("tokenizer.ggml.merges", ("x z",)),
        ]:
            self.path.write_bytes(binary(*fixture(**{key: bad})))
            with self.subTest(key=key), self.assertRaises(ValueError):
                hm.from_gguf(self.path)
