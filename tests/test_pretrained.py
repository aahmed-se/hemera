"""Synthetic local Hugging Face checkpoints. No network or optional dependencies."""

import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from hemera.hf_tokenizer import _BYTES


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def fixture(root, *, split=False, tied=True, precision=hm.float32):
    hm.manual_seed(5)
    vocab = {c: i for i, c in enumerate(_BYTES)}
    vocab.update({"he": 256, "hel": 257, "<stop>": 258})
    write(
        root / "tokenizer.json",
        dict(
            pre_tokenizer={"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
            decoder={"type": "ByteLevel"},
            added_tokens=[dict(id=258, content="<stop>", special=True)],
            model=dict(type="BPE", vocab=vocab, merges=["h e", ["he", "l"]]),
        ),
    )
    write(root / "tokenizer_config.json", dict(eos_token="<stop>"))
    cfg = dict(
        model_type="llama",
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=24,
        num_hidden_layers=1,
        vocab_size=259,
        rms_norm_eps=1e-6,
        max_position_embeddings=48,
        tie_word_embeddings=tied,
        eos_token_id=258,
    )
    write(root / "config.json", cfg)
    model = hm.nn.CausalLM(
        hm.nn.DecoderConfig(
            width=16,
            heads=4,
            kv_heads=2,
            hidden=24,
            layers=1,
            vocab_size=259,
            context_length=48,
            tie_embeddings=tied,
        )
    ).eval()
    b = model.blocks[0]
    state = {"model.embed_tokens.weight": model.embedding.weight, "model.norm.weight": model.norm.weight}
    if model.head is not None:
        state["lm_head.weight"] = model.head.weight
    for key, layer in (
        ("self_attn.q_proj", b.attention.q),
        ("self_attn.k_proj", b.attention.k),
        ("self_attn.v_proj", b.attention.v),
        ("self_attn.o_proj", b.attention.out),
        ("input_layernorm", b.attn_norm),
        ("post_attention_layernorm", b.ffn_norm),
        ("mlp.gate_proj", b.ffn.gate),
        ("mlp.up_proj", b.ffn.up),
        ("mlp.down_proj", b.ffn.down),
    ):
        value = layer.weight
        if key in ("self_attn.q_proj", "self_attn.k_proj"):
            rows = value.tolist()
            value = hm.tensor([rows[i + j] for i in range(0, len(rows), 4) for j in (0, 2, 1, 3)])
        state["model.layers.0." + key + ".weight"] = value
    state = {k: v.detach().to(precision) for k, v in state.items()}
    if split:
        index = {}
        for i in range(2):
            name = f"model-{i}.safetensors"
            part = dict(list(state.items())[i::2])
            hm.save_safetensors(part, root / name)
            index.update(dict.fromkeys(part, name))
        write(root / "model.safetensors.index.json", {"weight_map": index})
    else:
        hm.save_safetensors(state, root / "model.safetensors")
    return model


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_dense_split_and_untied(self):
        for split, tied in [(False, True), (True, False)]:
            original = fixture(self.root, split=split, tied=tied)
            with hm.from_pretrained(self.root, mesh=hm.DeviceMesh.cpu(2)) as net:
                ids = net.tokenizer.encode("hello")
                self.assertEqual(ids, [257, 108, 111])
                self.assertEqual(
                    net.tokenizer.decode(net.tokenizer.encode(" 💚\nhel世界<stop>")), " 💚\nhel世界<stop>"
                )
                with hm.no_grad():
                    expected = original(hm.tensor([ids], dtype=hm.int32))._read()[-259:]
                self.assertLess(
                    max(abs(x - y) for x, y in zip(net.logits(ids)._read(), expected, strict=True)), 3e-5
                )
                self.assertEqual(
                    net.generate("hello", 3),
                    net.tokenizer.decode(net.generate(ids, 3)[len(ids) :], skip_special_tokens=True),
                )
                self.assertEqual(net.eos_ids, (258,))

    def test_half_and_packed_shards(self):
        for dtype in (hm.bfloat16, hm.float16):
            fixture(self.root, split=True, precision=dtype)
            for fmt in (hm.int4, hm.int8):
                with (
                    hm.from_pretrained(self.root, dtype=fmt, block_size=4) as one,
                    hm.from_pretrained(self.root, dtype=fmt, block_size=4, mesh=hm.DeviceMesh.cpu(2)) as two,
                ):
                    self.assertEqual(one.generate([20, 12], 4), two.generate([20, 12], 4))

    def test_reject_index_traversal_and_inconsistency(self):
        fixture(self.root, split=True)
        p = self.root / "model.safetensors.index.json"
        data = json.loads(p.read_text())
        first = next(iter(data["weight_map"]))
        for target in ("../escape.safetensors", "model-1.safetensors", "not-pickle.bin"):
            data["weight_map"][first] = target
            write(p, data)
            with self.assertRaises(ValueError):
                hm.from_pretrained(self.root)
        with self.assertRaises(FileNotFoundError):
            hm.from_pretrained("owner/unknown", cache_dir=self.root)

    def test_unsupported_model_and_tokenizer(self):
        fixture(self.root)
        config = self.root / "config.json"
        good = json.loads(config.read_text())
        for extra in [
            dict(rope_scaling={"type": "linear"}),
            dict(attention_bias=True),
            dict(hidden_size=32),
            dict(model_type="unrecognized"),
            dict(eos_token_id=9999),
            dict(rope_theta=1.25),
        ]:
            write(config, good | extra)
            with self.assertRaises(ValueError):
                hm.from_pretrained(self.root)
        write(config, good)
        p = self.root / "tokenizer.json"
        write(p, json.loads(p.read_text()) | dict(normalizer=dict(type="Lowercase")))
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            hm.from_pretrained(self.root)

    @unittest.skipUnless(os.name == "posix", "Uses a sparse file")
    def test_sparse_mapped_rows_past_32_bit_offsets(self):
        path = self.root / "wide.safetensors"
        size = (1 << 32) + 8
        header = json.dumps({"big": dict(shape=[size // 8, 2], dtype="F32", data_offsets=[0, size])}).encode()
        with path.open("wb") as stream:
            stream.write(len(header).to_bytes(8, "little") + header)
            stream.seek(8 + len(header) + size - 8)
            stream.write(struct.pack("<ff", 2.0, 3.0))
        with hm.MappedWeights(path) as weights:
            value = weights["big"]
            self.assertEqual(value.read(1 << 29).tolist(), [[2.0, 3.0]])
            with self.assertRaises(ValueError):
                value.read()
            with self.assertRaises(ValueError):
                value.read(-1)
        with self.assertRaises(ValueError):
            value.read(0, 1)


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_and_eos_without_exposing_stop_bytes(self):
        import asyncio
        from hemera.server import InferenceServer
        from mini_gpt.client import complete

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            fixture(path, split=True)
            with hm.from_pretrained(path, mesh=hm.DeviceMesh.cpu(2)) as model:
                generated = model.generate("hello", 3)
                token = model.generate(model.tokenizer.encode("hello"), 1)[-1]
                async with InferenceServer(model, num_pages=12).listen() as server:
                    for stream in (True, False):
                        result = await asyncio.to_thread(
                            complete, "hello", port=server.port, stream=stream, tokens=3
                        )
                        self.assertEqual(result["text"], generated)
                        self.assertEqual(server.metrics()["batch"]["used_pages"], 0)
                model.eos_ids = (token,)
                async with InferenceServer(model, num_pages=12).listen() as server:
                    result = await asyncio.to_thread(complete, "hello", port=server.port, stream=True, tokens=4)
                    self.assertEqual(result["text"], "")
                    self.assertEqual(result["usage"]["completion_tokens"], 1)
                    self.assertEqual(server.metrics()["execution"]["ranks"], 2)
