"""Packed GGUF device tests use synthetic blocks, including unaligned rank slices."""

from array import array
from contextlib import closing
import math
from pathlib import Path
import random
from struct import pack_into
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import _native
from hemera._gguf_gpu import VocabPlan, packed_projection
from hemera._web_gguf import shader
from hemera.gguf import _PackedRows, _TYPES
from hemera.tensor import _leaf
from tests.gguf_blocks import _FIELDS
from tests.test_gguf import binary, fixture


def devices():
    return [d for d in ("metal", "webgpu") if d in hm.available_backends()]


def payload(kind, n=5, skip=7, trim=12):
    _, tile, size = _TYPES[kind]
    rng = random.Random(42 + kind)
    raw = bytearray(rng.randbytes(n * size * 3))
    for base in range(0, len(raw), size):
        for offset in _FIELDS[kind]:
            pack_into("<e", raw, base + offset, rng.uniform(-0.1, 0.1))
    return _PackedRows(kind, skip, 3 * tile - skip - trim, 3 * size, raw)


class GPUBlocks(unittest.TestCase):
    def test_pre_upload_validation(self):
        for kind in _FIELDS:
            p = payload(kind)
            _native.gguf_validate(kind, p.skip, p.cols, 5, p.codes)
            for offset in _FIELDS[kind]:
                raw = p.codes[:]
                pack_into("<e", raw, len(raw) - _TYPES[kind][2] + offset, float("inf"))
                with self.subTest(kind=kind, offset=offset), self.assertRaises(ValueError):
                    packed_projection(self.fail, p, 5, raw)
            with self.assertRaises(ValueError):
                _native.gguf_validate(kind, p.skip, p.cols, 5, p.codes[:-1])
            with self.assertRaises(ValueError):
                _native.gguf_validate(kind, _TYPES[kind][1], p.cols, 5, p.codes)

    def test_wgsl_variants(self):
        for kind in _FIELDS:
            for gather in (False, True):
                code = shader(kind, 3, 5, 17, gather)
                self.assertIn("array<u32>", code)
                self.assertIn("unpack2x16float", code)
                self.assertNotIn("enable f16", code)
                self.assertEqual("workgroupBarrier()" in code, not gather)

    @unittest.skipUnless(devices(), "GPU required")
    def test_gather_and_products_for_all_formats(self):
        for dev in devices():

            def put(shape, data):
                return hm.upload(_leaf(shape, data), dev)

            for k in _FIELDS:
                for skip, trim in ((0, 0), (7, 12)):
                    p = payload(k, skip=skip, trim=trim)
                    cols = p.cols
                    ref = _native.gguf_rows(k, skip, cols, p.codes, 5)
                    proj = packed_projection(put, p, 5, p.codes)
                    with self.subTest(device=dev, kind=k, skip=skip), closing(proj.weight):
                        self.assertEqual(proj.weight.nbytes, (len(p.codes) + 3) // 4 * 4)
                        # Odd block counts exercise the padding of the last u32.
                        self.assertEqual(proj.weight.cpu()._read().tobytes()[: len(p.codes)], p.codes)
                        ids = [4, 2, 0, 4, 1, 3]
                        with closing(VocabPlan(proj, len(ids), True)) as lookup:
                            expected = array("f")
                            for i in ids:
                                expected.extend(ref[i * cols : (i + 1) * cols])
                            self.assertEqual(lookup.execute(ids), expected)
                            with self.assertRaises(ValueError):
                                lookup.execute([5] * len(ids))
                        x = array("f", (math.sin(i) * 0.001 for i in range(2 * cols)))
                        with closing(VocabPlan(proj, 2, False)) as linear:
                            actual = linear.execute(x)
                            for i, v in enumerate(actual):
                                want = math.fsum(
                                    x[i // 5 * cols + j] * ref[i % 5 * cols + j] for j in range(cols)
                                )
                                self.assertAlmostEqual(v, want, delta=3e-6)

    @unittest.skipUnless(devices(), "GPU required")
    def test_decoder_stays_packed_and_shares_embeddings(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            for qwen in (False, True):
                path.write_bytes(binary(*fixture(qwen)))
                with hm.from_gguf(path) as cpu:
                    ids = [257, 4, 129, 258, 2]
                    logits = cpu.logits(ids)._read()
                    stored = cpu.weight_bytes
                for dev in devices():
                    with (
                        self.subTest(qwen=qwen, device=dev),
                        patch.object(_native, "gguf_rows", side_effect=AssertionError("Host decode")),
                        hm.from_pretrained(path, device=dev) as gpu,
                    ):
                        self.assertEqual(gpu.format, "gguf")
                        self.assertEqual(gpu.weight_bytes, stored)
                        self.assertLessEqual(gpu.device_bytes, stored)
                        rank = gpu._ranks[0]
                        _, _, embedding, head = rank.vocab[0]
                        self.assertEqual(embedding is head, not qwen)
                        self.assertTrue(
                            all(
                                p.kind >= 100 and p.scale is None
                                for pair in rank.layers
                                for stage in pair
                                for p in stage.projections
                            )
                        )
                        actual = gpu.logits(ids)._read()
                        self.assertLess(max(abs(x - y) for x, y in zip(actual, logits, strict=True)), 4e-5)
                    self.assertTrue(head.weight.closed)

    @unittest.skipUnless(devices(), "GPU required")
    def test_cpu_gpu_mesh_partial_blocks_and_half_kv(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mix.gguf"
            entries, cfg = fixture(True)
            # Mix a dense FFN projection into the otherwise packed decoder.
            i = next(i for i, t in enumerate(entries) if t[0] == "blk.0.ffn_gate.weight")
            entries[i] = (entries[i][0], (96, 64), 0, array("f", [0.01] * (96 * 64)).tobytes())
            path.write_bytes(binary(entries, cfg))
            for dev in devices():
                for placement in ([dev], ["cpu", dev]):
                    half = len(placement) == 1
                    opts = dict(page_size=4, max_sequences=2, num_pages=10, share_prefix=True)
                    with (
                        self.subTest(mesh=placement),
                        hm.from_gguf(path) as cpu,
                        hm.from_gguf(
                            path,
                            mesh=hm.DeviceMesh(placement),
                            dtype="gguf",
                            kv_dtype="float16" if half else "float32",
                        ) as net,
                        cpu.cache(**opts) as ref,
                        net.cache(**opts) as c,
                    ):
                        for chunks in (
                            {0: [253, 1, 255], 1: [253, 1, 255]},
                            {0: [3], 1: [241]},
                            {0: [34], 1: [248]},
                            {0: [9], 1: [3]},
                        ):
                            expected = ref.append(chunks)._read()
                            got = c.append(chunks)._read()
                            error = max(abs(x - y) for x, y in zip(expected, got, strict=True))
                            self.assertLess(error, 0.001 if half else 4e-5)
                        self.assertGreater(c.execution_stats["plan_hits"], 0)
                        self.assertEqual(c.transfers["model_upload_bytes"], net.device_bytes)
                        for slot in (0, 1):
                            c.release(slot)
                        self.assertEqual(c.free_pages, c.num_pages)
