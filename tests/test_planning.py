"""Decoder preflight, including checks against allocated training buffers."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hemera as hm
from mini_gpt import pretrain


CFG = hm.nn.DecoderConfig(vocab_size=17, context_length=5, width=8, hidden=13,
                          heads=2, kv_heads=1, layers=2, dropout=0.1)


class Plans(unittest.TestCase):
    def test_estimates_match_training_buffers(self):
        for tied, dtype in ((True, hm.float32), (False, hm.float32), (True, hm.float16),
                            (False, hm.bfloat16)):
            cfg = replace(CFG, tie_embeddings=tied)
            model = hm.nn.CausalLM(cfg)
            optimizer = hm.optim.AdamW(model.parameters())
            x, y = hm.ones(2, 4, dtype=hm.int32), hm.zeros(2, 4, dtype=hm.int32)
            expected = hm.plan(cfg, batch_size=2, sequence_length=4, precision=dtype)
            with hm.autocast(dtype if dtype != hm.float32 else "float16", enabled=dtype != hm.float32):
                estimate = hm.plan(model, batch_size=2, sequence_length=4, optimizer=optimizer)
                self.assertEqual(estimate, expected)
                with hm.profile_storage() as stats:
                    model.loss(x, y).backward_and_item()
                    optimizer.step()
            self.assertEqual(stats.tape_input_bytes, expected.tape_input_bytes)
            self.assertEqual(stats.workspace_allocated_bytes + stats.workspace_reused_bytes,
                             expected.tape_input_bytes)
            self.assertEqual(sum(p.nbytes for p in model.parameters()), expected.parameter_bytes)
            self.assertEqual(sum(p.grad.nbytes for p in model.parameters()), expected.gradient_bytes)
            self.assertEqual(sum(4 * (len(m) + len(v)) for m, v, _ in optimizer.moments.values()),
                             expected.optimizer_bytes)
            self.assertEqual(expected.logits_bytes, 2 * 4 * 17 * 4)
            self.assertEqual(hm.plan(model, optimizer=optimizer).optimizer_bytes, expected.optimizer_bytes)

    def test_planning_does_not_run_training(self):
        cfg = replace(CFG, vocab_size=256)
        data = hm.StreamingDataset(lambda: iter(["a sentence"]), context_length=4, batch_size=2)
        model = hm.nn.CausalLM(cfg, checkpoint_blocks=True)
        opt = hm.optim.Adam(model.parameters())
        trainer = hm.Trainer(model, opt, data, accumulation_steps=3)
        hm.manual_seed(717)
        first = hm.randn(2).tolist()
        hm.manual_seed(717)
        with hm.profile_storage() as stats, hm.backend("parallel"):
            estimate = trainer.memory_plan()
            estimate.validate()
        self.assertEqual(stats.owned_bytes + stats.tape_input_bytes, 0)
        self.assertEqual(hm.randn(2).tolist(), first)
        self.assertEqual((trainer.tokens, trainer.step, opt.moments), (0, 0, {}))
        self.assertEqual(estimate, hm.plan(cfg, device="parallel", batch_size=2, sequence_length=4,
                                           accumulation_steps=3, checkpoint_blocks=True))
        single = hm.plan(cfg, batch_size=2, sequence_length=4, checkpoint_blocks=True)
        self.assertEqual(estimate.host_peak_bytes - single.host_peak_bytes, 2 * 2 * 4 * 8)
        self.assertGreater(single.replay_bytes, 0)
        self.assertLess(single.host_peak_bytes, hm.plan(cfg, batch_size=2, sequence_length=4).host_peak_bytes)

    def test_optimizer_and_tying(self):
        model = hm.nn.CausalLM(CFG)
        partial = hm.optim.SGD([model.embedding.weight], momentum=0.8)
        self.assertEqual(hm.plan(model, optimizer=partial).optimizer_bytes, 17 * 8 * 4)
        self.assertEqual(hm.plan(model, optimizer="sgd").optimizer_bytes, 0)
        self.assertEqual(hm.plan(replace(CFG, tie_embeddings=False)).parameter_count -
                         hm.plan(CFG).parameter_count, 17 * 8)
        with self.assertRaisesRegex(ValueError, "outside"):
            hm.plan(hm.nn.CausalLM(CFG), optimizer=partial)
        with self.assertRaises(TypeError):
            hm.plan(CFG, optimizer=partial)
        with self.assertRaises(ValueError):
            hm.plan(CFG, optimizer="adagrad")
        model.blocks[0].ffn.gate = hm.nn.Linear(8, 13)
        with self.assertRaisesRegex(ValueError, "built-in"):
            hm.plan(model)

    def test_shape_limits_before_allocation(self):
        cfg = pretrain.decoder(8192, "10m")
        self.assertEqual(hm.plan(cfg).parameter_count, 10_367_680)
        self.assertEqual(hm.plan(cfg, batch_size=4).logits_bytes, 2**26)
        with self.assertRaisesRegex(ValueError, "Logits"):
            hm.plan(cfg, batch_size=5)
        hm.plan(cfg, batch_size=8, sequence_length=1)
        for dtype in (hm.float16, hm.bfloat16):
            # The fused CPU decoder flattens token axes before computing dW.
            mixed = hm.plan(cfg, batch_size=8, sequence_length=1, precision=dtype, checkpoint_blocks=True)
            self.assertEqual(mixed.parameter_count, 10_367_680)
            self.assertGreater(mixed.replay_bytes, 0)
            with self.assertRaisesRegex(ValueError, "weight gradient"):
                hm.plan(cfg, batch_size=8, sequence_length=1, precision=dtype, device="nvidia")
        for invalid in (dict(sequence_length=6), dict(sequence_length=0), dict(batch_size=True),
                        dict(accumulation_steps=-1), dict(precision="int32"), dict(device="cuda"),
                        dict(checkpoint_blocks=True, device="metal"),
                        dict(checkpoint_blocks=True, precision=hm.bfloat16, device="webgpu")):
            with self.assertRaises(ValueError):
                hm.plan(CFG, **invalid)
        with self.assertRaises(ValueError):
            hm.plan(replace(CFG, hidden=2**32))
        with self.assertRaises(ValueError):
            hm.plan(replace(CFG, layers=2**65))

    def test_exact_budget_and_remote_validation(self):
        hw = hm.Hardware("nvidia")
        with patch("hemera.tensor.available_backends", return_value=("reference",)) as discover:
            estimate = hm.plan(CFG, device=hw)
            exact = replace(hw, host_bytes=estimate.host_peak_bytes, device_bytes=estimate.device_peak_bytes,
                            max_buffer_bytes=estimate.largest_buffer_bytes)
            hm.plan(CFG, device=exact).validate(require_available=False)
            discover.assert_not_called()
            with self.assertRaisesRegex(ValueError, "unavailable"):
                estimate.validate()
        for field in ("device_bytes", "max_buffer_bytes", "host_bytes"):
            small = replace(exact, **{field: getattr(exact, field) - 1})
            with self.assertRaisesRegex(MemoryError, "short by 1 byte"):
                hm.plan(CFG, device=small).validate(require_available=False)
        with self.assertRaisesRegex(MemoryError, "short by 128 bytes"):
            hm.plan(CFG, device=replace(exact, host_reserve_bytes=128)).validate(require_available=False)
        metal = hm.plan(CFG, device="metal")
        self.assertEqual(metal.required_host_bytes, metal.host_peak_bytes + metal.device_peak_bytes)
        with self.assertRaisesRegex(MemoryError, "Unified"):
            hm.plan(CFG, device=hm.Hardware("metal", host_bytes=metal.host_peak_bytes)).validate()
        self.assertIn("unified peak", metal.memory_report())

    def test_transfer_counts_and_cache_reuse(self):
        # One block with eight projections including the LM head.
        cfg = replace(CFG, layers=1)
        full = hm.plan(cfg, device="vulkan")
        half = hm.plan(cfg, device="vulkan", precision=hm.float16)
        triple = hm.plan(cfg, device="vulkan", accumulation_steps=3)
        self.assertEqual(full.resident_bytes, full.parameter_bytes - 3 * 8 * 4)
        self.assertEqual(half.resident_bytes * 2, full.resident_bytes)
        self.assertEqual(hm.plan(cfg, device="metal", precision=hm.bfloat16).resident_bytes, 0)
        self.assertEqual(full.device_peak_bytes, triple.device_peak_bytes)
        self.assertEqual(full.readback_bytes * 3, triple.readback_bytes)
        self.assertEqual((full.upload_bytes - full.resident_bytes) * 3,
                         triple.upload_bytes - full.resident_bytes)
        self.assertEqual(hm.plan(cfg).device_peak_bytes, 0)
        self.assertEqual(hm.plan(cfg).upload_bytes, 0)

    def test_hardware_descriptions(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.json"
            spec = dict(device="webgpu", host_bytes=1 << 30, unified=True)
            path.write_text(json.dumps(spec))
            self.assertEqual(hm.Hardware.from_json(path), hm.Hardware(**spec))
            for source in ('{}', '{"device":"metal","device":"parallel"}', '{"device":"metal","typo":1}'):
                path.write_text(source)
                with self.assertRaises((TypeError, ValueError)):
                    hm.Hardware.from_json(path)
        for spec in (dict(device_bytes=20), dict(host_bytes=0), dict(host_bytes=True),
                     dict(device="nvidia", max_buffer_bytes=-1)):
            with self.assertRaises(ValueError):
                hm.Hardware(**spec)

    def test_pretrain_rejects_before_output_and_preserves_resume(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as err:
            out = Path(tmp) / "run"
            args = ["--out", str(out), "--steps", "1"]
            pretrain.main(args + ["--plan-only", "--preset", "10m"])
            self.assertIn("Estimated host peak", stdout.getvalue())
            self.assertFalse(out.exists())
            with self.assertRaises(SystemExit) as caught:
                pretrain.main(args + ["--memory-mib", "1", "--preset", "10m"])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("short by", err.getvalue())
            self.assertFalse(out.exists())
            pretrain.main(args + ["--memory-mib", "8", "--reserve-mib", "2", "--checkpoint-blocks"])
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            pretrain.main(args + ["--resume", "--plan-only"])
            self.assertIn("checkpointing on", stdout.getvalue())
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    @unittest.skipUnless(hm.webgpu.adapters(), "Requires a WebGPU adapter")
    def test_webgpu_tensor_payloads_match_live_dispatches(self):
        engine = hm.webgpu._Engine
        upload, product = engine.upload, engine.product

        def track_upload(self, data):
            nonlocal sent
            # Headers are bytes. Tensor uploads use typed memory views.
            if isinstance(data, memoryview):
                sent += data.nbytes
            return upload(self, data)

        def track_product(self, metadata, *args, **kwargs):
            nonlocal received
            result = product(self, metadata, *args, **kwargs)
            received += result.size
            return result

        with hm.backend("webgpu"), patch.object(engine, "upload", track_upload), \
                patch.object(engine, "product", track_product):
            for dtype in (hm.float32, hm.float16, hm.bfloat16):
                model = hm.nn.CausalLM(CFG)
                x, y = hm.ones(1, 3), hm.zeros(1, 3)
                sent = received = 0
                with hm.autocast(dtype if dtype != hm.float32 else "float16", enabled=dtype != hm.float32):
                    estimate = hm.plan(model, sequence_length=3, accumulation_steps=2)
                    for _ in range(2):
                        model.loss(x, y).backward_and_item()
                self.assertEqual(sent, estimate.upload_bytes, dtype)
                self.assertEqual(received, estimate.readback_bytes, dtype)
