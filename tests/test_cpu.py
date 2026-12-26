"""Compare the CPU paths to independently constructed operations."""
from array import array
import unittest

import hemera as hm
from hemera import nn, _native


def backends():
    return ("reference", "parallel", "accelerate") if _native.HAS_ACCELERATE else ("reference", "parallel")


class CpuKernels(unittest.TestCase):
    def test_batched_product_and_both_adjoints(self):
        # Includes narrow outputs, complete tiles and non-aligned tails.
        for m, k, n in [(3, 5, 7), (8, 9, 16), (7, 11, 13)]:
            left = [[[b + i - t for t in range(k)] for i in range(m)] for b in range(2)]
            right = [[j - 2 * t for j in range(n)] for t in range(k)]
            ref = [[[sum(row[t] * right[t][j] for t in range(k)) for j in range(n)]
                    for row in batch] for batch in left]
            da = [sum(row) for row in right]
            db = [[sum(row[t] for batch in left for row in batch)] * n for t in range(k)]
            for backend in backends():
                with self.subTest(m=m, backend=backend), hm.backend(backend):
                    a, b = hm.tensor(left, requires_grad=True), hm.tensor(right, requires_grad=True)
                    y = a @ b
                    self.assertEqual(y.tolist(), ref)
                    y.sum().backward()
                    self.assertEqual(a.grad.tolist(), [[da] * m] * 2)
                    self.assertEqual(b.grad.tolist(), db)
                    with hm.no_grad():
                        out = a @ b
                        self.assertFalse(out.requires_grad)
                        self.assertEqual(out.tolist(), ref)

    def test_tied_decoder_matches_explicit_modules(self):
        # A zero padding mask runs the unfused module path with the same inputs.
        cfg = nn.DecoderConfig(vocab_size=37, width=16, heads=2, kv_heads=1, context_length=5,
                               layers=2, hidden=23, dropout=0.25, rope_base=512)
        x = hm.tensor([[1, 3, 4, 6, 3], [5, 3, 4, 3, 2]])
        y = hm.tensor([[3, 4, 6, 3, 9], [3, 4, 3, 2, -100]])
        for backend in backends():
            with self.subTest(backend=backend), hm.backend(backend):
                hm.manual_seed(5)
                model = nn.CausalLM(cfg)
                hm.manual_seed(42)
                logits = model(x)
                replay = logits._read()
                self.assertEqual(replay, logits._read())
                loss = nn.token_cross_entropy(logits, y).backward_and_item()
                params = dict(model.named_parameters())
                grads = {name: p.grad._read() for name, p in params.items()}
                for p in params.values():
                    p.zero_grad()
                hm.manual_seed(42)
                explicit = model(x, key_padding_mask=hm.zeros(*x.shape))
                self.assertLess(max(abs(a-b) for a, b in zip(replay, explicit._read(), strict=True)), 2e-5)
                self.assertAlmostEqual(nn.token_cross_entropy(explicit, y).backward_and_item(), loss, places=5)
                for name, p in params.items():
                    delta = max(abs(a-b) for a, b in zip(p.grad._read(), grads[name], strict=True))
                    self.assertLess(delta, 2e-5, name)
                model.eval()
                expected = model.loss(x, y).item()
                with hm.no_grad():
                    actual = model.loss(x, y)
                    self.assertFalse(actual.requires_grad)
                    self.assertEqual(actual.item(), expected)

    def test_tiled_attention_partial_queries_and_broadcast_gradients(self):
        hm.manual_seed(19)
        q = hm.randn(2, 2, 35, 32, requires_grad=True)
        k = hm.randn(2, 1, 41, 32, requires_grad=True)
        v = hm.randn(1, 1, 41, 19, requires_grad=True)
        grad = hm.randn(2, 2, 35, 19)

        def run(mask):
            for inp in (q, k, v):
                inp.zero_grad()
            result = nn.scaled_dot_product_attention(q, k, v, is_causal=causal, key_padding_mask=mask)
            result.backward(grad)
            return (result._read(), *(a.grad._read() for a in (q, k, v)))

        for backend in backends():
            for causal in (False, True):
                with self.subTest(backend=backend, causal=causal), hm.backend(backend):
                    tiled = run(None)
                    streamed = run(hm.zeros(2, 41))
                    for a, b in zip(tiled, streamed, strict=True):
                        self.assertLess(max(abs(x-y) for x, y in zip(a, b, strict=True)), 2e-5)

    def test_many_causal_tiles_and_shared_gradients(self):
        hm.manual_seed(29)
        for backend in backends():
            with hm.backend(backend), self.subTest(backend=backend):
                # The final partial tile passes the last key. The middle
                # tile has to append to the key and value panels.
                q = hm.randn(2, 69, 8, requires_grad=True)
                k = hm.randn(1, 66, 8, requires_grad=True)
                v = hm.randn(1, 66, 11, requires_grad=True)
                seed = hm.randn(2, 69, 11)
                def run(mask):
                    for x in (q, k, v):
                        x.zero_grad()
                    out = nn.scaled_dot_product_attention(q, k, v, is_causal=True, key_padding_mask=mask)
                    out.backward(seed)
                    return [out._read(), *(x.grad._read() for x in (q, k, v))]
                for a, b in zip(run(None), run(hm.zeros(2, 66)), strict=True):
                    self.assertLess(max(abs(u-v) for u, v in zip(a, b, strict=True)), 2e-5)

    def test_shared_matrix_keeps_dimension_limits(self):
        with self.assertRaises(ValueError):
            hm.ones(4097, 1) @ hm.ones(1, 4097)
        self.assertEqual((hm.ones(3) @ hm.ones(3, 4)).shape, (4,))

    def test_custom_forward_and_discrete_ids(self):
        model = nn.CausalLM(nn.DecoderConfig(vocab_size=8, width=8, heads=2, kv_heads=1, hidden=17))
        x = hm.tensor([[1, 2]])
        with self.assertRaises(ValueError):
            model(hm.ones(1, 2, requires_grad=True))
        model.blocks[0].ffn.forward = lambda h: h * 0.0
        with hm.no_grad():
            expected = model.loss(x, x, key_padding_mask=hm.zeros(1, 2))
            self.assertEqual(model.loss(x, x).item(), expected.item())

    def test_reject_invalid_plans_and_buffers(self):
        for tail in [[34, 0, 1], [34, 0, 11], [34, 0, 11, 0, 1, 10000, 0, *([0] * 13)],
                     [34, 0, 11, 2, 1, 10000, 0, *([1] * 13)]]:
            with self.assertRaises(ValueError):
                _native.evaluate(array("Q", [0, 0, *tail]), array("f", [1]), 1, False, "reference")
        with self.assertRaises(ValueError):
            _native.accumulate(array("f", [1]), array("f", [1, 2]))
        with self.assertRaises(ValueError):
            _native.mm_accelerate(array("f", [1]), array("f", [1]), 1, 2, 1)

    def test_repeated_backward_and_parameter_version(self):
        model = nn.CausalLM(nn.DecoderConfig(vocab_size=11, width=12, heads=2, kv_heads=1, hidden=9))
        ids = hm.tensor([[2, 3, 4]])
        loss = model.loss(ids, ids)
        loss.backward()
        first = model.embedding.weight.grad._read()
        loss.backward()
        self.assertEqual(model.embedding.weight.grad._read(), array("f", (2*x for x in first)))
        hm.optim.SGD(model.parameters(), lr=0.01).step()
        with self.assertRaisesRegex(RuntimeError, "parameter changed"):
            loss.backward()


class GreedyDecoding(unittest.TestCase):
    @staticmethod
    def uncached(model, prompt, steps):
        tokens = list(prompt)
        with hm.no_grad():
            for _ in range(steps):
                ids = hm.tensor([tokens[-model.config.context_length:]])
                scores = model(ids)._read()[-model.config.vocab_size:]
                tokens.append(max(range(len(scores)), key=scores.__getitem__))
        return tokens

    def test_matches_full_windows_and_cache_is_per_call(self):
        # Include both a growing prefix and successive evictions. Head
        # dimensions cover unpacked pairs, non-SIMD tails and wide tiles.
        for backend in backends():
            for layers, heads, kv, width, context in [(1, 1, 1, 6, 1), (2, 4, 2, 32, 7),
                                                        (3, 3, 1, 12, 5), (2, 2, 1, 64, 35)]:
                with hm.backend(backend), self.subTest(backend=backend, width=width):
                    hm.manual_seed(38)
                    cfg = nn.DecoderConfig(vocab_size=19, context_length=context, width=width, layers=layers,
                                           heads=heads, kv_heads=kv, hidden=27, dropout=0.35, rope_base=153)
                    model = nn.CausalLM(cfg).eval()
                    prompt = [1, 2, 6, 9]
                    expected = self.uncached(model, prompt, context + 3)
                    self.assertEqual(model.generate(prompt, context + 3), expected)
                    self.assertEqual(model.generate(prompt, 3, eos_id=expected[len(prompt)]),
                                     expected[:len(prompt) + 1])
                    long_prompt = [i % 19 for i in range(context + 3)]
                    self.assertEqual(model.generate(long_prompt, 4), self.uncached(model, long_prompt, 4))
                    self.assertEqual(model.generate(prompt, 0), prompt)
                    # Replacing parameters must invalidate any precomputed state.
                    model.embedding.weight = nn.Parameter(hm.zeros(19, width))
                    self.assertEqual(model.generate(prompt, 3), prompt + [0, 0, 0])

    def test_fallback_and_restore_modes_on_error(self):
        cfg = nn.DecoderConfig(vocab_size=9, context_length=4, width=8, heads=2, kv_heads=1, hidden=11)
        model = nn.CausalLM(cfg)
        model.blocks[0].eval()
        modes = [m.training for m in model.modules()]
        model.embedding.weight = nn.Parameter(hm.ones(9, 8) * float("nan"))
        with self.assertRaisesRegex(ValueError, "Nonfinite generation logits"):
            model.generate([1, 2], 3)
        self.assertEqual([m.training for m in model.modules()], modes)
        model.forward = lambda ids: hm.tensor([[[0.0] * 8 + [1.0]]])
        self.assertEqual(model.generate([2], 3), [2, 8, 8, 8])

    def test_autocast_and_untied_heads(self):
        for tied, mixed in [(False, False), (True, True)]:
            cfg = nn.DecoderConfig(vocab_size=12, context_length=6, width=8, heads=2,
                                   kv_heads=2, hidden=15, tie_embeddings=tied)
            model = nn.CausalLM(cfg).eval()
            with hm.autocast(enabled=mixed):
                self.assertEqual(model.generate([2, 4], 7), self.uncached(model, [2, 4], 7))
