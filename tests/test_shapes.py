"""Shape contracts must fail before computation and never share bindings across calls."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal

import hemera as hm
from hemera import Shape, ShapeError, Tensor, check_shapes


class Contracts(unittest.TestCase):
    def test_shared_axis_before_evaluation(self):
        calls = []

        @check_shapes
        def dot[*Batch, K, N](a: Tensor[*Batch, K], w: Tensor[K, N]) -> Tensor[*Batch, N]:
            calls.append(True)
            return a @ w

        with self.assertRaisesRegex(ShapeError, "argument 'w' axis 0 .*expected 4.*'a' axis 2.*got 5"):
            dot(hm.ones(2, 3, 4), hm.ones(5, 6))
        self.assertFalse(calls)
        self.assertEqual(dot(hm.ones(2, 3, 4), hm.ones(4, 6)).shape, (2, 3, 6))
        self.assertEqual(dot(hm.ones(5), hm.ones(5, 2)).shape, (2,))

    def test_optional_and_literal_contract(self):
        @check_shapes
        def rgb[B, H, W](x: Tensor[B, Literal[3], H, W],
                         extra: Tensor[B, Literal[3], H, W] | None = None) -> Tensor[B, Literal[3], H, W]:
            return x if extra is None else x + extra

        x = hm.ones(4, 3, 2, 2)
        self.assertIs(rgb(x), x)
        with self.assertRaisesRegex(ShapeError, "expected 3, got 1"):
            rgb(hm.ones(4, 1, 2, 2))
        with self.assertRaisesRegex(ShapeError, "extra"):
            rgb(x, extra=hm.ones(1, 3, 2, 2))
        with self.assertRaisesRegex(ShapeError, "rank"):
            rgb(hm.ones(3, 2, 2))

    def test_return_shape_and_tuple(self):
        @check_shapes
        def bad[B, K](x: Tensor[B, K]) -> tuple[Tensor[B], Tensor[()]]:
            return x.sum(1), x.sum(0)

        with self.assertRaisesRegex(ShapeError, r"return\[1\] expected rank 0"):
            bad(hm.ones(3, 2))

    def test_repeated_axis_and_named_groups(self):
        @check_shapes(a="*batch size size", b="*batch size", returns="*batch size")
        def fn(a, b):
            return a.sum(-1) + b

        self.assertEqual(fn(hm.ones(2, 3, 4, 4), hm.ones(2, 3, 4)).shape, (2, 3, 4))
        with self.assertRaisesRegex(ShapeError, "size"):
            fn(hm.ones(2, 4, 5), hm.ones(2, 4))
        with self.assertRaisesRegex(ShapeError, "batch"):
            fn(hm.ones(2, 4, 4), hm.ones(1, 4))

    def test_annotated_concurrent_calls(self):
        @check_shapes
        def feature(x: Annotated[Tensor, Shape("batch", 4)]) -> Annotated[Tensor, Shape("batch")]:
            return x.sum(-1)

        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(lambda n: feature(hm.ones(n, 4)).shape, range(1, 32))),
                             [(n,) for n in range(1, 32)])
        with self.assertRaises(ShapeError):
            feature([1, 2, 3, 4])

    def test_invalid_declarations(self):
        with self.assertRaises(TypeError):
            check_shapes(typo="batch")(lambda x: x)
        for invalid in ("*batch *tokens", "0", "a+b", "2.5"):
            with self.assertRaises(ValueError):
                Shape(invalid)

    def test_mse_rejects_unintentional_broadcast(self):
        with self.assertRaisesRegex(ShapeError, "broadcast"):
            hm.nn.mse_loss(hm.ones(4, 1), hm.ones(4))
        with self.assertRaisesRegex(ShapeError, "Linear"):
            hm.nn.Linear(3, 4)(hm.ones(2, 5))
        with self.assertRaisesRegex(ShapeError, "weight"):
            hm.nn.Conv2d(3, 4, 3)(hm.ones(2, 1, 5, 5))


if __name__ == "__main__":
    unittest.main()
