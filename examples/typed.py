"""Python 3.15 shape contracts. Run with python3 -m examples.typed."""
from typing import Literal

from hemera import Tensor, ShapeError, check_shapes, ones


@check_shapes
def project[*Batch, K, N](x: Tensor[*Batch, K], w: Tensor[K, N]) -> Tensor[*Batch, N]:
    return x @ w


@check_shapes
def rgb[B, H, W](image: Tensor[B, Literal[3], H, W]) -> Tensor[B, Literal[3], H, W]:
    return image.relu()


@check_shapes(x="batch time features", bias="features", returns="batch time features")
def add_bias(x, bias):
    return x + bias


if __name__ == "__main__":
    print(project(ones(2, 3, 4), ones(4, 8)).shape)
    print(rgb(ones(2, 3, 16, 16)).shape)
    try:
        add_bias(ones(2, 3, 4), ones(5))
    except ShapeError as e:
        print(e)
