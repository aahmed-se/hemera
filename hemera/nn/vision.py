"""Convolution and pooling with NCHW layout."""
import math
import operator

from ..shapes import check_shapes
from ..tensor import Tensor, _op, _rng, _shape, tensor, zeros, _UNFOLD, _MAXPOOL, _AVGPOOL
from .modules import Module, Parameter


def _window(x, code, kernel, stride, padding):
    k, s, p = map(operator.index, (kernel, stride, padding))
    if (x.ndim != 4 or not 1 <= k <= 4096 or not 1 <= s <= 16_777_216
            or not 0 <= p <= 16_777_216 or (code != _UNFOLD and p > k // 2)):
        raise ValueError("Expected NCHW data, positive kernel and stride, and valid padding")
    n, c, h, w = x.shape
    oh, ow = (h + 2*p - k) // s + 1, (w + 2*p - k) // s + 1
    shape = _shape((n, c, oh, ow))
    if code == _UNFOLD:
        shape = _shape((n, c*k*k, oh*ow))
    return _op(code, shape, x, axis=(k, s, p)), oh, ow


@check_shapes
def conv2d[B, C, H, W, O, K](x: Tensor[B, C, H, W], weight: Tensor[O, C, K, K],
                            bias: Tensor[O] | None = None, stride=1, padding=0):
    """NCHW cross-correlation with square OIHW filters and zero padding."""
    if x.ndim != 4 or weight.ndim != 4 or x.shape[1] != weight.shape[1]:
        raise ValueError("Expected compatible [N,C,H,W] inputs and [O,C,K,K] filters")
    outputs, _, k, width = weight.shape
    if k != width or (bias is not None and bias.shape != (outputs,)):
        raise ValueError("Expected square filters and one bias per output channel")
    patches, h, w = _window(x, _UNFOLD, k, stride, padding)
    y = (weight.reshape(outputs, -1) @ patches).reshape(x.shape[0], outputs, h, w)
    return y if bias is None else y + bias.reshape(1, outputs, 1, 1)


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        k = operator.index(kernel_size)
        m, n, _, _ = _shape((out_channels, in_channels, k, k))
        self.stride, self.padding = operator.index(stride), operator.index(padding)
        if self.stride <= 0 or self.padding < 0:
            raise ValueError("Invalid stride or padding")
        bound = math.sqrt(6 / ((m + n) * k * k))
        flat = [_rng.uniform(-bound, bound) for _ in range(m * n * k * k)]
        self.weight = Parameter(tensor(flat).reshape(m, n, k, k))
        self.bias = Parameter(zeros(m)) if bias else None

    def forward(self, x):
        return conv2d(x, self.weight, self.bias, self.stride, self.padding)


def max_pool2d(x, kernel_size, stride=None, padding=0):
    s = kernel_size if stride is None else stride
    return _window(x, _MAXPOOL, kernel_size, s, padding)[0]


def avg_pool2d(x, kernel_size, stride=None, padding=0):
    s = kernel_size if stride is None else stride
    return _window(x, _AVGPOOL, kernel_size, s, padding)[0]


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x):
        return max_pool2d(x, self.kernel_size, self.stride, self.padding)


class AvgPool2d(MaxPool2d):
    def forward(self, x):
        return avg_pool2d(x, self.kernel_size, self.stride, self.padding)
