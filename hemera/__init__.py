"""Hemera. A compact training engine implemented in Blood."""
import sys
if sys.version_info < (3, 15):
    raise ImportError("Hemera 0.9 requires Python 3.15 or newer")

from .shapes import Shape, ShapeError, check_shapes
from .tensor import (Tensor, tensor, ones, zeros, randn, backend, get_backend,
                     available_backends, manual_seed, no_grad, autocast)
from . import autograd, nn, optim, metal, distributed, webgpu
from .autograd import gradcheck
from .data import TensorDataset, DataLoader
from .text import ByteTokenizer, ByteCorpus
from .checkpoint import save, load, save_checkpoint, load_checkpoint

__version__ = "0.9.0"
__all__ = ["Tensor", "Shape", "ShapeError", "check_shapes", "tensor", "ones", "zeros", "randn", "backend", "get_backend",
           "available_backends", "manual_seed", "no_grad", "autocast", "autograd", "gradcheck", "nn", "optim", "metal", "distributed", "webgpu",
           "ByteTokenizer", "ByteCorpus", "TensorDataset", "DataLoader", "save", "load", "save_checkpoint", "load_checkpoint"]
