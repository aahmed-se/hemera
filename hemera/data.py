"""Aligned, in-memory tensor datasets and deterministic minibatches."""
from array import array
import operator
import random

from .tensor import Tensor, tensor, _rng, _leaf, _shape


class TensorDataset:
    def __init__(self, *tensors):
        self.tensors = tuple(t if isinstance(t, Tensor) else tensor(t) for t in tensors)
        if not self.tensors or any(t.ndim == 0 for t in self.tensors):
            raise ValueError("Expected at least one tensor with a sample axis")
        if any(t.shape[0] != len(self) for t in self.tensors):
            raise ValueError("All sample counts must match")

    def __len__(self):
        return self.tensors[0].shape[0]

    def __getitem__(self, index):
        index = operator.index(index)
        if not -len(self) <= index < len(self):
            raise IndexError("Dataset index out of bounds")
        return self.batch([index % len(self)], single=True)

    def batch(self, indices, single=False):
        # Copy only the selected rows. Keep the full dataset out of each tape.
        indices = tuple(operator.index(i) for i in indices)
        if not indices or any(i < 0 or i >= len(self) for i in indices):
            raise IndexError("Dataset index out of bounds")
        if single and len(indices) != 1:
            raise ValueError("Expected one sample")
        result = []
        for field in self.tensors:
            data = field._packed()
            width = field.numel() // len(self)
            dims = (() if single else (len(indices),)) + field.shape[1:]
            shape = _shape(dims)
            values = array(field.dtype.typecode)
            for i in indices:
                values.extend(data[i * width:(i + 1) * width])
            result.append(_leaf(shape, values, dtype=field.dtype))
        return tuple(result)


class DataLoader:
    """Each iteration advances one epoch. Reproduce any epoch with set_epoch."""
    def __init__(self, dataset, batch_size=1, shuffle=False, drop_last=False, *, seed=None):
        if not isinstance(dataset, TensorDataset):
            raise TypeError("Expected a TensorDataset")
        self.dataset = dataset
        self.batch_size = operator.index(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.shuffle, self.drop_last = shuffle, drop_last
        self.seed = _rng.getrandbits(64) if seed is None else operator.index(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        epoch = operator.index(epoch)
        if epoch < 0:
            raise ValueError("Expected a nonnegative epoch")
        self.epoch = epoch

    def __len__(self):
        whole, tail = divmod(len(self.dataset), self.batch_size)
        return whole + int(bool(tail) and not self.drop_last)

    def __iter__(self):
        order = list(range(len(self.dataset)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)
        self.epoch += 1
        for batch in range(len(self)):
            i = batch * self.batch_size
            yield self.dataset.batch(order[i:i + self.batch_size])
