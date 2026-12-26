"""Scalar loss functions and their Module interfaces."""
from ..shapes import ShapeError
from ..tensor import Tensor, _op, _CE, _BCE, tensor, _as_tensor, _TOKEN_LOSS
from .modules import Module


def mse_loss(prediction, target):
    from ..streams import StreamTensor
    if isinstance(prediction, StreamTensor):
        if not isinstance(target, StreamTensor) or prediction.shape != target.shape:
            raise ShapeError("Stream MSE requires a matching stream target")
        return (prediction - target).square().mean()
    target = target if isinstance(target, Tensor) else tensor(target)
    if prediction.shape != target.shape:
        raise ShapeError(f"MSE target expected {prediction.shape}, got {target.shape}. "
                         "Reshape explicitly to avoid accidental broadcasting")
    return (prediction - target).square().mean()


def cross_entropy(logits, target):
    """Mean cross entropy for [batch, classes] and class IDs or dense targets."""
    if logits.ndim != 2:
        raise ValueError("Expected a [batch, classes] matrix")
    batch, classes = logits.shape
    from ..streams import StreamTensor
    if isinstance(logits, StreamTensor):
        if not isinstance(target, StreamTensor) or target.shape != logits.shape:
            raise ShapeError("Stream cross entropy requires dense [batch, classes] stream targets")
        return (logits.log_softmax() * target).sum() * (-1.0 / batch)
    target = target if isinstance(target, Tensor) else tensor(target)
    if target.shape == (batch,):
        if target.requires_grad:
            raise ValueError("Class indices cannot require gradients")
        rows = []
        for label in target._read():
            if not 0 <= label < classes or int(label) != label:
                raise ValueError("Class index outside the output range")
            row = [0.0] * classes
            row[int(label)] = 1.0
            rows.append(row)
        target = tensor(rows)
    if target.shape != logits.shape:
        raise ValueError("Targets must be [batch] class IDs or [batch, classes] probabilities")
    return _op(_CE, (), logits, target)


class MSELoss(Module):
    def forward(self, prediction, target):
        return mse_loss(prediction, target)


class CrossEntropyLoss(Module):
    def forward(self, logits, target):
        return cross_entropy(logits, target)


def binary_cross_entropy_with_logits(logits, target):
    """Mean binary cross entropy, evaluated stably from raw logits."""
    if not isinstance(target, Tensor):
        target = tensor(target)
    if logits.shape != target.shape:
        raise ValueError("Binary targets and logits must have the same shape")
    return _op(_BCE, (), logits, target)


class BCEWithLogitsLoss(Module):
    def forward(self, logits, target):
        return binary_cross_entropy_with_logits(logits, target)


def token_cross_entropy(logits, targets):
    """Mean cross entropy over valid tokens on the last axis. -100 skips a position."""
    from ..streams import StreamTensor
    if isinstance(logits, StreamTensor):
        from .._reverse import token_loss
        if not isinstance(targets, StreamTensor) or logits.ndim < 2 or targets.shape != logits.shape[:-1]:
            raise ShapeError(f"Expected stream targets matching the leading axes of {logits.shape}")
        return token_loss(logits, targets)
    targets = _as_tensor(targets)
    if targets.requires_grad or logits.ndim < 2 or targets.shape != logits.shape[:-1]:
        raise ShapeError(f"Expected discrete target IDs with shape {logits.shape[:-1]}, got {targets.shape}")
    return _op(_TOKEN_LOSS, (), logits, targets)
