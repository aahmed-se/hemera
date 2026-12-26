"""Update-based learning rates and exact, update-boundary decoder resume."""
from dataclasses import asdict, dataclass
from itertools import islice
import json
import math
import random

from . import _native
from ._files import mapped_file, unique_keys
from .checkpoint import _optimizer_record, _restore_optimizer, _names
from .amp import GradScaler
from .dtypes import DType, float16, float32
from .nn import CausalLM
from .optim import clip_grad_norm_
from .planning import Hardware, TrainingPlan, plan
from .safetensors import save_safetensors, _index
from .streaming import StreamingDataset
from .tensor import Tensor, _mixed, _rng, _leaf, _shape, from_buffer
from .tokens import TokenDataset


@dataclass(frozen=True, slots=True)
class LRSchedule:
    """Zero-based update schedule. Warmup reaches peak on its final update."""
    peak: float
    total_steps: int
    warmup_steps: int = 0
    minimum: float = 0.0
    decay: str = "cosine"

    def __post_init__(self):
        if (type(self.total_steps) is not int or type(self.warmup_steps) is not int or
                not 0 <= self.warmup_steps < self.total_steps or
                self.decay not in ("constant", "linear", "cosine") or
                not 0 <= self.minimum <= self.peak <= 3.40282346e38):
            raise ValueError("Invalid learning-rate schedule")

    def __call__(self, step: int) -> float:
        if type(step) is not int or step < 0:
            raise ValueError("Expected a nonnegative step")
        if step < self.warmup_steps:
            return self.peak * (step + 1) / self.warmup_steps
        if self.decay == "constant":
            return self.peak
        first = max(0, self.warmup_steps - 1)
        progress = min(1.0, (step - first) / max(1, self.total_steps - 1 - first))
        factor = 1 - progress if self.decay == "linear" else (1 + math.cos(math.pi * progress)) / 2
        return self.minimum + (self.peak - self.minimum) * factor


class Trainer:
    """Train a causal LM on an indexed or replayable stream. One step is one optimizer update."""

    def __init__(self, model: CausalLM, optimizer, data: TokenDataset | StreamingDataset, *,
                 accumulation_steps: int = 1, schedule: LRSchedule | None = None,
                 max_grad_norm: float | None = 1.0, precision: DType | str | None = None,
                 scaler: GradScaler | None = None):
        if type(accumulation_steps) is not int or accumulation_steps < 1:
            raise ValueError("Expected a positive microbatch count")
        if max_grad_norm is not None and not 0 <= max_grad_norm <= 3.40282346e38:
            raise ValueError("Invalid gradient clip limit")
        if data.shape[1] > model.config.context_length:
            raise ValueError("Dataset exceeds the model context length")
        vocab = data.vocab_size if isinstance(data, TokenDataset) else data.tokenizer.vocab_size
        if vocab > model.config.vocab_size:
            raise ValueError("Dataset vocabulary exceeds the embedding table")
        _shape((*data.shape, max(model.config.vocab_size, model.config.hidden, model.config.width)))
        _names(model, optimizer)
        self.precision = DType(precision if precision is not None else _mixed.get() or float32)
        if not self.precision.is_floating_point or any(p.dtype != float32 for p in model.parameters()):
            raise ValueError("Training requires FP32 master weights and a floating-point precision")
        if scaler is not None and (not isinstance(scaler, GradScaler) or self.precision != float16):
            raise ValueError("A custom GradScaler requires float16 training")
        self.scaler = (scaler or GradScaler()) if self.precision == float16 else None
        self.model, self.optimizer, self.data = model, optimizer, data
        self.schedule, self.accumulation_steps = schedule, accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.step = self.epoch = self.batch = self.tokens = 0

    def memory_plan(self, *, device: Hardware | str | None = None) -> TrainingPlan:
        """Estimate a full update without consuming batches or touching optimizer state."""
        batch, steps = self.data.shape
        return plan(self.model, optimizer=self.optimizer, device=device, batch_size=batch,
                    sequence_length=steps, accumulation_steps=self.accumulation_steps, precision=self.precision)

    def _options(self):
        options: dict[str, object] = dict(config=self.model.config.to_dict(), schedule=asdict(self.schedule) if self.schedule else None,
                    accumulation_steps=self.accumulation_steps, max_grad_norm=self.max_grad_norm,
                    dataset=self.data.signature())
        if self.precision != float32:
            options["precision"] = str(self.precision)
        return options

    def _update(self, group, counts, total):
        # On overflow replay the exact microbatches, including dropout seeds.
        # The dataset cursor and learning-rate schedule advance only on success.
        scaler = self.scaler
        saved_rng = _rng.getstate() if scaler is not None else None
        while True:
            self.model.zero_grad()
            value = 0.0
            with _mixed.set(self.precision if self.precision != float32 else False):
                for (inputs, targets), count in zip(group, counts, strict=True):
                    if count:
                        loss = self.model.loss(inputs, targets)
                        fraction = count / total
                        measured = (scaler.backward(loss, weight=fraction) if scaler is not None else
                                    loss.backward_and_item(scale=fraction))
                        value += measured * count
            if not math.isfinite(value):
                self.model.zero_grad()
                if saved_rng is not None:
                    _rng.setstate(saved_rng)
                raise FloatingPointError("Nonfinite forward loss")
            if scaler is None:
                if self.max_grad_norm is not None:
                    clip_grad_norm_(self.optimizer.params, self.max_grad_norm)
                elif self.precision != float32:
                    # Validate every gradient without clipping when the user disabled it.
                    for param in self.optimizer.params:
                        if param._node.grad is not None:
                            _native.norm2(param._node.grad)
                self.optimizer.step()
                return value / total
            attempted = scaler.scale
            if scaler.step(self.optimizer, max_grad_norm=self.max_grad_norm):
                return value / total
            self.model.zero_grad()
            if saved_rng is not None:
                _rng.setstate(saved_rng)
            if attempted == 1.:
                raise FloatingPointError("Nonfinite FP16 gradients at unit scale")

    def train(self, steps: int) -> list[float]:
        if type(steps) is not int or steps < 0:
            raise ValueError("Expected a nonnegative step count")
        if not steps:
            return []
        self.model.train()
        losses = []
        iterator = self.data.iter_from(self.epoch, self.batch)
        while len(losses) < steps:
            group = list(islice(iterator, self.accumulation_steps))
            if not group:
                if self.batch == 0:
                    raise ValueError("Dataset has no trainable batches")
                self.epoch += 1
                self.batch = 0
                iterator = self.data.iter_from(self.epoch)
                continue
            counts = [y.numel() - y._packed().count(-100) for _, y in group]
            total = sum(counts)
            if not total:
                raise ValueError("No valid targets")
            if self.schedule is not None:
                self.optimizer.lr = self.schedule(self.step)
            value = self._update(group, counts, total)
            self.step += 1
            self.tokens += total
            self.batch += len(group)
            losses.append(value)
        return losses

    def save(self, path):
        """Atomically save weights, binary optimizer slots, cursor and Hemera RNG state."""
        tensors: dict[str, Tensor] = {str(k): p for k, p in self.model.named_parameters()}

        def store(values):
            name = f"__optimizer__.{len(tensors)}"
            tensors[name] = _leaf((len(values),), values)
            return name

        state: dict[str, object] = dict(version=1, options=self._options(), step=self.step, epoch=self.epoch,
                     batch=self.batch, tokens=self.tokens, rng=_rng.getstate(),
                     optimizer=_optimizer_record(self.model, self.optimizer, store=store))
        if self.scaler is not None:
            state["scaler"] = self.scaler.state_dict()
        save_safetensors(tensors, path, metadata={"hemera.trainer": json.dumps(state, allow_nan=False)})

    def load(self, path):
        """Validate into temporary state before installing a snapshot."""
        view = memoryview(mapped_file(path))
        entries, metadata = _index(view)
        state = json.loads(metadata.get("hemera.trainer", "{}"), object_pairs_hook=unique_keys)
        if (not isinstance(state, dict) or state.get("version") != 1 or state.get("options") != self._options()):
            raise ValueError("Incompatible trainer, schedule or dataset")
        if ("scaler" in state) != (self.scaler is not None):
            raise ValueError("Incompatible loss scaler state")
        restored_scale = GradScaler.from_state_dict(state["scaler"]) if self.scaler is not None else None
        cursor = [state.get(k, -1) for k in ("step", "epoch", "batch", "tokens")]
        if any(type(v) is not int or v < 0 for v in cursor):
            raise ValueError("Invalid training cursor")
        if isinstance(self.data, TokenDataset) and cursor[2] > len(self.data):
            raise ValueError("Training cursor exceeds dataset")
        try:
            version, values, cached = state["rng"]
            rng = random.Random()
            rng.setstate((version, tuple(values), cached))
            if cached is not None and (type(cached) not in (int, float) or not math.isfinite(cached)):
                raise ValueError("Invalid RNG cache")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid trainer RNG state") from exc

        def read(name, shape, dtype):
            if not isinstance(name, str) or name not in entries:
                raise ValueError("Missing or duplicate checkpoint tensor")
            dims, kind, start, stop = entries.pop(name)
            if shape != dims or kind != dtype:
                raise ValueError(f"Wrong shape or dtype for {name}")
            tensor = from_buffer(view[start:stop], shape=shape, dtype=dtype, copy=False)
            if dtype.is_floating_point and not all(map(math.isfinite, tensor._read())):
                raise ValueError(f"Non-finite checkpoint values for {name}")
            return tensor

        weights = {name: read(name, p.shape, p.dtype) for name, p in self.model.named_parameters()}

        def slot(key, size):
            return read(key, (size,), float32)._packed()

        fresh = _restore_optimizer(state.get("optimizer"), self.model, self.optimizer, read=slot)
        if entries:
            raise ValueError("Unexpected checkpoint tensors")
        self.model.load_state_dict(weights)
        self.optimizer.__dict__.update(vars(fresh))
        if self.scaler is not None and restored_scale is not None:
            self.scaler.load_state_dict(restored_scale.state_dict())
        _rng.setstate(rng.getstate())
        self.step, self.epoch, self.batch, self.tokens = cursor
