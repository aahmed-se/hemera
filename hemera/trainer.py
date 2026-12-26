"""Update-based learning rates and exact, update-boundary decoder resume."""
from dataclasses import asdict, dataclass
from itertools import islice
import hashlib
import json
import math
import random

from . import _native, profiler
from ._files import mapped_file, unique_keys
from .checkpoint import _optimizer_record, _restore_optimizer, _names
from .amp import GradScaler
from .dtypes import DType, float16, float32
from .distributed import ProcessGroup, ShardedOptimizer, _configuration, _rank_plan
from .nn import AdapterLM, CausalLM, HybridLM
from .optim import clip_grad_norm_
from .planning import Hardware, TrainingPlan, plan
from .safetensors import save_safetensors, _index
from .streaming import StreamingDataset
from .tensor import Tensor, _mixed, _rng, _leaf, _shape, from_buffer, get_backend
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

    def __init__(self, model: CausalLM | HybridLM, optimizer, data: TokenDataset | StreamingDataset, *,
                 accumulation_steps: int = 1, schedule: LRSchedule | None = None,
                 max_grad_norm: float | None = 1.0, precision: DType | str | None = None,
                 scaler: GradScaler | None = None, group: ProcessGroup | None = None,
                 shard_optimizer: bool = False):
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
        if type(shard_optimizer) is not bool or (shard_optimizer and group is None):
            raise ValueError("Optimizer sharding requires a process group")
        self.group = group
        self.shards = None
        if group is not None:
            if not isinstance(group, ProcessGroup) or (data.rank, data.world_size) != (group.rank, group.world_size):
                raise ValueError("Dataset rank and world size must match the process group")
            if shard_optimizer:
                self.shards = ShardedOptimizer(model, optimizer, group)
            options = self._options(shared=True)
            init = (_configuration(model, optimizer) if self.shards else
                    _optimizer_record(model, optimizer, store=lambda slot: hashlib.sha256(slot).hexdigest()))
            backends = group.all_gather(get_backend(), tag="trainer setup",
                                        layout=[options, init, self.scaler.state_dict() if self.scaler else None])
            self._mixed_backends = len(set(backends)) > 1
            group.broadcast_parameters(model)

    def memory_plan(self, *, device: Hardware | str | None = None) -> TrainingPlan:
        """Estimate a full update without consuming batches or touching optimizer state."""
        if isinstance(self.model, HybridLM):
            raise ValueError("The dense memory planner does not estimate hybrid state or scan scratch")
        batch, steps = self.data.shape
        estimate = plan(self.model, optimizer=self.optimizer, device=device, batch_size=batch,
                        sequence_length=steps, accumulation_steps=self.accumulation_steps, precision=self.precision)
        if self.group is None:
            return estimate
        biggest = max(p.nbytes for p in self.model.parameters())
        return _rank_plan(estimate, self.group.rank, self.group.world_size, biggest,
                          self.shards.state_bytes_by_rank if self.shards else ())

    def _options(self, *, shared=False):
        dataset = self.data.signature()
        if shared:
            dataset.pop("rank")
        options: dict[str, object] = dict(config=self.model.config.to_dict(), schedule=asdict(self.schedule) if self.schedule else None,
                    accumulation_steps=self.accumulation_steps, max_grad_norm=self.max_grad_norm,
                    dataset=dataset)
        if isinstance(self.model, AdapterLM):
            options["adapter"] = self.model.adapter_metadata()
        if self.precision != float32:
            options["precision"] = str(self.precision)
        if self.group is not None:
            options["sharded"] = self.shards is not None
            if self.shards:
                options["owners"] = {name: rank for name, _, rank in self.shards.assignments}
        return options

    def _update(self, group, counts, total):
        # On overflow replay the exact microbatches, including dropout seeds.
        # The dataset cursor and learning-rate schedule advance only on success.
        scaler = self.scaler
        stepper = self.shards or self.optimizer
        saved_rng = _rng.getstate() if scaler is not None else None
        while True:
            self.model.zero_grad()
            value = 0.0
            with _mixed.set(self.precision if self.precision != float32 else False):
                for (inputs, targets), count in zip(group, counts, strict=True):
                    if count:
                        with profiler.record_function("microbatch", category="compute"):
                            loss = self.model.loss(inputs, targets)
                            fraction = count / total
                            measured = (scaler.backward(loss, weight=fraction) if scaler is not None else
                                        loss.backward_and_item(scale=fraction))
                            value += measured * count
            overflow = False
            return_loss = value / total if total else 0.
            if self.group is not None:
                # Check before reducing. A bad local gradient must not poison the collective.
                try:
                    for p in self.model.parameters():
                        if p._node.grad is not None:
                            _native.norm2(p._node.grad)
                except ValueError:
                    overflow = True
                reports = self.group.all_gather([value if math.isfinite(value) else None, total, overflow],
                                                tag="update", layout=[self.step, scaler.scale if scaler else None])
                overflow = any(r[2] for r in reports)
                if any(r[0] is None for r in reports):
                    value = math.nan
                elif not overflow:
                    self.group.average_gradients(self.model, weight=total, allow_unused=True)
                    return_loss = math.fsum(r[0] for r in reports) / sum(r[1] for r in reports)
            if not math.isfinite(value) or (overflow and scaler is None):
                self.model.zero_grad()
                if saved_rng is not None:
                    _rng.setstate(saved_rng)
                raise FloatingPointError("Nonfinite forward loss" if not math.isfinite(value)
                                         else "Nonfinite distributed gradients")
            if scaler is None:
                if self.max_grad_norm is not None:
                    with profiler.record_function("clip gradients", category="optimizer"):
                        clip_grad_norm_(self.optimizer.params, self.max_grad_norm)
                elif self.precision != float32:
                    # Validate every gradient without clipping when the user disabled it.
                    for param in self.optimizer.params:
                        if param._node.grad is not None:
                            _native.norm2(param._node.grad)
                self._step(stepper, None)
                return return_loss
            attempted = scaler.scale
            if overflow:
                scaler._overflow(stepper)
            elif self._step(stepper, scaler):
                return return_loss
            self.model.zero_grad()
            if saved_rng is not None:
                _rng.setstate(saved_rng)
            if attempted == 1.:
                raise FloatingPointError("Nonfinite FP16 gradients at unit scale")

    @profiler._trace("step", "optimizer")
    def _step(self, stepper, scaler):
        from contextlib import nullcontext
        from .tensor import backend
        # Replicas on different backends must perform identical Muon matrix arithmetic.
        common = self.group is not None and self.shards is None and self._mixed_backends
        with backend("reference") if common else nullcontext():
            if scaler is not None:
                return scaler.step(stepper, max_grad_norm=self.max_grad_norm)
            stepper.step()
            return True

    def train(self, steps: int) -> list[float]:
        if type(steps) is not int or steps < 0:
            raise ValueError("Expected a nonnegative step count")
        if self.group is not None:
            self.group.barrier(tag="train", layout=[steps, self.step, self.epoch, self.batch, self.tokens,
                                                     _configuration(self.model, self.optimizer)])
        if not steps:
            return []
        self.model.train()
        losses = []
        # The global final batch may have no rows on this rank.
        cursor = min(self.batch, len(self.data)) if isinstance(self.data, TokenDataset) else self.batch
        iterator = self.data.iter_from(self.epoch, cursor)
        while len(losses) < steps:
            with profiler._update(self) as info:
                with profiler.record_function("next batch", category="data"):
                    group = list(islice(iterator, self.accumulation_steps))
                    counts = [y.numel() - y._packed().count(-100) for _, y in group]
                    total = sum(counts)
                batches, targets = len(group), total
                if self.group is not None:
                    local = self.group.all_gather([batches, targets], tag="batches", layout=[self.epoch, self.batch])
                    batches = max(n for n, _ in local)
                    targets = sum(n for _, n in local)
                if not batches:
                    if self.batch == 0:
                        raise ValueError("Dataset has no trainable batches")
                    self.epoch += 1
                    self.batch = 0
                    iterator = self.data.iter_from(self.epoch)
                    continue
                if not targets:
                    raise ValueError("No valid targets")
                if self.schedule is not None:
                    self.optimizer.lr = self.schedule(self.step)
                value = self._update(group, counts, total)
                self.step += 1
                self.tokens += targets
                self.batch += batches
                losses.append(value)
                if info is not None:
                    info.update(tokens=targets, local_tokens=total, loss=value, lr=self.optimizer.lr,
                                microbatches=len(group))
                    if self.scaler:
                        info.update(loss_scale=self.scaler.scale, overflows=self.scaler.overflows)
        return losses

    @profiler._trace("save", "checkpoint")
    def save(self, path):
        """Save a single file or collectively publish a directory of rank-local snapshots."""
        if self.group is not None:
            from . import _distributed_checkpoint
            return _distributed_checkpoint.save(self, path)
        self._write_snapshot(path, weights=True)

    def _write_snapshot(self, path, *, weights):
        tensors: dict[str, Tensor] = dict(self.model.named_parameters()) if weights else {}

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

    @profiler._trace("load", "checkpoint")
    def load(self, path):
        """Validate into temporary state before installing a snapshot."""
        if self.group is not None:
            from . import _distributed_checkpoint
            snapshot = _distributed_checkpoint.read(self, path)
        else:
            snapshot = self._read_snapshot(path, weights=True)
        weights, fresh, restored_scale, rng, cursor = snapshot
        if weights is not None:
            self.model.load_state_dict(weights)
        if self.group is not None:
            self.group.broadcast_parameters(self.model)
        self.optimizer.__dict__.update(vars(fresh))
        if self.scaler is not None and restored_scale is not None:
            self.scaler.load_state_dict(restored_scale.state_dict())
        _rng.setstate(rng.getstate())
        self.step, self.epoch, self.batch, self.tokens = cursor

    def _read_snapshot(self, path, *, weights, checksum=None):
        view = memoryview(mapped_file(path))
        if checksum is not None and hashlib.sha256(view).hexdigest() != checksum:
            raise ValueError("Checkpoint checksum mismatch")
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
        if isinstance(self.data, TokenDataset):
            limit = len(self.data)
            if self.group is not None and not self.data.drop_last:
                width = self.data.shape[0] * self.group.world_size
                limit = (self.data.windows + width - 1) // width
            if cursor[2] > limit:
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

        tensors = {name: read(name, p.shape, p.dtype) for name, p in self.model.named_parameters()} if weights else None

        def slot(key, size):
            return read(key, (size,), float32)._packed()

        fresh = _restore_optimizer(state.get("optimizer"), self.model, self.optimizer, read=slot)
        if entries:
            raise ValueError("Unexpected checkpoint tensors")
        if self.shards is not None:
            self.shards._validate_local(fresh)
        return tensors, fresh, restored_scale, rng, cursor
