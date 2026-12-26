"""Indexed training with one commit point per resident optimizer update."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from . import optim, profiler
from ._activation import _force_fp32
from ._resident_group import ResidentGroup
from .distributed import ProcessGroup
from ._sharded_checkpoint import _manifest, load_sharded_checkpoint, save_sharded_checkpoint
from .resident import ResidentLM
from .sharded import _MultiStreamLM
from .tensor import _rng, autocast, no_grad
from .tokens import TokenDataset
from .trainer import LRSchedule


def _digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


class ResidentTrainer:
    """Own the indexed data cursor. The caller owns the model and streams.

    With a process group, accumulation counts global microbatches. All replicas
    supply the same unpartitioned dataset and enter update, save and load together.
    """

    def __init__(
        self,
        model: ResidentLM,
        optimizer,
        data: TokenDataset,
        *,
        schedule: LRSchedule,
        tokenizer_sha256: str,
        accumulation_steps: int = 1,
        pipeline: bool = False,
        max_grad_norm: float = 1.0,
        precision: str = "float32",
        recipe: dict | None = None,
        window_size: int | None = None,
        group: ProcessGroup | None = None,
    ):
        if not isinstance(model, ResidentLM) or not isinstance(data, TokenDataset) or not len(data):
            raise ValueError("Expected a resident decoder and nonempty indexed dataset")
        if not isinstance(optimizer, optim.AdamW) or set(optimizer.params) != set(model.parameters()):
            raise ValueError("Expected AdamW for this decoder")
        if data.vocab_size != model.config.vocab_size or data.shape[1] > model.config.context_length:
            raise ValueError("Dataset vocabulary or length does not match the decoder")
        if data.world_size != 1 or not isinstance(schedule, LRSchedule):
            raise ValueError("Expected an unpartitioned dataset and learning-rate schedule")
        if type(accumulation_steps) is not int or accumulation_steps < 1:
            raise ValueError("Expected positive accumulation")
        if type(pipeline) is not bool or (
            pipeline and (not isinstance(model, _MultiStreamLM) or len(model._stage_groups) < 2 or accumulation_steps < 2)
        ):
            raise ValueError("Pipeline training requires a sharded model and at least two microbatches")
        if precision not in ("float32", "float16", "bfloat16") or not 0 < max_grad_norm <= 3.40282346e38:
            raise ValueError("Invalid precision or gradient limit")
        if (
            not isinstance(tokenizer_sha256, str)
            or len(tokenizer_sha256) != 64
            or len(bytes.fromhex(tokenizer_sha256)) != 32
        ):
            raise ValueError("Expected the tokenizer SHA-256 fingerprint")
        if window_size is not None and (not pipeline or type(window_size) is not int or window_size < 2):
            raise ValueError("Window size requires a pipeline and must be at least two")
        self.window_size = window_size
        if optimizer.moments:
            raise ValueError("Use a fresh optimizer and call load() to continue training")
        self.model, self.optimizer, self.data = model, optimizer, data
        self.pipeline, self.accumulation_steps = pipeline, accumulation_steps
        self.max_grad_norm, self.schedule, self.precision = max_grad_norm, schedule, precision
        self.step_index = self.tokens = 0
        self.order_hash = hashlib.sha256(b"").hexdigest()
        self.streams = model.streams if isinstance(model, _MultiStreamLM) else (model.stream,)
        self._options = dict(
            format="hemera.indexed.v1",
            dataset=data.signature(),
            tokenizer=tokenizer_sha256,
            schedule=asdict(schedule),
            accumulation=accumulation_steps,
            precision=precision,
            clip=max_grad_norm,
            recipe=recipe or {},
        )
        # Keep legacy FP32 checkpoints readable without changing their digest.
        if model.activation_dtype != "float32":
            self._options["activation_dtype"] = str(model.activation_dtype)
        self._options = json.loads(json.dumps(self._options, allow_nan=False))
        self._replicas = ResidentGroup(self, group) if group is not None else None
        self.group = group

    @property
    def cursor(self):
        return divmod(self.step_index * self.accumulation_steps, len(self.data))

    def _window(self):
        epoch, index = self.cursor
        rows = []
        digest = hashlib.sha256(bytes.fromhex(self.order_hash))
        # The cursor and sample digest describe a global window. Stage only
        # this replica's microbatches, even when the window wraps an epoch.
        ordinal = 0
        while ordinal < self.accumulation_steps:
            for x, y in self.data.iter_from(epoch, index):
                count = y.numel() - y._packed().count(-100)
                if not count:
                    raise ValueError("Empty training microbatch")
                digest.update(x._packed())
                digest.update(y._packed())
                if self.group is None or ordinal % self.group.world_size == self.group.rank:
                    rows.append((self.model.input_stream.tokens(x), self.model.output_stream.tokens(y), count))
                ordinal += 1
                if ordinal == self.accumulation_steps:
                    break
            epoch, index = epoch + 1, 0
        return rows, digest.hexdigest()

    def _backward(self, rows, total):
        if self.pipeline:
            assert isinstance(self.model, _MultiStreamLM)
            result = self.model.pipeline_backward([(x, y) for x, y, _ in rows], window_size=self.window_size)
            return result.loss.cpu().item(), result.summary()
        losses = []
        for x, y, count in rows:
            loss = self.model.loss(x, y)
            weighted = loss if count == total else loss * (count / total)
            weighted.backward()
            losses.append(weighted.cpu_async())
            del weighted, loss
        return math.fsum(event.wait().item() for event in losses), None

    def update(self, *, max_retries: int = 0) -> dict:
        """Replay a nonfinite attempt on the same inputs, or raise without consuming it."""
        if type(max_retries) is not int or max_retries < 0 or self.step_index >= self.schedule.total_steps:
            raise ValueError("Invalid retry limit or exhausted learning-rate schedule")
        started = perf_counter()
        rows, digest = self._window()
        local = sum(count for _, _, count in rows)
        lr = self.schedule(self.step_index)
        state = _rng.getstate()
        for attempt in range(max_retries + 1):
            self.optimizer.zero_grad()
            fallback = attempt > 0 and (
                self.precision != "float32" or self.model.activation_dtype != "float32"
            )
            precision = "float32" if fallback else self.precision
            storage = "float32" if fallback else str(self.model.activation_dtype)
            before = self._traffic()
            try:
                try:
                    with _force_fp32.set(fallback), autocast(
                        precision if precision != "float32" else "float16",
                        enabled=precision != "float32",
                    ):
                        loss, pipeline = self._backward(rows, local)
                except FloatingPointError:
                    if self._replicas is None:
                        raise
                    loss, pipeline = math.nan, None
                total, communication = local, None
                if self._replicas is not None:
                    loss, total, communication = self._replicas.reduce(
                        loss, local, self.step_index, digest, attempt, max_retries
                    )
                if not math.isfinite(loss):
                    raise FloatingPointError("Nonfinite resident loss")
                with profiler.record_function("global gradient norm", category="training"):
                    norm = optim.clip_grad_norm_(self.optimizer.params, self.max_grad_norm)
                if self.group is not None:
                    self.group.barrier(tag="resident optimizer ready", layout=[self.step_index, lr, norm])
            except FloatingPointError:
                self.optimizer.zero_grad()
                _rng.setstate(state)
                if attempt == max_retries:
                    raise
                continue
            previous_lr = self.optimizer.lr
            self.optimizer.lr = lr
            try:
                self.optimizer.step()
            except BaseException:
                self.optimizer.lr = previous_lr
                raise
            for stream in self.streams:
                stream.synchronize()
            if self.group is not None:
                self.group.barrier(tag="resident optimizer complete", layout=[self.step_index, digest, total])
            self.step_index += 1
            self.tokens += total
            self.order_hash = digest
            return dict(
                step=self.step_index,
                loss=loss,
                lr=lr,
                valid_tokens=total,
                tokens=self.tokens,
                gradient_norm=norm,
                retries=attempt,
                fp32_retry=fallback,
                precision=precision,
                activation_dtype=storage,
                stage_bytes=self._traffic() - before,
                next_batch=list(self.cursor),
                order_hash=digest,
                seconds=perf_counter() - started,
                pipeline=pipeline,
                **({"data_parallel": communication} if communication is not None else {}),
                peak_live_bytes=max(s.stats.peak_live_bytes for s in self.streams),
            )
        raise RuntimeError("No training attempt")

    def _traffic(self) -> int:
        if isinstance(self.model, _MultiStreamLM):
            return self.model.forward_bytes + self.model.backward_bytes
        return 0

    def _metadata(self, step, tokens, order_hash):
        progress = dict(
            step=step,
            next_batch=list(divmod(step * self.accumulation_steps, len(self.data))),
            tokens=tokens,
            order_hash=order_hash,
        )
        return dict(options=self._options, progress=progress, checksum=_digest([self._options, progress]))

    def save(self, path):
        if self._replicas is not None:
            self._replicas.verify(self, "resident checkpoint consensus")
        if self.group is None or self.group.rank == 0:
            self._save(path)
        if self.group is not None:
            self.group.barrier(tag="resident checkpoint published", layout=self.step_index)

    def _save(self, path):
        save_sharded_checkpoint(
            path,
            self.model,
            self.optimizer,
            epoch=self.step_index,
            metadata=self._metadata(self.step_index, self.tokens, self.order_hash),
        )

    def load(self, path):
        record = _manifest(Path(path) / "index.json")
        step = record.get("epoch")
        metadata = record.get("metadata")
        progress = metadata.get("progress") if isinstance(metadata, dict) else None
        if (
            type(step) is not int
            or not 0 <= step <= self.schedule.total_steps
            or not isinstance(progress, dict)
        ):
            raise ValueError("Invalid resident training progress")
        tokens, order_hash = progress.get("tokens"), progress.get("order_hash")
        if (
            type(tokens) is not int
            or not step * self.accumulation_steps
            <= tokens
            <= step * self.accumulation_steps * math.prod(self.data.shape)
            or not isinstance(order_hash, str)
            or len(order_hash) != 64
            or len(bytes.fromhex(order_hash)) != 32
        ):
            raise ValueError("Invalid token count or order fingerprint")
        expected = self._metadata(step, tokens, order_hash)
        if metadata != expected:
            raise ValueError("Training recipe, tokenizer, dataset or cursor changed")
        stored = record.get("optimizer")
        if (
            not isinstance(stored, dict)
            or stored.get("kind") != "AdamW"
            or not isinstance(stored.get("slots"), list)
        ):
            raise ValueError("Expected an indexed AdamW snapshot")
        for slot in stored["slots"]:
            if step == 0 and slot is None:
                continue
            if not isinstance(slot, list) or len(slot) != 3 or slot[2] != step:
                raise ValueError("Inconsistent AdamW update count")
        if self.group is not None:
            self.group.barrier(tag="resident checkpoint index", layout=_digest(record))
        load_sharded_checkpoint(path, self.model, self.optimizer, expected_metadata=expected)
        self.step_index, self.tokens, self.order_hash = step, tokens, order_hash
        if self._replicas is not None:
            self._replicas.verify(self, "resident checkpoint loaded")
        return step

    def evaluate(self, data: TokenDataset, batches: int | None = None):
        if data.vocab_size != self.model.config.vocab_size or (
            batches is not None and (type(batches) is not int or batches < 1)
        ):
            raise ValueError("Invalid validation vocabulary or batch limit")
        total = 0
        losses = []
        with no_grad():
            for i, (x, y) in enumerate(data.iter_from(0)):
                if batches is not None and i >= batches:
                    break
                count = y.numel() - y._packed().count(-100)
                value = self.model.loss(self.model.input_stream.tokens(x), self.model.output_stream.tokens(y))
                losses.append(value.cpu().item() * count)
                total += count
        if not total or not math.isfinite(math.fsum(losses)):
            raise ValueError("Missing or nonfinite validation result")
        return dict(loss=math.fsum(losses) / total, tokens=total)
