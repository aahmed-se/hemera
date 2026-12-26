"""Preflight one decoder training update without constructing a graph or allocating tensors."""
from dataclasses import dataclass
import json
from pathlib import Path

from . import _native
from ._files import unique_keys
from .dtypes import DType, float32, float16, bfloat16
from .devices import Device, _WEBGPU
from .nn.decoder import CausalLM, DecoderConfig, _stock
from .nn.modules import Linear
from .optim import Adam, AdamW, Muon, MuonWithAdamW, SGD
from .tensor import _LIMIT, _mixed, get_backend

_CPU = ("reference", "parallel", "accelerate")
_GPU = ("metal", *_WEBGPU)


def _positive(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class Hardware:
    """Declared usable byte budgets for one worker. None leaves a limit unchecked."""
    device: str = "reference"
    host_bytes: int | None = None
    device_bytes: int | None = None
    max_buffer_bytes: int | None = None
    unified: bool | None = None
    host_reserve_bytes: int = 0

    def __post_init__(self):
        if self.device == "cpu":
            object.__setattr__(self, "device", "reference")
        elif self.device not in _CPU + _GPU:
            object.__setattr__(self, "device", Device(self.device))
        for name in ("host_bytes", "device_bytes", "max_buffer_bytes"):
            if (limit := getattr(self, name)) is not None:
                _positive(name, limit)
        if type(self.host_reserve_bytes) is not int or self.host_reserve_bytes < 0:
            raise ValueError("host_reserve_bytes must be a nonnegative integer")
        if self.host_reserve_bytes and self.host_bytes is None:
            raise ValueError("A host reserve requires a host budget")
        if self.unified is None:
            object.__setattr__(self, "unified", self.device == "metal")
        if type(self.unified) is not bool:
            raise TypeError("unified must be a bool")
        if self.device in _CPU and (self.unified or self.device_bytes or self.max_buffer_bytes):
            raise ValueError("CPU backends only use a host budget")

    @classmethod
    def from_json(cls, path):
        """Load a hardware description. Extra fields and duplicate keys are errors."""
        spec = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        if not isinstance(spec, dict) or "device" not in spec:
            raise ValueError("Expected a hardware object with a device")
        return cls(**spec)


@dataclass(frozen=True, slots=True)
class TrainingPlan:
    """Estimated bytes for one full update using Trainer's synchronous execution path."""
    hardware: Hardware
    precision: DType
    batch_size: int
    sequence_length: int
    accumulation_steps: int
    checkpoint_blocks: bool
    parameter_bytes: int
    optimizer_bytes: int
    batch_bytes: int
    auxiliary_bytes: int
    tape_input_bytes: int
    activation_bytes: int
    replay_bytes: int
    logits_bytes: int
    scratch_bytes: int
    resident_bytes: int
    device_workspace_bytes: int
    largest_buffer_bytes: int
    upload_bytes: int
    readback_bytes: int
    attention_score_bytes: int
    inactive_expert_bytes: int = 0

    @property
    def active_parameter_count(self):
        """Weights used per token, counting the entire vocabulary projection."""
        return (self.parameter_bytes - self.inactive_expert_bytes) // 4

    @property
    def parameter_count(self):
        return self.parameter_bytes // 4

    @property
    def gradient_bytes(self):
        return self.parameter_bytes

    @property
    def host_peak_bytes(self):
        # One microbatch runs at a time. Reserve packed inputs and gradients,
        # native leaves and their adjoints, plus logits and their derivative.
        return (self.parameter_bytes + self.gradient_bytes + self.optimizer_bytes + self.batch_bytes + self.auxiliary_bytes
                + 4 * self.tape_input_bytes + self.activation_bytes + self.replay_bytes
                + 2 * self.logits_bytes + self.scratch_bytes)

    @property
    def device_peak_bytes(self):
        return self.resident_bytes + self.device_workspace_bytes

    @property
    def required_host_bytes(self):
        return (self.host_peak_bytes + self.hardware.host_reserve_bytes
                + (self.device_peak_bytes if self.hardware.unified else 0))

    def _budgets(self):
        hw = self.hardware
        yield "Unified" if hw.unified else "Host", self.required_host_bytes, hw.host_bytes
        if hw.device not in _CPU:
            yield "Device", self.device_peak_bytes, hw.device_bytes
            yield "Largest GPU buffer", self.largest_buffer_bytes, hw.max_buffer_bytes

    def validate(self, *, require_available: bool = True) -> None:
        """Check budgets and local backend support. Disable discovery for remote plans."""
        if type(require_available) is not bool:
            raise TypeError("require_available must be a bool")
        for label, required, limit in self._budgets():
            if limit is not None and required > limit:
                gap = required - limit
                raise MemoryError(f"{label} needs {required:,} bytes, budget {limit:,} bytes, "
                                  f"short by {gap:,} byte{'s' if gap != 1 else ''}")
        if require_available and self.hardware.device not in ("reference", "parallel"):
            from .tensor import available_backends
            if self.hardware.device.partition(":")[0] not in available_backends():
                raise ValueError(f"Backend {self.hardware.device!r} unavailable on this machine")
            if ":" in self.hardware.device:
                Device(self.hardware.device).resolve()

    def memory_report(self) -> str:
        def mib(n):
            return f"{n / 2**20:,.3f} MiB"

        lines = [f"{self.parameter_count:,} parameters on {self.hardware.device} "
                 f"({self.precision} matmul inputs, checkpointing {'on' if self.checkpoint_blocks else 'off'})",
                 f"{self.batch_size} × {self.sequence_length} tokens × {self.accumulation_steps} microbatches",
                 f"Weights {mib(self.parameter_bytes)}, gradients {mib(self.gradient_bytes)}, "
                 f"optimizer {mib(self.optimizer_bytes)}",
                 f"Batches {mib(self.batch_bytes)}, masks and constants {mib(self.auxiliary_bytes)}, "
                 f"tape buffers {mib(4 * self.tape_input_bytes)}, "
                 f"scratch {mib(self.scratch_bytes)}",
                 f"Activations {mib(self.activation_bytes)}, replay {mib(self.replay_bytes)}, "
                 f"logits and adjoint {mib(2 * self.logits_bytes)}",
                 f"Peak attention score buffers {self.attention_score_bytes:,} bytes included in scratch",
                 f"Estimated host peak {mib(self.host_peak_bytes)} for tensor storage"]
        if self.hardware.host_reserve_bytes:
            lines.append(f"Additional host reserve {mib(self.hardware.host_reserve_bytes)}")
        if self.inactive_expert_bytes:
            lines.append(f"Active parameters per token {self.active_parameter_count:,} of {self.parameter_count:,}")
        if self.device_peak_bytes:
            lines += [f"Estimated device peak {mib(self.device_peak_bytes)} "
                      f"({mib(self.resident_bytes)} cached weights)",
                      f"Per update {mib(self.upload_bytes)} uploaded, {mib(self.readback_bytes)} read back"]
        for label, required, limit in self._budgets():
            if limit is not None:
                lines.append(f"{label} budget {mib(limit)}, {limit - required:+,} bytes remaining")
            elif label == "Unified":
                lines.append(f"Estimated unified peak {mib(required)}")
        lines.append("Allow extra memory for the runtime, allocator, data loading and checkpoints.")
        return "\n".join(lines)


def _model_config(model):
    if isinstance(model, DecoderConfig):
        return model
    if not isinstance(model, CausalLM):
        raise TypeError("Expected a DecoderConfig or built-in CausalLM")
    cfg = model.config
    params = model._stock_parameters()
    if not _stock(model, CausalLM) or "loss" in vars(model) or params is None:
        raise ValueError("Planning requires the built-in decoder")
    if not cfg.tie_embeddings:
        head = model.head
        if (head is None or not _stock(head, Linear) or head.bias is not None or
                head.weight.shape != (cfg.vocab_size, cfg.width)):
            raise ValueError("Unexpected decoder output projection")
        params.append(head.weight)
    elif model.head is not None:
        raise ValueError("Expected tied embeddings")
    if (len(set(params)) != len(params) or set(params) != set(model.parameters()) or
            any(p.dtype != float32 or not p.requires_grad or not p.is_leaf for p in params)):
        raise ValueError("Expected the standard trainable FP32 decoder parameters")
    return cfg


def _optimizer_bytes(model, optimizer, weights):
    if isinstance(optimizer, str):
        if optimizer == "muon":
            cfg = model if isinstance(model, DecoderConfig) else model.config
            hidden = sum(k * m * n for k, m, n in _hidden_projections(cfg))
            return 2 * weights - 4 * hidden
        if optimizer not in ("sgd", "adam", "adamw"):
            raise ValueError("Expected sgd, adam, adamw or muon")
        return 0 if optimizer == "sgd" else 2 * weights
    if type(optimizer) not in (SGD, Adam, AdamW, Muon, MuonWithAdamW) or not isinstance(model, CausalLM):
        raise TypeError("An optimizer instance requires its CausalLM")
    optimizer._validate()
    if not set(optimizer.params).issubset(model.parameters()):
        raise ValueError("Optimizer contains parameters outside the model")
    if isinstance(optimizer, MuonWithAdamW):
        return sum(p.nbytes for p in optimizer.muon.params) + 2 * sum(p.nbytes for p in optimizer.adamw.params)
    if isinstance(optimizer, Muon):
        return sum(p.nbytes for p in optimizer.params)
    slots = int(optimizer.momentum != 0) if isinstance(optimizer, SGD) else 2
    return slots * sum(p.nbytes for p in optimizer.params)


def _hidden_projections(cfg, *, routed=True):
    # (number of matrices, input width, output width)
    d, layers = cfg.width, cfg.layers
    yield 2 * layers, d, d
    yield 2 * layers, d, d // cfg.heads * cfg.kv_heads
    experts = (cfg.moe.experts * routed + cfg.moe.shared_experts) if cfg.moe else 1
    if experts:
        yield 2 * layers * experts, d, cfg.hidden
        yield layers * experts, cfg.hidden, d


def _projections(cfg, *, routed=True):
    yield from _hidden_projections(cfg, routed=routed)
    if cfg.moe is not None:
        yield cfg.layers, cfg.width, cfg.moe.experts
    yield 1, cfg.width, cfg.vocab_size


def _muon_workspace(cfg, optimizer):
    if optimizer == "muon":
        shapes = ((m, n) for _, m, n in _hidden_projections(cfg))
    elif isinstance(optimizer, (MuonWithAdamW, Muon)):
        group = optimizer.muon if isinstance(optimizer, MuonWithAdamW) else optimizer
        shapes = (p.shape for p in group.params)
    else:
        return 0
    # Updated parameter copy, direction, GEMM output, packed transpose and two Gram buffers.
    return 4 * max(4 * m * n + 2 * min(m, n)**2 for m, n in shapes)


def _gpu_buffers(cfg, batch, tokens, precision, accumulation, device):
    # GPU projection forward, dX and dW each return their result to Blood.
    # FP16 dX re-uploads a rounded weight as FP32. BF16 uses explicit
    # round nodes and ordinary FP32 matmuls, bypassing the projection cache.
    cached = workspace = largest = upload = readback = 0
    for count, src, dst in _projections(cfg, routed=False):
        x, y, w = tokens * src, tokens * dst, src * dst
        a, b = (2 * x, 2 * w) if precision == float16 else (4 * x, 4 * w)
        if device != "metal":  # WebGPU pads odd half buffers to four bytes.
            a += (-a) % 4
            b += (-b) % 4
        dw = 4 * batch * w
        if precision != bfloat16:
            cached += count * b
        forward = a + (b if precision == bfloat16 else 0)
        dx = 4 * y + (4 * w if precision != float32 else 0)
        dw_inputs = 4 * (x + y)
        workspace = max(workspace, forward + 4 * y, dx + 4 * x, dw_inputs + dw)
        largest = max(largest, 4 * x, 4 * y, dw)
        upload += count * (forward + dx + dw_inputs)
        readback += count * (4 * (x + y) + dw)
    return cached, workspace, largest, cached + accumulation * upload, accumulation * readback


def _expanded_tape(cfg, tokens, steps, precision, gpu):
    # Unfused RMSNorm, split/merge views, RoPE, MLP and residual branches.
    x = tokens * cfg.width
    kv = x // cfg.heads * cfg.kv_heads
    norm = 3 * (x + tokens)
    attention = 10 * x + 9 * kv
    if steps > 1:
        attention += 2 * x * (cfg.heads > 1) + 2 * kv * (cfg.kv_heads > 1)
    block = 2 * norm + attention + 3 * x + 5 * tokens * cfg.hidden
    masks = 2 * x * cfg.layers if cfg.dropout else 0
    leaves = masks + 2 * cfg.layers + 1  # dropout masks and RMSNorm epsilons
    values = x + norm + cfg.layers * block + masks
    for count, src, dst in _projections(cfg):
        if precision == bfloat16:
            values += count * (tokens * src + 2 * src * dst)
        elif precision == float16 and not gpu:
            values += count * src * dst
    return 4 * leaves, 4 * values


def plan(model: CausalLM | DecoderConfig, *, optimizer: SGD | Adam | Muon | MuonWithAdamW | str = "adamw",
         device: Hardware | str | None = None, batch_size: int = 1, sequence_length: int | None = None,
         accumulation_steps: int = 1, checkpoint_blocks: bool | None = None,
         precision: DType | str | None = None) -> TrainingPlan:
    """Plan a stock decoder training update. Uses the active backend and autocast by default."""
    cfg = _model_config(model)
    if device is None:
        device = get_backend()
        if device in _WEBGPU:
            from .webgpu import _index
            device = Device(device, _index.get())
    hw = device if isinstance(device, Hardware) else Hardware(device)
    gpu = hw.device not in _CPU
    dtype = DType(precision if precision is not None else _mixed.get() or float32)
    if not dtype.is_floating_point:
        raise ValueError("Expected floating-point precision")
    steps = cfg.context_length if sequence_length is None else sequence_length
    _positive("batch_size", batch_size)
    _positive("sequence_length", steps)
    _positive("accumulation_steps", accumulation_steps)
    if steps > cfg.context_length:
        raise ValueError(f"Sequence length {steps} exceeds context {cfg.context_length}")
    if checkpoint_blocks is None:
        checkpoint_blocks = getattr(model, "checkpoint_blocks", False)
    if type(checkpoint_blocks) is not bool or type(cfg.tie_embeddings) is not bool:
        raise TypeError("Expected boolean checkpoint_blocks and tie_embeddings")
    fused = not gpu and cfg.tie_embeddings and cfg.moe is None
    if checkpoint_blocks and not fused:
        raise ValueError("Checkpointing requires the built-in tied CPU decoder")
    if max(cfg.context_length, cfg.layers, cfg.width, cfg.hidden, cfg.vocab_size, batch_size) >= 2**64:
        raise ValueError("Decoder dimensions must fit uint64")
    tokens = batch_size * steps
    if tokens * cfg.vocab_size > _LIMIT:
        raise ValueError(f"Logits [{batch_size}, {steps}, {cfg.vocab_size}] exceed {_LIMIT:,} elements")
    weights, inputs, activations, replay, logits, scratch = _native.decoder_memory(
        cfg, batch_size, steps, checkpoint_blocks)
    if not cfg.tie_embeddings:
        weights += 4 * cfg.width * cfg.vocab_size
    inactive = 0
    if cfg.moe is not None:
        moe = cfg.moe
        if max(tokens * moe.experts, cfg.width * moe.experts,
               tokens * moe.top_k * max(cfg.width, cfg.hidden)) > _LIMIT:
            raise ValueError("Router or packed expert activations exceed the tensor limit")
        expert = 4 * cfg.layers * 3 * cfg.width * cfg.hidden
        inactive = expert * (moe.experts - moe.top_k)
        weights += expert * (moe.experts + moe.shared_experts - 1) + 4 * cfg.layers * cfg.width * moe.experts
    slots = _optimizer_bytes(model, optimizer, weights)
    batched = gpu or (not fused and dtype != float32)
    largest_weight = max(src * dst for _, src, dst in _projections(cfg, routed=False))
    if batched and batch_size * largest_weight > _LIMIT:
        raise ValueError(f"Batched weight gradient exceeds {_LIMIT:,} elements, reduce batch_size")
    extra = 0
    if not fused:
        extra, activations = _expanded_tape(cfg, tokens, steps, dtype, gpu)
    # Keep temporary projection gradients and a live activation adjoint.
    scratch += 4 * (tokens * max(cfg.width, cfg.hidden) + largest_weight * (batch_size if batched else 1))
    if fused and dtype != float32:
        # Extra live rounded operands for one projection at a time.
        scratch += 4 * max(tokens * src + src * dst for _, src, dst in _projections(cfg))
    scratch += _muon_workspace(cfg, optimizer)
    cached, workspace, largest, sent, received = (
        _gpu_buffers(cfg, batch_size, tokens, dtype, accumulation_steps, hw.device) if gpu else (0,) * 5)
    head = cfg.width // cfg.heads
    online = (cfg.attention == "online" or (not gpu and cfg.attention == "auto" and steps >= 256))
    if online and head <= _LIMIT // 64:
        q, k = min(steps, 32), min(steps, 64)
        score_bytes = 2 * q * k * 4
        if gpu:
            # Host tape sends each product to the selected GPU. Budget all
            # tiles even when the triangular mask omits future keys.
            tiles = ((steps + q - 1) // q) * ((steps + k - 1) // k)
            calls = batch_size * cfg.heads * cfg.layers * accumulation_steps * tiles
            workspace = max(workspace, 4 * (q * k + (q + k) * head))
            largest = max(largest, 4 * max(q * k, q * head, k * head))
            # Three QK products, PV, dV, dP, dQ and dK.
            sent += 4 * calls * (4 * q * k + 6 * (q + k) * head)
            received += 4 * calls * (4 * q * k + 2 * (q + k) * head)
    elif not gpu and steps >= 16 and head >= 8 and steps <= _LIMIT // 32:
        score_bytes = 2 * min(32, steps) * steps * 4
    else:
        score_bytes = steps * 4
    if cfg.moe is not None:
        # Conservative upper bound for the selected rows, pack/unpack indices,
        # router reductions, batched projections and their FP32 adjoints.
        moe = cfg.moe
        routed = tokens * moe.top_k
        d, h, layers = cfg.width, cfg.hidden, cfg.layers
        extra += 4 * layers * (2 * tokens + 12)
        activations += 4 * layers * (
            tokens * (5 * moe.experts + 12 + 4 * d) + 2 * moe.experts
            + routed * (10 + 5 * d + 3 * h) + moe.shared_experts * tokens * (5 * h + 2 * d))
        if dtype != float32:
            activations += 4 * layers * (routed * (2 * d + h) + min(moe.experts, routed) * 3 * d * h)
        packed = 2 * routed * (d + h)
        matrices = min(moe.experts, routed) * d * h
        scratch += 4 * (3 * packed + 3 * matrices + moe.experts * d * h)
        if gpu:
            # Each batched product uploads its FP32 inputs and returns its output.
            # Routed weights are packed once per product, outside the dense cache.
            workspace = max(workspace, 4 * (packed + matrices))
            largest = max(largest, 4 * min(_LIMIT, max(2 * routed * max(d, h), matrices)))
            sent += 24 * layers * accumulation_steps * (packed + matrices)
            received += 12 * layers * accumulation_steps * (packed + matrices)
    return TrainingPlan(
        attention_score_bytes=score_bytes, inactive_expert_bytes=inactive, hardware=hw, precision=dtype, batch_size=batch_size, sequence_length=steps,
        accumulation_steps=accumulation_steps, checkpoint_blocks=checkpoint_blocks,
        parameter_bytes=weights, optimizer_bytes=slots, batch_bytes=inputs * accumulation_steps,
        auxiliary_bytes=extra, tape_input_bytes=weights + inputs + extra,
        activation_bytes=activations + 4, replay_bytes=replay, logits_bytes=logits,
        scratch_bytes=scratch, resident_bytes=cached, device_workspace_bytes=workspace,
        largest_buffer_bytes=largest, upload_bytes=sent, readback_bytes=received)
