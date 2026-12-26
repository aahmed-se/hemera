"""Parameter updates use the same f32 Blood routines as the native API."""
from array import array
from ctypes import c_float
import math

from . import _native, dtypes
from .tensor import Tensor, _Node


def _validate_placement(params):
    from .devices import require_same_device
    from .streams import StreamTensor
    # An explicit sharded decoder owns a disjoint set of parameters. Its
    # updates are local to each parameter, with no cross-stream arithmetic.
    group = getattr(params[0], "_shard_group", None)
    if group is not None and all(isinstance(p, StreamTensor) and p._shard_group is group for p in params):
        return
    require_same_device(*params)


class _Optimizer:
    def __init__(self, params, lr=0.01):
        from .streams import StreamTensor
        self.params = tuple(dict.fromkeys(params))
        self._resident = bool(self.params) and isinstance(self.params[0], StreamTensor)
        expected = StreamTensor if self._resident else Tensor
        if not self.params or any(not isinstance(p, expected) or not p.is_leaf or
                                  not p.requires_grad for p in self.params):
            raise ValueError("Expected gradient-tracked leaf tensors on the host or a single stream")
        if self._resident:
            _validate_placement(self.params)
        self.lr = float(lr)
        self._validate()

    def _validate(self):
        if not math.isfinite(self.lr) or not 0 <= self.lr <= 3.40282346e38:
            raise ValueError("Learning rate must be a finite, nonnegative float32 value")

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def _update(self, p, values, grad):
        raise NotImplementedError

    def step(self):
        self._validate()
        if self._resident:
            from ._reverse import step
            return step(self)
        self._step_host()

    def _step_host(self, owned=None):
        for p in self.params:
            if owned is not None and p not in owned:
                continue
            old = p._node
            if old.grad is None:
                continue
            # Old expressions still describe their original forward values.
            values = old.values[:] if old.values is not None else old.compute()[:]
            self._update(p, values, old.grad)
            if old.dtype is not dtypes.float32:
                values = dtypes.encode(values, old.dtype)
            new = _Node(old.shape, values, True, dtype=old.dtype)
            new.grad = old.grad
            old.retired = True
            p._node = new


class SGD(_Optimizer):
    """Stochastic gradient descent with optional classical momentum."""
    def __init__(self, params, lr=0.01, momentum=0.0):
        self.momentum = float(momentum)
        self.velocity = {}
        super().__init__(params, lr)

    def _validate(self):
        super()._validate()
        if not math.isfinite(c_float(self.momentum).value) or self.momentum < 0:
            raise ValueError("Expected a finite nonnegative momentum")

    def _update(self, p, values, grad):
        if self.momentum == 0:
            _native.sgd(values, grad, self.lr)
            return
        if p not in self.velocity:
            self.velocity[p] = _native.zeros(p.numel())
        _native.sgd(values, grad, self.lr, self.velocity[p], self.momentum)


class Adam(_Optimizer):
    """Adam with bias-corrected moments and a per-parameter step counter."""
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        self.betas = tuple(map(float, betas))
        self.eps = float(eps)
        self.moments = {}
        super().__init__(params, lr)

    def _validate(self):
        super()._validate()
        if len(self.betas) != 2 or not all(0 <= b and c_float(b).value < 1 for b in self.betas):
            raise ValueError("Expected two float32 betas in [0, 1)")
        if not 0 < c_float(self.eps).value < math.inf:
            raise ValueError("Expected a positive finite float32 epsilon")

    def _update(self, p, values, grad):
        if p not in self.moments:
            self.moments[p] = [_native.zeros(p.numel()), _native.zeros(p.numel()), 0]
        state = self.moments[p]
        self._apply(values, grad, state[0], state[1], state[2] + 1)
        state[2] += 1

    def _apply(self, values, grad, m, v, step):
        _native.adam(values, grad, self.lr, m, v, step, self.betas, self.eps)


class AdamW(Adam):
    """Decoupled weight decay applied before the bias-corrected Adam step."""
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.weight_decay = float(weight_decay)
        super().__init__(params, lr, betas, eps)

    def _validate(self):
        super()._validate()
        if (not 0 <= self.weight_decay <= 3.40282346e38
                or not math.isfinite(c_float(self.lr * self.weight_decay).value)):
            raise ValueError("Expected a nonnegative finite weight decay and finite lr * weight_decay")

    def _apply(self, values, grad, m, v, step):
        _native.adamw(values, grad, self.lr, m, v, step, self.betas, self.eps, self.weight_decay)


class Muon(_Optimizer):
    """FP32 matrix momentum with a quintic Newton–Schulz update."""
    def __init__(self, params, lr=0.02, *, momentum=0.95, nesterov=True, ns_steps=5,
                 eps=1e-7, weight_decay=0.01, adjust_lr_fn="original"):
        self.momentum = float(momentum)
        self.nesterov, self.ns_steps = nesterov, ns_steps
        self.eps, self.weight_decay = float(eps), float(weight_decay)
        self.adjust_lr_fn = adjust_lr_fn
        self.velocity = {}
        super().__init__(params, lr)

    def _rate(self, shape):
        m, n = shape
        scale = (math.sqrt(max(1., m / n)) if self.adjust_lr_fn == "original"
                 else 0.2 * math.sqrt(max(m, n)))
        return self.lr * scale

    def _validate(self):
        super()._validate()
        if not (0 <= self.momentum and c_float(self.momentum).value < 1):
            raise ValueError("Muon momentum must be in [0, 1)")
        if type(self.nesterov) is not bool or type(self.ns_steps) is not int or not 1 <= self.ns_steps <= 100:
            raise ValueError("Expected boolean nesterov and 1 to 100 Newton–Schulz iterations")
        if not 0 < c_float(self.eps).value < math.inf:
            raise ValueError("Expected a positive finite FP32 epsilon")
        if self.adjust_lr_fn not in ("original", "match_rms_adamw"):
            raise ValueError("Expected original or match_rms_adamw for adjust_lr_fn")
        if not (0 <= self.weight_decay <= 3.40282346e38 and math.isfinite(c_float(self.lr * self.weight_decay).value)):
            raise ValueError("Expected nonnegative finite decay and finite lr * weight_decay")
        for p in self.params:
            if p.ndim != 2 or p.dtype != dtypes.float32:
                raise ValueError("Muon requires FP32 matrices. Put vectors and scalars in the AdamW group")
            if not math.isfinite(c_float(self._rate(p.shape)).value):
                raise ValueError("Adjusted Muon learning rate exceeds FP32 range")

    def _update(self, p, values, grad):
        from .tensor import get_backend
        velocity = self.velocity.get(p)
        if velocity is None:
            velocity = _native.zeros(p.numel())
        _native.muon(values, grad, velocity, p.shape, self, get_backend())
        self.velocity[p] = velocity


class MuonWithAdamW:
    """Disjoint matrix and auxiliary groups with a shared learning-rate schedule."""
    def __init__(self, muon_params, adamw_params, *, lr=0.003, muon_lr=0.02,
                 momentum=0.95, nesterov=True, ns_steps=5, muon_eps=1e-7,
                 adjust_lr_fn="original", betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        self.muon = Muon(muon_params, lr=muon_lr, momentum=momentum, nesterov=nesterov,
                         ns_steps=ns_steps, eps=muon_eps, adjust_lr_fn=adjust_lr_fn, weight_decay=weight_decay)
        self.adamw = AdamW(adamw_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        if self.adamw.lr == 0:
            raise ValueError("Use a positive initial AdamW rate to set the group ratio")
        self._ratio = self.muon.lr / self.adamw.lr
        self._validate()

    @classmethod
    def for_decoder(cls, model, **options):
        """Route hidden projection matrices to Muon, including experts. Keep token routers on AdamW."""
        from .nn.decoder import CausalLM
        from .resident import ResidentLM
        from .tensor_parallel_lm import TensorParallelLM
        if isinstance(model, TensorParallelLM):
            raise ValueError("Muon requires whole projection matrices. Use AdamW for tensor-parallel training")
        if not isinstance(model, (CausalLM, ResidentLM)):
            raise TypeError("Expected a CausalLM or ResidentLM. Supply explicit groups for other models")
        if isinstance(model, ResidentLM) and model.adapter_metadata() is not None:
            raise ValueError("Use AdamW or explicit parameter groups for resident adapters")
        matrices, other = [], []
        for name, p in model.named_parameters():
            hidden = p.ndim == 2 and name.startswith("blocks.") and not name.endswith(".router.weight")
            (matrices if hidden else other).append(p)
        return cls(matrices, other, **options)

    @property
    def params(self):
        return self.muon.params + self.adamw.params

    @property
    def lr(self):
        return self.adamw.lr

    @lr.setter
    def lr(self, value):
        self.adamw.lr = float(value)
        self.muon.lr = self.adamw.lr * self._ratio

    def _validate(self):
        self.muon._validate()
        self.adamw._validate()
        if not 0 <= self._ratio < math.inf or not math.isclose(self.muon.lr, self.lr * self._ratio):
            raise ValueError("Invalid Muon learning rate ratio")
        if set(self.muon.params).intersection(self.adamw.params):
            raise ValueError("Muon and AdamW parameter groups overlap")
        _validate_placement(self.params)

    def zero_grad(self):
        self.muon.zero_grad()
        self.adamw.zero_grad()

    def step(self):
        self._validate()
        if self.muon._resident:
            from ._reverse import step
            return step(self.muon, self.adamw)
        self.muon.step()
        self.adamw.step()


def _clip_stream(params, limit):
    from .devices import CPU
    from .streams import StreamTensor
    from .tensor import no_grad

    if any(not isinstance(p, StreamTensor) or not p.is_leaf for p in params):
        raise ValueError("Expected stream leaves from the same model")
    _validate_placement(params)
    active = []
    for p in params:
        p._check_live()
        if p.grad is not None:
            p.grad._check_live()
            active.append(p)
    with no_grad():
        # Only scalar reductions cross the device boundary. Sum in model order
        # so a different CPU partition leaves clipping bit-for-bit identical.
        partials = []
        for p in active:
            if p.device == CPU:
                try:
                    partials.append(_native.norm2(p.grad.wait()._slot.data._read()))
                except ValueError as exc:
                    raise FloatingPointError("Nonfinite resident gradient") from exc
            else:
                partials.append(p.grad.square().sum().cpu_async())
        total = math.fsum(x if isinstance(x, float) else x.wait().item() for x in partials)
        if not math.isfinite(total):
            raise FloatingPointError("Nonfinite resident gradient")
        norm = math.sqrt(total)
        factor = limit / (norm + 1e-6)
        if factor < 1:
            replacements = [(p, p.grad * factor) for p in active]
            for stream in {p._stream for p in active}:
                stream.synchronize()
            for p, grad in replacements:
                p._grad = grad
    return norm


def clip_grad_norm_(parameters, max_norm: float) -> float:
    """Clip tracked gradients jointly before step(). Return their original L2 norm."""
    if not 0 <= max_norm <= 3.40282346e38:
        raise ValueError("Expected a nonnegative finite norm limit")
    from .streams import StreamTensor
    params = tuple(dict.fromkeys(parameters))
    if any(isinstance(p, StreamTensor) for p in params):
        return _clip_stream(params, max_norm)
    grads = []
    for param in params:
        if not isinstance(param, Tensor) or not param.is_leaf:
            raise ValueError("Expected leaf tensors")
        if param._node.grad is not None:
            grads.append(param._node.grad)
    if not grads:
        return 0.0
    try:
        if sum(map(len, grads)) >= 65536:
            # Finish validation before mutating any gradient. No packed model copy.
            norm = math.sqrt(math.fsum(_native.norm2(g) for g in grads))
            factor = max_norm / (norm + 1e-6)
            if factor < 1.0:
                for g in grads:
                    _native.scale_grad(g, factor)
            return norm
        packed = array("f")
        for g in grads:
            packed.extend(g)
        norm = _native.clip(packed, max_norm)
    except ValueError as error:
        raise ValueError("Cannot clip non-finite gradients") from error
    start = 0
    for g in grads:
        g[:] = packed[start:start + len(g)]
        start += len(g)
    return norm
