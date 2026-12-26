"""A small lazy tensor API. Blood evaluates the graph and differentiates it."""
from array import array
from contextlib import contextmanager
from contextvars import ContextVar
import math
import numbers
import operator
import random
from typing import Any, Literal, overload
from . import _native as native
from . import dtypes as dt
from . import profiler
from .devices import CPU, Device, DeviceError, DeviceTensor, _BufferTensor, _WEBGPU, upload
from .storage import Storage, strides, contiguous, _profile, acquire_grad, release_grad

_backend = ContextVar("hemera_backend", default="reference")
_mixed: ContextVar[dt.DType | bool] = ContextVar("hemera_mixed", default=False)
_defer = ContextVar("hemera_defer", default=False)
_compiler: ContextVar[Any] = ContextVar("hemera_compiler", default=None)
_record = ContextVar("hemera_grad", default=True)
_rng = random.Random()
_LIMIT = 16_777_216
type _GPUName = Literal["metal", "webgpu", "nvidia", "vulkan"]

# Wire opcodes match abi.blood.
_ADD, _SUB, _MUL, _DIV, _MM, _T, _RELU, _TANH, _SIGMOID, _EXP, _LOG, _SUM, _MEAN, _SUM_DIM, _MEAN_DIM, _LOGSM, _CE, _RESHAPE, _BCE = range(1, 20)
_UNFOLD, _MAXPOOL, _AVGPOOL, _SWAP, _RSQRT, _CAUSAL, _GATHER = range(20, 27)
_ROPE, _MASK_KEYS, _TOKEN_LOSS, _ATTENTION, _MM16 = range(27, 32)
_DECODER, _GREEDY = 34, 35
_SLICE, _ROUND, _CHECKPOINT_DECODER = 36, 37, 38
_GROUPED, _TOPK, _HISTOGRAM, _ROUTED = 40, 41, 42, 43
_QUANTIZED_LINEAR = 46
_EXPERT_PARALLEL = 47
_SWIGLU, _WEIGHTED_RMS, _SUM_SQUARE, _MEAN_SQUARE = 48, 49, 50, 51
_SELECTIVE_SCAN, _JOIN_TIME, _SOFTPLUS, _ROPE_OFFSET, _CAUSAL_OFFSET = range(52, 57)


def available_backends():
    names = ["reference", "parallel"]
    if native.HAS_ACCELERATE:
        names.append("accelerate")
    if native.HAS_METAL:
        names.append("metal")
    from .webgpu import _backends
    return tuple(names) + _backends()


def get_backend():
    return _backend.get()


@contextmanager
def backend(name, *, device=None):
    """Select the matrix kernel for evaluations in this context."""
    from .webgpu import _index, _select
    if isinstance(name, str) and (":" in name or name == "cpu"):
        target = Device(name, device)
        name = "reference" if target == CPU else target.backend
        device = target.adapter_index
    if device is None:
        device = 0
    if name in _WEBGPU:
        _select(name, device)
    elif name not in available_backends():
        raise ValueError(f"Backend {name!r} unavailable. Choose from {available_backends()}")
    elif device != 0:
        raise ValueError("Only WebGPU adapters have selectable device indices")
    selection = _index.set(device)
    token = _backend.set(name)
    try:
        yield
    finally:
        _backend.reset(token)
        _index.reset(selection)


@contextmanager
def autocast(dtype="float16", *, enabled=True):
    """Capture a matmul precision policy when constructing the graph."""
    if dtype not in ("float16", "bfloat16") or type(enabled) is not bool:
        raise ValueError("Expected float16 or bfloat16 and a boolean enabled flag")
    token = _mixed.set(dt.DType(dtype) if enabled else False)
    try:
        yield
    finally:
        _mixed.reset(token)


@contextmanager
def no_grad():
    token = _record.set(False)
    try:
        yield
    finally:
        _record.reset(token)


def manual_seed(seed):
    _rng.seed(seed)


def _shape(shape):
    if isinstance(shape, numbers.Integral):
        shape = (shape,)
    dims = tuple(operator.index(n) for n in shape)
    if len(dims) > 32 or any(n <= 0 for n in dims) or math.prod(dims) > _LIMIT:
        raise ValueError(f"Expected a dense tensor of rank <= 32 and of at most {_LIMIT} values, got {dims}")
    return dims


def _broadcast(x, y):
    n = max(len(x), len(y))
    dims = []
    for a, b in zip((1,) * (n - len(x)) + x, (1,) * (n - len(y)) + y):
        if a != b and 1 not in (a, b):
            raise ValueError(f"Cannot broadcast {x} with {y}")
        dims.append(max(a, b))
    return _shape(dims)


def _broadcast_indices(shape, output):
    if shape == output:
        yield from range(math.prod(shape))
        return
    if not shape:
        from itertools import repeat
        yield from repeat(0, math.prod(output))
        return
    steps = tuple(0 if n == 1 else s for n, s in zip(shape, strides(shape)))
    for flat in range(math.prod(output)):
        pos = 0
        for i in range(1, len(shape) + 1):
            flat, index = divmod(flat, output[-i])
            pos += index * steps[-i]
        yield pos


def _parse(data, dtype):
    if isinstance(data, _BufferTensor):
        raise DeviceError(f"Tensor on {data.device} requires an explicit .cpu() download")
    if isinstance(data, Tensor):
        if data.dtype == dtype:
            return data.shape, data._packed()[:]
        return data.shape, dt.encode(data._read(), dtype)
    try:
        mv = memoryview(data)
    except TypeError:
        mv = None
    if mv is not None:
        try:
            source = dt.buffer_dtype(mv)
        except TypeError:
            source = None
        if source == dtype:
            shape = _shape(mv.shape)
            values = array(dtype.typecode)
            values.frombytes(mv.cast("B") if mv.c_contiguous else mv.tobytes())
            return shape, values
    if hasattr(data, "tolist"):
        data = data.tolist()
    values = array("f") if dtype.is_floating_point else []

    def visit(value, depth):
        if isinstance(value, numbers.Real):
            if isinstance(values, array):
                values.append(float(value))
            else:
                values.append(value)
            return ()
        if depth >= 32 or not isinstance(value, (list, tuple, array)) or not value:
            raise ValueError("Expected a number or nonempty rectangular sequence of rank <= 32")
        child = visit(value[0], depth + 1)
        for i in range(1, len(value)):
            if visit(value[i], depth + 1) != child:
                raise ValueError("Ragged tensor")
        return _shape((len(value), *child))

    try:
        shape = visit(data, 0)
        return shape, dt.encode(values, dtype)
    finally:
        del visit


class _Node:
    __slots__ = ("shape", "values", "op", "parents", "track", "grad", "retired",
                 "axis", "compiler", "resident", "storage", "steps", "offset", "dtype", "saved")

    def __init__(self, shape, values, track, op=0, parents=(), axis=None, *, dtype=dt.float32,
                 storage=None, steps=None, offset=0):
        if track and dtype is not dt.float32 and not dtype.is_floating_point:
            raise TypeError("Only floating-point tensors can require gradients")
        self.resident = self.saved = None
        self.axis = axis
        self.compiler = _compiler.get() if op else None
        if op and self.compiler is None and parents:
            self.compiler = parents[0].compiler
            if self.compiler is None and len(parents) > 1:
                self.compiler = parents[1].compiler
        self.shape, self.track, self.dtype = shape, track, dtype
        self.op, self.parents = op, parents
        self.grad, self.retired = None, False
        self.steps, self.offset = steps, offset
        if (stats := _profile.get()) is not None:
            if values is not None:
                stats.owned_bytes += len(values) * dtype.itemsize
            elif storage is not None:
                if steps is not None:
                    stats.views += 1
                else:
                    stats.borrowed_bytes += storage.nbytes
        if values is not None and dtype is not dt.float32:
            storage = Storage(values, dtype)
            values = None
        # Common FP32 leaves can be packed straight into the existing ABI.
        self.values, self.storage = values, storage

    def owner(self):
        if self.storage is None and self.values is not None:
            self.storage = Storage(self.values)
        return self.storage

    def packed(self):
        if self.values is not None:
            return self.values
        if self.storage is None:
            return dt.encode(_run(self), self.dtype)
        return self.storage.packed(self.shape, self.steps or strides(self.shape), self.offset)

    def compute(self):
        if self.values is not None:
            return self.values
        if self.storage is None:
            return _run(self)
        return self.storage.compute(self.shape, self.steps or strides(self.shape), self.offset)


def _lower(root, gpu, rewrites=None):
    """Lower a lazy DAG to Blood bytecode and a list of runtime bindings."""
    plan, indices = array("Q"), {}
    projections, jobs, seeds = [], [], []
    stack = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node in indices:
            continue
        # Linear and the tied vocabulary head use x @ weight.T. Keep each
        # immutable weight version in its original orientation across microbatches.
        op = node.op
        parents = node.parents
        if rewrites and node in rewrites:
            op, parents = rewrites[node]
        if op == _EXPERT_PARALLEL and gpu:
            raise DeviceError("ExpertParallel requires a CPU coordinator backend")
        # Expert weights stay on their owner and are versioned with the graph.
        if op == _EXPERT_PARALLEL:
            parents = parents[:2]
        projected = ((gpu or op == _MM) and op in (_MM, _MM16) and len(parents[0].shape) >= 2 and
                     parents[1].op == _T and len(parents[1].shape) == 2 and
                     not parents[1].parents[0].op and parents[1].parents[0].track and
                     parents[1].parents[0].values is not None and
                     not (parents[1].parents[0].storage and parents[1].parents[0].storage.external))
        if projected:
            parents = parents[0], parents[1].parents[0]
        if not ready and parents:
            stack.append((node, True))
            stack.extend((p, False) for p in reversed(parents))
            continue
        indices[node] = len(indices)
        if op:
            src = indices[parents[0]]
            if projected and not gpu:
                plan.extend((39, src, indices[parents[1]]))
            elif projected:
                projections.append((parents[1], op == _MM16))
                plan.extend((33 if op == _MM16 else 32, src, indices[parents[1]]))
            elif op in (_DECODER, _GREEDY, _CHECKPOINT_DECODER):
                plan.extend((op, src, len(parents) - 1, *node.axis[:4]))
                plan.extend(indices[p] for p in parents[1:])
                if op != _GREEDY:
                    seeds.append((node, len(plan)))
                plan.extend(node.axis[4:])
            elif op == _QUANTIZED_LINEAR:
                if gpu:
                    raise DeviceError("Packed projections require a CPU backend")
                plan.extend((_QUANTIZED_LINEAR, src, node.axis.shape[0]))
                node.axis._append(plan)
            elif op == _SELECTIVE_SCAN:
                plan.extend((op, *(indices[p] for p in parents)))
            elif op == _GROUPED:
                plan.extend((_GROUPED, src, len(parents) - 1, node.axis[0],
                             *(indices[p] for p in parents[1:]), *node.axis[1:]))
            elif op == _EXPERT_PARALLEL:
                plan.extend((_EXPERT_PARALLEL, src, indices[parents[1]], len(node.parents[2:]) // 3, len(jobs)))
                jobs.append(node)
            elif op == _ROUTED:
                plan.extend((_ROUTED, src, len(parents) - 2, node.axis, *(indices[p] for p in parents[1:])))
            elif op == _HISTOGRAM:
                plan.extend((_HISTOGRAM, src, indices[parents[1]], node.axis))
            elif op == _ATTENTION:
                refs = [indices[p] for p in node.parents]
                code, causal = node.axis
                plan.extend((code, *refs[:3], refs[3] + 1 if len(refs) == 4 else 0, causal))
            elif op == _RESHAPE:
                plan.extend((_RESHAPE, src, len(node.shape), *node.shape))
            elif op in (_UNFOLD, _MAXPOOL, _AVGPOOL, _SWAP, _SLICE, _ROPE_OFFSET):
                plan.extend((op, src, *node.axis))
            else:
                arg = node.axis if node.axis is not None else indices[parents[-1]]
                plan.extend((op, src, arg))
        else:
            plan.extend((0, len(node.shape), *node.shape))
    return plan, indices, projections, jobs, seeds


def _run(root, backward=False, seed=None, only=None):
    gpu = get_backend() in ("metal", "webgpu", "vulkan", "nvidia")
    compiler = _compiler.get() or root.compiler
    compiled_ops = None
    if compiler is None:
        plan, nodes, projections, dispatch, _ = _lower(root, gpu)
    else:
        plan, nodes, projections, dispatch, compiled_ops = compiler._prepare(root, gpu)
    residents = []
    if projections:
        if get_backend() == "metal":
            from .metal import _weight_buffer
        else:
            from .webgpu import _weight_buffer
        residents = [_weight_buffer(node, half) for node, half in projections]
    jobs = []
    for node in dispatch:
        binding, precision = node.axis
        job = binding.job(node.parents[2:], precision, backward)
        job.compiler = compiler
        jobs.append(job)

    inputs, leaves = array("f"), []
    # External buffer exporters cannot signal writes. Retain original values.
    borrowed = {} if root.track and not backward else None
    for node in nodes:
        if not node.op:
            if backward and node.retired:
                raise RuntimeError("A parameter changed after the forward pass. Rebuild the loss.")
            if node.track and (only is None or node in only):
                leaves.append((node, len(inputs), math.prod(node.shape)))
            data = node.values if node.values is not None else node.compute()
            if node.storage is not None and node.storage.external and root.track:
                if borrowed is not None:
                    borrowed[node] = data.tobytes()
                if backward and root.saved and node in root.saved and root.saved[node] != data.tobytes():
                    raise RuntimeError("A borrowed buffer changed after forward. Rebuild the loss.")
            inputs.extend(data)

    if (stats := _profile.get()) is not None:
        stats.tape_input_bytes += len(inputs) * inputs.itemsize
    workspace = acquire_grad(len(inputs)) if backward else None
    trace = profiler._instant()
    if trace:
        from collections import Counter
        codes = {v: k[1:].lower() for k, v in globals().items()
                 if k.startswith("_") and type(v) is int and 0 < v <= _MEAN_SQUARE}
        opcodes = compiled_ops or (node.op for node in nodes)
        ops = Counter(codes.get(op, str(op)) for op in opcodes if op)
        fields = dict(backend=get_backend(), nodes=len(nodes), ops=dict(ops), input_bytes=len(inputs)*4)
        if packed := sum(n.axis.nbytes for n in nodes if n.op == _QUANTIZED_LINEAR):
            fields["packed_weight_bytes"] = packed
        if trace.shapes:
            fields["output_shape"] = root.shape
        with trace.span("forward + backward" if backward else "forward", "native", **fields):
            out, grads = native.evaluate(plan, inputs, math.prod(root.shape), backward, get_backend(), seed,
                                         residents, workspace=workspace, experts=jobs)
    else:
        out, grads = native.evaluate(plan, inputs, math.prod(root.shape), backward, get_backend(), seed,
                                     residents, workspace=workspace, experts=jobs)
    if not backward:
        if borrowed:
            root.saved = borrowed
        return out
    for job in jobs:
        job.commit(only)
    # A microbatch often updates many small parameters. The packed inputs
    # have served their purpose after the synchronous call. Reuse their space
    # for the previous gradients and make a single trip across the ABI.
    if (len(inputs) < 65536 and len(leaves) >= 4 and all(node.grad is not None for node, _, _ in leaves)
            and sum(n for _, _, n in leaves) * 2 >= len(inputs)):
        for node, start, count in leaves:
            inputs[start:start + count] = node.grad
        native.accumulate(inputs, grads)
        for node, start, count in leaves:
            node.grad = inputs[start:start + count]
    else:
        for leaf, start, count in leaves:
            if leaf.grad is None:
                leaf.grad = grads[start:start + count]
            else:
                native.accumulate(leaf.grad, grads, start)
    # Only independent leaf slices escape to Python.
    release_grad(grads)
    return out


def _wrap(node):
    result = object.__new__(Tensor)
    result._node = node
    return result


def _leaf(shape, data, track=False, dtype=dt.float32):
    return _wrap(_Node(shape, data, track, dtype=dtype))


def _view(x, code, shape, steps, offset, axis=None):
    parent = x._node
    owner = parent.owner()
    if not _record.get() and owner is None:
        # The source expression has no physical storage. Evaluate the view
        # itself because its offset may refer to an earlier logical layout.
        return _op(code, shape, x, axis=axis, dtype=x.dtype)
    track = _record.get() and parent.track
    if owner is not None and not track:
        return _wrap(_Node(shape, None, False, dtype=x.dtype, storage=owner, steps=steps, offset=offset))
    return _wrap(_Node(shape, None, track, code, (parent,), axis, dtype=x.dtype,
                       storage=owner, steps=steps, offset=offset))


def _op(code, shape, *operands, axis=None, dtype=dt.float32):
    parents = tuple(x._node for x in operands)
    for i, p in enumerate(parents):
        if p.dtype is dt.float32 or p.dtype.is_floating_point:
            continue
        if ((code in (_GATHER, _TOKEN_LOSS) and i == 1 or code in (_DECODER, _GREEDY, _CHECKPOINT_DECODER) and i == 0)
                and p.dtype in (dt.int32, dt.int64, dt.uint8)):
            continue
        if (code == _MASK_KEYS and i == 1 or code == _ATTENTION and i == 3) and p.dtype == dt.bool_:
            continue
        raise TypeError(f"Expected a floating-point tensor, got {p.dtype}. Cast explicitly with .to()")
    track = code not in (_TOPK, _HISTOGRAM) and any(p.track for p in parents)
    expr = _Node(shape, None, track, code, parents, axis, dtype=dtype)
    if not _record.get():
        if _defer.get():
            expr.track = False
            return _wrap(expr)
        data = _run(expr)
        return _leaf(shape, data if dtype is dt.float32 else dt.encode(data, dtype), dtype=dtype)
    return _wrap(expr)


def _as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


class Tensor[*Dims]:
    """Typed CPU storage or a deferred operation on the FP32 tape."""
    __slots__ = ("_node",)

    def __init__(self, data, *, dtype=None, requires_grad=False):
        dtype = dt.DType(dtype) if dtype is not None else (data.dtype if isinstance(data, Tensor) else dt.float32)
        shape, values = _parse(data, dtype)
        self._node = _Node(shape, values, bool(requires_grad), dtype=dtype)

    @property
    def dtype(self) -> dt.DType:
        return self._node.dtype

    @property
    def device(self) -> Device:
        """Tensor and tape storage live on the CPU even when products run elsewhere."""
        return CPU

    @property
    def cached_device(self) -> Device | None:
        """Placement of the live projection cache for this parameter version."""
        cached = self._node.resident
        return None if cached is None or cached.closed else cached.device

    def cpu(self) -> Tensor[*Dims]:
        return self

    @property
    def strides(self):
        return self._node.steps or strides(self.shape)

    @property
    def storage_offset(self):
        return self._node.offset

    @property
    def nbytes(self):
        return self.numel() * self.dtype.itemsize

    def is_contiguous(self):
        return contiguous(self.shape, self.strides)

    def shares_storage(self, other):
        owner = self._node.owner()
        return owner is not None and owner is other._node.owner()

    def contiguous(self):
        if self.is_contiguous():
            return self
        return self.clone()

    @property
    def storage_nbytes(self):
        """Bytes in the backing store, or zero for an unevaluated expression."""
        storage = self._node.owner()
        return storage.nbytes if storage is not None else 0

    def clone(self):
        if self.requires_grad and _record.get():
            return _op(_RESHAPE, self.shape, self, dtype=self.dtype)
        return _leaf(self.shape, self._packed()[:], dtype=self.dtype)

    @overload
    def to(self, target: dt.DType | Literal["float32", "float16", "bfloat16", "int32", "int64", "uint8",
                                            "bool", "cpu"] | None = None, *,
           dtype=None, device: Literal["cpu"] | None = None) -> Tensor[*Dims]: ...

    @overload
    def to(self, target: _GPUName, *, dtype=None) -> DeviceTensor[*Dims]: ...

    @overload
    def to(self, target: dt.DType | None = None, *, dtype=None, device: _GPUName) -> DeviceTensor[*Dims]: ...

    @overload
    def to(self, target: str | None = None, *, dtype=None, device: str | None = None
           ) -> Tensor[*Dims] | DeviceTensor[*Dims]: ...

    def to(self, target=None, *, dtype=None, device=None):
        """Convert dtype or explicitly upload an untracked tensor to one device."""
        if target is not None:
            if isinstance(target, str) and target not in dt.DType:
                if device is not None:
                    raise TypeError("Specify the device once")
                device = target
            else:
                if dtype is not None:
                    raise TypeError("Specify the dtype once")
                dtype = target
        if device is None and dtype is None:
            raise TypeError("Expected a device or dtype")
        dtype = self.dtype if dtype is None else dt.DType(dtype)
        if device is not None and (where := Device(device)) != CPU:
            return upload(self, where, dtype=dtype)
        if self.dtype == dtype:
            return self
        if self.requires_grad and _record.get():
            if not dtype.is_floating_point:
                raise TypeError("Detach before converting tracked values to a discrete dtype")
            if dtype == dt.float32:
                return _op(_RESHAPE, self.shape, self)
            return _op(_ROUND, self.shape, self, axis=int(dtype == dt.bfloat16), dtype=dtype)
        return _leaf(self.shape, dt.encode(self._read(), dtype), dtype=dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._node.shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def requires_grad(self):
        return self._node.track

    @property
    def is_leaf(self):
        return self._node.op == 0

    @property
    def grad(self) -> Tensor[*Dims] | None:
        g = self._node.grad
        return None if g is None else _leaf(self.shape, g[:])

    def numel(self):
        return math.prod(self.shape)

    def _packed(self):
        return self._node.packed()

    def _read(self):
        if self._node.values is not None:
            return self._node.values
        if self._node.storage is None:
            return _run(self._node)
        return dt.decode(self._packed(), self.dtype)

    def item(self):
        if self.numel() != 1:
            raise ValueError("item() expects one element")
        value = self._read()[0]
        return bool(value) if self.dtype == dt.bool_ else value

    def tolist(self):
        data = self._read()
        values = list(map(bool, data)) if self.dtype == dt.bool_ else data.tolist()
        # Bottom-up grouping avoids a recursive closure that would pin the
        # exporter until cyclic garbage collection.
        for width in reversed(self.shape):
            values = [values[i:i + width] for i in range(0, len(values), width)]
        return values[0]

    def numpy(self, *, copy=True):
        """Export a copy by default. Shared exports are read-only."""
        from importlib import import_module
        np = import_module("numpy")
        if self.dtype == dt.bfloat16:
            if not copy:
                raise BufferError("NumPy has no standard BF16 dtype")
            return np.array(self._read(), dtype=np.float32).reshape(self.shape)
        owner = self._node.owner()
        if owner is None:
            if not copy:
                raise BufferError("A deferred expression has no shareable storage")
            return np.frombuffer(self._packed(), dtype=str(self.dtype)).reshape(self.shape).copy()
        size = self.dtype.itemsize
        result = np.ndarray(self.shape, dtype=str(self.dtype), buffer=memoryview(owner.raw).toreadonly(),
                            offset=self.storage_offset * size, strides=tuple(s * size for s in self.strides))
        if copy:
            return result.copy()
        owner.external = True
        result.setflags(write=False)
        return result

    def __buffer__(self, flags: int) -> memoryview[Any]:
        from inspect import BufferFlags
        if flags & BufferFlags.WRITABLE:
            raise BufferError("Tensor exports are read-only")
        owner = self._node.owner()
        if owner is None or not self.is_contiguous() or self.dtype in (dt.float16, dt.bfloat16):
            raise BufferError("Expected contiguous storage with a native memoryview format")
        code = "?" if self.dtype == dt.bool_ else self.dtype.typecode
        start = self.storage_offset * self.dtype.itemsize
        raw = memoryview(owner.raw).cast("B")[start:start + self.nbytes].toreadonly()
        return raw.cast(code, self.shape)

    def __dlpack_device__(self):
        return (1, 0)  # kDLCPU

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        from .dlpack import export
        return export(self, stream, max_version, dl_device, copy)

    def __repr__(self):
        if self.numel() > 32:
            return f"Tensor(shape={self.shape}, dtype={self.dtype}, requires_grad={self.requires_grad})"
        return f"Tensor({self.tolist()!r}, requires_grad={self.requires_grad})"

    def detach(self) -> Tensor[*Dims]:
        return _leaf(self.shape, self._packed()[:], dtype=self.dtype)

    def zero_grad(self):
        self._node.grad = None

    def backward_and_item(self, *, scale: float = 1.0) -> float:
        """Accumulate scaled gradients and return the unscaled scalar from one forward pass."""
        if self.numel() != 1:
            raise ValueError("backward_and_item() needs a scalar loss")
        if not self.requires_grad:
            raise RuntimeError("No gradient-tracked input in this expression")
        if not math.isfinite(scale) or abs(scale) > 3.40282346e38:
            raise ValueError("Gradient scale must be finite and representable in FP32")
        return _run(self._node, True, None if scale == 1 else array("f", [scale]))[0]

    def backward(self, gradient=None):
        if not self.requires_grad:
            raise RuntimeError("No gradient-tracked input in this expression")
        if gradient is None:
            if self.numel() != 1:
                raise ValueError("A non-scalar output needs a matching gradient")
            seed = None
        else:
            gradient = _as_tensor(gradient)
            if gradient.shape != self.shape:
                raise ValueError(f"Expected gradient of shape {self.shape}, got {gradient.shape}")
            if not gradient.dtype.is_floating_point:
                raise TypeError("Gradient must be floating point")
            seed = gradient._read()
        _run(self._node, True, seed)

    def _binary(self, op, other):
        if not self.dtype.is_floating_point:
            if self.dtype == dt.bool_ or op == _DIV:
                raise TypeError("Cast explicitly before boolean arithmetic or integer division")
            if not isinstance(other, Tensor):
                other = Tensor(other, dtype=self.dtype)
            if self.dtype != other.dtype:
                raise TypeError("Integer operands must have matching dtypes")
            shape = _broadcast(self.shape, other.shape)
            fn = {_ADD: operator.add, _SUB: operator.sub, _MUL: operator.mul}[op]
            a, b = self._read(), other._read()
            ix, iy = _broadcast_indices(self.shape, shape), _broadcast_indices(other.shape, shape)
            raw = dt.encode((fn(a[i], b[j]) for i, j in zip(ix, iy)), self.dtype)
            return _leaf(shape, raw, dtype=self.dtype)
        other = _as_tensor(other)
        return _op(op, _broadcast(self.shape, other.shape), self, other)

    def __add__(self, other):
        return self._binary(_ADD, other)

    __radd__ = __add__

    def __mul__(self, other):
        return self._binary(_MUL, other)

    __rmul__ = __mul__

    def __sub__(self, other):
        return self._binary(_SUB, other)

    def __rsub__(self, other):
        if not self.dtype.is_floating_point and not isinstance(other, Tensor):
            return Tensor(other, dtype=self.dtype) - self
        return _as_tensor(other) - self

    def __truediv__(self, other):
        return self._binary(_DIV, other)

    def __rtruediv__(self, other):
        return _as_tensor(other) / self

    def __neg__(self):
        return self * -1

    def __pow__(self, exponent):
        if exponent != 2:
            raise NotImplementedError("Only the square exponent is supported")
        return self.square()

    def square(self) -> Tensor[*Dims]:
        return self * self

    def matmul(self, other):
        other = _as_tensor(other)
        a, b = self._node, other._node
        if ((a.dtype is not dt.float32 and not a.dtype.is_floating_point)
                or (b.dtype is not dt.float32 and not b.dtype.is_floating_point)):
            raise TypeError("Matmul requires floating-point operands")
        if _mixed.get() == dt.bfloat16:
            with autocast(enabled=False):
                return self.to(dt.bfloat16).matmul(other.to(dt.bfloat16))
        left, right = a.shape, b.shape
        if not left or not right or left[-1] != right[-2 if len(right) >= 2 else -1]:
            raise ValueError(f"Cannot multiply {left} @ {right}")
        if len(right) == 2:
            # A shared right matrix preserves every leading dimension.
            # Only the number of output elements needs rechecking.
            k, n = right
            shape = left[:-1] + (n,)
            if math.prod(shape) > _LIMIT:
                raise ValueError(f"Matrix product exceeds {_LIMIT} elements")
            if (not _record.get() and not _mixed.get() and get_backend() == "accelerate"
                    and a.values is not None and b.values is not None and len(left) >= 2):
                return _leaf(shape, native.mm_accelerate(a.values, b.values, len(a.values) // k, k, n))
        else:
            batch = _broadcast(left[:-2], right[:-2])
            shape = _shape(batch + left[-2:-1] + (right[-1:] if len(right) > 1 else ()))
        return _op(_MM16 if _mixed.get() else _MM, shape, self, other)

    __matmul__ = matmul

    def __getitem__(self, key):
        """Basic slicing, integer indices, ellipsis and singleton axes."""
        keys = key if isinstance(key, tuple) else (key,)
        consumed = sum(k is not None and k is not Ellipsis for k in keys)
        if consumed > self.ndim or sum(k is Ellipsis for k in keys) > 1:
            raise IndexError("Invalid number of tensor indices")
        result = self
        axis = 0
        for k in keys:
            if k is Ellipsis:
                axis += self.ndim - consumed
                continue
            dims, steps = result.shape, result.strides
            if k is None:
                shape = _shape(dims[:axis] + (1,) + dims[axis:])
                stride = steps[axis] * dims[axis] if axis < len(dims) else 1
                result = _view(result, _RESHAPE, shape, steps[:axis] + (stride,) + steps[axis:],
                               result.storage_offset)
                axis += 1
                continue
            size = dims[axis]
            remove = not isinstance(k, slice)
            if remove:
                if isinstance(k, bool):
                    raise TypeError("Boolean indexing is not supported")
                start = operator.index(k)
                if not -size <= start < size:
                    raise IndexError("Tensor index out of range")
                start, length, step = start % size, 1, 1
            else:
                start, stop, step = k.indices(size)
                length = len(range(start, stop, step))
                if not length:
                    raise ValueError("Empty tensors are not supported")
                if length == 1:
                    step = 1
            if length != size or step != 1:
                dims = dims[:axis] + (length,) + dims[axis+1:]
                offset = result.storage_offset + start * steps[axis]
                steps = steps[:axis] + (step * steps[axis],) + steps[axis+1:]
                result = _view(result, _SLICE, dims, steps, offset,
                               (axis, start, length, abs(step), int(step < 0)))
            if remove:
                result = _view(result, _RESHAPE, dims[:axis] + dims[axis+1:],
                               steps[:axis] + steps[axis+1:], result.storage_offset)
            else:
                axis += 1
        return result

    def view(self, *shape):
        return self.reshape(*shape, copy=False)

    def reshape(self, *shape, copy=None):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        dims = [operator.index(d) for d in shape]
        if dims.count(-1) == 1 and 0 not in dims:
            dims[dims.index(-1)] = self.numel() // -math.prod(dims)
        dims = _shape(dims)
        if math.prod(dims) != self.numel():
            raise ValueError(f"Cannot reshape {self.shape} to {dims}")
        if copy is not None and type(copy) is not bool:
            raise TypeError("copy must be True, False or None")
        if copy is False and not self.is_contiguous() and dims != self.shape:
            raise BufferError("Reshaping this layout needs a copy")
        source = self.clone() if copy is True else self if dims == self.shape else self.contiguous()
        steps = source.strides if dims == source.shape else strides(dims)
        return _view(source, _RESHAPE, dims, steps, source.storage_offset)

    @property
    def mT(self):
        if self.ndim < 2:
            raise ValueError("mT expects at least two dimensions")
        return _view(self, _T, self.shape[:-2] + self.shape[-2:][::-1],
                     self.strides[:-2] + self.strides[-2:][::-1], self.storage_offset)

    @property
    def T(self):
        if self.ndim > 2:
            raise ValueError("Use mT to transpose the last two axes of a batch")
        return self.mT if self.ndim == 2 else self

    def transpose(self, dim0, dim1):
        a, b = operator.index(dim0), operator.index(dim1)
        if not (-self.ndim <= a < self.ndim and -self.ndim <= b < self.ndim):
            raise IndexError("Transpose dimension out of range")
        a, b = a % self.ndim, b % self.ndim
        dims = list(self.shape)
        dims[a], dims[b] = dims[b], dims[a]
        steps = list(self.strides)
        steps[a], steps[b] = steps[b], steps[a]
        return _view(self, _SWAP, tuple(dims), tuple(steps), self.storage_offset, (a, b))

    def gather_rows(self, indices):
        """Index the leading dimension with an arbitrary shape of discrete IDs."""
        ids = _as_tensor(indices)
        if self.ndim == 0 or ids.requires_grad:
            raise ValueError("Expected a row table and untracked indices")
        return _op(_GATHER, _shape(ids.shape + self.shape[1:]), self, ids)

    def silu(self) -> Tensor[*Dims]:
        return self * self.sigmoid()

    def rsqrt(self) -> Tensor[*Dims]:
        return _op(_RSQRT, self.shape, self)

    def relu(self) -> Tensor[*Dims]:
        return _op(_RELU, self.shape, self)

    def sigmoid(self) -> Tensor[*Dims]:
        return _op(_SIGMOID, self.shape, self)

    def tanh(self) -> Tensor[*Dims]:
        return _op(_TANH, self.shape, self)

    def exp(self) -> Tensor[*Dims]:
        return _op(_EXP, self.shape, self)

    def log(self) -> Tensor[*Dims]:
        return _op(_LOG, self.shape, self)

    def log_softmax(self, dim=-1):
        if not self.ndim or dim not in (-1, self.ndim - 1):
            raise ValueError("log_softmax supports only the last dimension")
        return _op(_LOGSM, self.shape, self)

    def softmax(self, dim=-1):
        return self.log_softmax(dim).exp()

    def _reduce(self, dim, keepdim, mean):
        if dim is None:
            out = _op(_MEAN if mean else _SUM, (), self)
            return out.reshape((1,) * self.ndim) if keepdim else out
        dims = dim if isinstance(dim, (tuple, list)) else (dim,)
        if not dims:
            return self._reduce(None, keepdim, mean)
        axes = set()
        for d in dims:
            d = operator.index(d)
            if not -self.ndim <= d < self.ndim:
                raise IndexError("Reduction dimension out of range")
            d %= self.ndim
            if d in axes:
                raise ValueError("Duplicate reduction dimension")
            axes.add(d)
        out = self
        for axis in sorted(axes):
            shape = out.shape[:axis] + (1,) + out.shape[axis + 1:]
            out = _op(_MEAN_DIM if mean else _SUM_DIM, shape, out, axis=axis)
        if keepdim:
            return out
        return out.reshape(tuple(n for i, n in enumerate(self.shape) if i not in axes))

    def sum(self, dim=None, keepdim=False):
        if self.dtype.is_floating_point:
            return self._reduce(dim, keepdim, False)
        if dim is None or dim in ((), []):
            shape = (1,) * self.ndim if keepdim else ()
            return _leaf(shape, dt.encode([sum(self._read())], dt.int64), dtype=dt.int64)
        axes = dim if isinstance(dim, (tuple, list)) else (dim,)
        if any(not -self.ndim <= d < self.ndim for d in axes):
            raise IndexError("Reduction dimension out of range")
        selected = {operator.index(d) % self.ndim for d in axes}
        if len(selected) != len(axes):
            raise ValueError("Duplicate reduction dimension")
        reduced = tuple(1 if i in selected else n for i, n in enumerate(self.shape))
        result = [0] * math.prod(reduced)
        for i, val in zip(_broadcast_indices(reduced, self.shape), self._read()):
            result[i] += int(val)
        shape = reduced if keepdim else tuple(n for i, n in enumerate(self.shape) if i not in selected)
        return _leaf(shape, dt.encode(result, dt.int64), dtype=dt.int64)

    def mean(self, dim=None, keepdim=False):
        return self._reduce(dim, keepdim, True)


@overload
def tensor(data, *, dtype=None, requires_grad=False, device: Literal["cpu"] = "cpu") -> Tensor: ...


@overload
def tensor(data, *, dtype=None, requires_grad=False, device: _GPUName) -> DeviceTensor: ...


@overload
def tensor(data, *, dtype=None, requires_grad=False, device: str) -> Tensor | DeviceTensor: ...


def tensor(data, *, dtype=None, requires_grad=False, device="cpu"):
    target = Device(device)
    if target == CPU:
        return Tensor(data, dtype=dtype, requires_grad=requires_grad)
    if requires_grad:
        raise DeviceError("Resident GPU tensors use manual gradients")
    x = _as_tensor(data)
    return upload(x, target, dtype=dtype)


def from_buffer(data, *, dtype=None, shape=None, copy=True, requires_grad=False):
    """Read a native-endian typed buffer or explicitly interpret raw bytes."""
    if type(copy) is not bool:
        raise TypeError("copy must be True or False")
    mv = memoryview(data)
    explicit = dtype is not None
    dtype = dt.DType(dtype) if explicit else dt.buffer_dtype(mv)
    raw = explicit and mv.format in ("B", "b", "c")
    if not raw and dt.buffer_dtype(mv) != dtype:
        raise TypeError("Buffer dtype differs. Use .to() for conversions")
    if mv.nbytes % dtype.itemsize:
        raise ValueError("Buffer has a partial element")
    n = mv.nbytes // dtype.itemsize
    if shape is None:
        shape = (n,) if raw and dtype.itemsize > 1 else mv.shape
    shape = _shape(shape)
    if math.prod(shape) != n:
        raise ValueError("Shape does not match buffer length")
    if not mv.c_contiguous:
        if not copy:
            raise BufferError("Borrowing requires a contiguous buffer")
        mv = memoryview(mv.tobytes())
    source = mv.cast("B")
    if dtype == dt.bool_ and any(x > 1 for x in source):
        raise ValueError("Boolean bytes must be 0 or 1")
    if copy:
        values = array(dtype.typecode)
        values.frombytes(source)
        return _leaf(shape, values, requires_grad, dtype)
    storage = Storage(source.cast(dtype.typecode), dtype, external=True)
    return _wrap(_Node(shape, None, requires_grad, dtype=dtype, storage=storage))


def from_numpy(data, *, copy=True, requires_grad=False):
    """Use an array's buffer protocol without importing NumPy."""
    return from_buffer(data, copy=copy, requires_grad=requires_grad)


def _factory_shape(shape):
    return _shape(shape[0] if len(shape) == 1 else shape)


def _factory_device(device, dtype, requires_grad):
    target = Device(device)
    if target != CPU and (requires_grad or dtype not in (dt.float16, dt.float32)):
        raise DeviceError("GPU storage requires untracked float16 or float32 values")
    return target


@overload
def zeros(shape, *more, dtype=dt.float32, requires_grad=False, device: Literal["cpu"] = "cpu") -> Tensor: ...


@overload
def zeros(shape, *more, dtype=dt.float32, requires_grad=False, device: _GPUName) -> DeviceTensor: ...


@overload
def zeros(shape, *more, dtype=dt.float32, requires_grad=False, device: str) -> Tensor | DeviceTensor: ...


def zeros(shape, *more, dtype=dt.float32, requires_grad=False, device="cpu"):
    shape = _factory_shape((shape, *more))
    dtype = dt.DType(dtype)
    target = _factory_device(device, dtype, requires_grad)
    x = _leaf(shape, array(dtype.typecode, [0]) * math.prod(shape), requires_grad, dtype)
    return x if target == CPU else upload(x, target)


@overload
def ones(shape, *more, dtype=dt.float32, requires_grad=False, device: Literal["cpu"] = "cpu") -> Tensor: ...


@overload
def ones(shape, *more, dtype=dt.float32, requires_grad=False, device: _GPUName) -> DeviceTensor: ...


@overload
def ones(shape, *more, dtype=dt.float32, requires_grad=False, device: str) -> Tensor | DeviceTensor: ...


def ones(shape, *more, dtype=dt.float32, requires_grad=False, device="cpu"):
    shape = _factory_shape((shape, *more))
    dtype = dt.DType(dtype)
    target = _factory_device(device, dtype, requires_grad)
    x = _leaf(shape, dt.encode([1], dtype) * math.prod(shape), requires_grad, dtype)
    return x if target == CPU else upload(x, target)


@overload
def randn(*shape, dtype=dt.float32, requires_grad=False, device: Literal["cpu"] = "cpu") -> Tensor: ...


@overload
def randn(*shape, dtype=dt.float32, requires_grad=False, device: _GPUName) -> DeviceTensor: ...


@overload
def randn(*shape, dtype=dt.float32, requires_grad=False, device: str) -> Tensor | DeviceTensor: ...


def randn(*shape, dtype=dt.float32, requires_grad=False, device="cpu"):
    dtype = dt.DType(dtype)
    target = _factory_device(device, dtype, requires_grad)
    if not dtype.is_floating_point:
        raise TypeError("randn needs floating-point storage")
    shape = _factory_shape(shape)
    values = array("f", (_rng.gauss(0.0, 1.0) for _ in range(math.prod(shape))))
    x = _leaf(shape, dt.encode(values, dtype), requires_grad, dtype)
    return x if target == CPU else upload(x, target)
