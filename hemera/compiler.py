"""Specialize lazy tensor graphs to reusable Blood bytecode without retaining tensors."""
from array import array
from collections import Counter, OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from ctypes import c_float
from dataclasses import dataclass
from threading import Lock
from typing import cast

from . import profiler
from .dtypes import float32
from .tensor import (Tensor, _ADD, _CHECKPOINT_DECODER, _DECODER, _EXPERT_PARALLEL, _MEAN,
                     _MEAN_DIM, _MEAN_SQUARE, _MUL, _QUANTIZED_LINEAR, _RSQRT, _SIGMOID, _SUM,
                     _SUM_SQUARE, _SWIGLU, _WEIGHTED_RMS, _compiler, _defer, _lower, _record, get_backend)


@dataclass(frozen=True, slots=True)
class CompileStats:
    """Cumulative counters. Fusion counts include cache hits."""
    plans: int
    hits: int
    misses: int
    evictions: int
    fallbacks: int
    swiglu: int
    weighted_rms: int
    square_reduce: int
    stream_swiglu: int


_EPS = c_float(1e-6).value


def _default_eps(n):
    # The Blood decoder kernel uses exactly this FP32 epsilon. A parameter,
    # external scalar or computed epsilon must keep its own edge in the tape.
    return (not n.shape and not n.op and n.dtype is float32 and not n.track and
            n.values is not None and n.values[0] == _EPS)


def _describe(root):
    # Number slots by first visit, independent of Python identities. Edges
    # distinguish x*x from x*y even if the two inputs have equal signatures.
    nodes, slots, signature = [root], {root: 0}, []
    for node in nodes:
        parents, axis = node.parents, node.axis
        if node.op == _QUANTIZED_LINEAR:
            # Packed codes are embedded in the program. Never cache model data.
            return None
        if node.op == _EXPERT_PARALLEL:
            axis = len(parents), axis[1]
            parents = parents[:2]
        if node.op in (_DECODER, _CHECKPOINT_DECODER):
            axis = axis[:4], len(axis)
        refs = []
        for parent in parents:
            if parent not in slots:
                slots[parent] = len(nodes)
                nodes.append(parent)
            refs.append(slots[parent])
        owned = node.values is not None and not (node.storage and node.storage.external)
        signature.append((node.op, node.shape, node.dtype, node.track, axis, bool(owned),
                          _default_eps(node), tuple(refs)))
    return nodes, slots, (get_backend(), tuple(signature))


def _fusions(nodes):
    uses = Counter(p for node in nodes for p in node.parents)
    rewrites = {}
    for node in nodes:
        if node.dtype is not float32:
            continue
        if node.op in (_SUM, _MEAN):
            square = node.parents[0]
            if (square.op == _MUL and uses[square] == 1 and square.parents[0] is square.parents[1]
                    and square.parents[0].dtype is float32):
                rewrites[node] = (_SUM_SQUARE if node.op == _SUM else _MEAN_SQUARE, (square.parents[0],))
        if node.op != _MUL:
            continue
        unit, weight = node.parents
        if unit.op != _MUL or uses[unit] != 1 or weight.dtype is not float32:
            continue
        x, factor = unit.parents
        if x.dtype is not float32 or uses[factor] != 1:
            continue
        if factor.op == _SIGMOID and factor.parents[0] is x and weight.shape == x.shape:
            rewrites[node] = _SWIGLU, (x, weight)
        if factor.op != _RSQRT or not x.shape or weight.shape != x.shape[-1:]:
            continue
        add = factor.parents[0]
        if add.op != _ADD or uses[add] != 1:
            continue
        avg, eps = add.parents
        if avg.op != _MEAN_DIM or avg.axis != len(x.shape)-1 or uses[avg] != 1 or not _default_eps(eps):
            continue
        square = avg.parents[0]
        if square.op == _MUL and square.parents == (x, x) and uses[square] == 1:
            rewrites[node] = _WEIGHTED_RMS, (x, weight)
    return rewrites


@dataclass(frozen=True, slots=True)
class _Plan:
    program: array
    order: tuple[int, ...]
    projections: tuple[tuple[int, bool], ...]
    jobs: tuple[int, ...]
    seeds: tuple[tuple[int, int], ...]
    fusions: tuple[int, int, int]
    ops: tuple[int, ...]

    def bind(self, nodes):
        program = self.program
        if self.seeds:
            program = program[:]
            for slot, pos in self.seeds:
                seeds = array("Q", nodes[slot].axis[4:])
                program[pos:pos + len(seeds)] = seeds
        return (program, [nodes[i] for i in self.order],
                [(nodes[i], half) for i, half in self.projections], [nodes[i] for i in self.jobs], self.ops)


def _build(nodes, slots, gpu):
    rewrites = _fusions(nodes)
    program, order, projections, jobs, seeds = _lower(nodes[0], gpu, rewrites)
    counts = Counter(code for n, (code, _) in rewrites.items() if n in order)
    return _Plan(program, tuple(slots[n] for n in order), tuple((slots[n], half) for n, half in projections),
                 tuple(slots[n] for n in jobs), tuple((slots[n], pos) for n, pos in seeds),
                 (counts[_SWIGLU], counts[_WEIGHTED_RMS], counts[_SUM_SQUARE] + counts[_MEAN_SQUARE]),
                 tuple(rewrites[n][0] if n in rewrites else n.op for n in order))


class GraphCompiler:
    """A bounded, thread-safe cache of shape-specialized execution plans."""
    def __init__(self, *, max_plans: int = 8):
        if type(max_plans) is not int or max_plans < 1:
            raise ValueError("max_plans must be a positive integer")
        self._limit = max_plans
        self._lock = Lock()
        self._cache = OrderedDict()
        self._hits = self._misses = self._evictions = self._fallbacks = 0
        self._gates = self._norms = self._squares = self._stream_gates = 0

    @contextmanager
    def activate(self):
        """Compile host evaluations and select fused stream kernels within the scope."""
        with _compiler.set(self):
            yield self

    def clear(self) -> None:
        """Release cached plans, preserving cumulative statistics."""
        with self._lock:
            self._cache.clear()

    @property
    def stats(self) -> CompileStats:
        with self._lock:
            return CompileStats(len(self._cache), self._hits, self._misses, self._evictions, self._fallbacks,
                                self._gates, self._norms, self._squares, self._stream_gates)

    def _stream_gate(self):
        with self._lock:
            self._stream_gates += 1

    def _prepare(self, root, gpu):
        with profiler.record_function("graph plan", category="compiler", backend=get_backend()) as fields:
            description = _describe(root)
            if description is None:
                with self._lock:
                    self._fallbacks += 1
                if fields is not None:
                    fields.update(cache="fallback", reason="packed projection")
                return (*_lower(root, gpu)[:4], None)
            nodes, slots, key = description
            with self._lock:
                plan = self._cache.get(key)
                hit = plan is not None
                if plan is None:
                    plan = _build(nodes, slots, gpu)
                    self._cache[key] = plan
                    self._misses += 1
                    if len(self._cache) > self._limit:
                        self._cache.popitem(last=False)
                        self._evictions += 1
                else:
                    self._cache.move_to_end(key)
                    self._hits += 1
                gate, norm, square = plan.fusions
                self._gates += gate
                self._norms += norm
                self._squares += square
            if fields is not None:
                fields.update(cache="hit" if hit else "miss", graph_nodes=len(nodes), instructions=len(plan.order),
                              swiglu=gate, weighted_rms=norm, square_reduce=square)
            return plan.bind(nodes)


class CompiledFunction[**P, R]:
    """Python control flow runs on each call. Only the lowered tensor graph is cached."""
    def __init__(self, fn: Callable[P, R], max_plans: int):
        if not callable(fn):
            raise TypeError("Expected a callable")
        self.__wrapped__ = fn
        self.compiler = GraphCompiler(max_plans=max_plans)

    @property
    def stats(self) -> CompileStats:
        return self.compiler.stats

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.compiler.activate():
            if _record.get() or _defer.get():
                return self.__wrapped__(*args, **kwargs)
            # Defer eager no_grad operations until the inference boundary.
            with _defer.set(True):
                result = self.__wrapped__(*args, **kwargs)
                from .streams import StreamTensor
                if isinstance(result, StreamTensor):
                    return result
                if not isinstance(result, Tensor):
                    raise TypeError("Compiled no_grad functions must return a single host Tensor")
                return cast(R, result.detach())


def compile[**P, R](fn: Callable[P, R], *, max_plans: int = 8) -> CompiledFunction[P, R]:
    """Wrap a tensor function. Plans are compiled on first evaluation, including backward."""
    return CompiledFunction(fn, max_plans)
