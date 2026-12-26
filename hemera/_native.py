"""Typed, synchronous calls to the Blood library. No global graph handles."""
import ctypes as ct
import sys
from array import array
from pathlib import Path

_name = {"win32": "hemera.dll", "darwin": "libhemera.dylib"}.get(sys.platform, "libhemera.so")
_path = Path(__file__).with_name(_name)
if not _path.is_file():
    raise ImportError("Build the Blood engine first with 'python3 build_backend.py --inplace', "
                      "or install the Hemera wheel outside the source directory.")
_lib = ct.CDLL(str(_path))
_i, _f, _u, _n = ct.c_int32, ct.c_float, ct.c_uint64, ct.c_size_t
_fs = [ct.POINTER(_f), _n]
_us = [ct.POINTER(_u), _n]
_bytes = [ct.POINTER(ct.c_uint8), _n]
_halves = [ct.POINTER(ct.c_uint16), _n]
for _key, _signature in {
    "hm_gguf_graph": _us * 3,
    "hm_gguf_validate": [_u] * 4 + _bytes,
    "hm_gguf_rows": [_u] * 3 + _bytes + _fs,
    "hm_mesh_part": _us + _fs * 2 + _bytes + _us + _fs + [_f] + _fs,
    "hm_mesh_rebind": _us * 3,
    "hm_mesh_graph": _us * 2 + [_f] + _us,
    "hm_mesh_norm": _fs * 2 + [_f],
    "hm_decode_graph": _us * 3,
    "hm_decode_run": _us,
    "hm_decode_fork": _us * 2 + [_u],
    "hm_decode_store": _us * 2 + [_u],
    "hm_paged_reserve": _us * 2 + [_u] + _us,
    "hm_metal_copy_rows": [_u, _u, _u] + _us,
    "hm_paged_step": [_i] + _us + _fs + _bytes + _us * 3 + _fs * 2,
    "hm_paged_release": _us + [_u, _u],
    "hm_quantize": [_u] * 4 + _fs + _bytes + _fs,
    "hm_dequantize": [_u] + _us + _fs,
    "hm_packed_product": [_u] * 4 + [_i] + _bytes + _fs * 3,
    "hm_arrow_column": _bytes + [_u, _i] + _bytes + _us,
    "hm_arrow_text": _bytes * 2 + _us + _bytes + _us,
    "hm_bpe": _bytes + _us * 3,
    "hm_decoder_memory": _us * 2,
    "hm_resident_plan": _us * 2 + [_i, ct.POINTER(ct.c_uint32), _n],
    "hm_abi": [], "hm_has_metal": [], "hm_has_accelerate": [], "hm_run": [_i] + _us + _fs * 4,
    "hm_stream_swiglu": _fs * 4,
    "hm_run_experts": [_i, _u] + _us + _fs * 4,
    "hm_run_webgpu": [_u] + _us * 2 + _fs * 4,
    "hm_metal_boundary": [_i] + _us + _halves,
    "hm_pack16": [_i] + _fs + _halves,
    "hm_unpack16": [_i] + _halves + _fs,
    "hm_pack_half": _fs + [ct.POINTER(ct.c_uint16), _n],
    "hm_run_metal": _us * 2 + _fs * 4,
    "hm_metal_upload": _us + _fs + [_i] + _us,
    "hm_metal_release": [_u], "hm_metal_read": [_u, _i] + _fs, "hm_metal_write": [_u, _i] + _fs,
    "hm_metal_product": ([_u] + _us) * 2 + [_i, _f, _f] + _us * 2,
    "hm_metal_graph": [_i, _u, _u] + _us + _fs + _us,
    "hm_sgd": _fs * 2 + [_f], "hm_momentum": _fs * 3 + [_f, _f],
    "hm_adamw": _fs * 4 + [_u, _f, _f, _f, _f, _f],
    "hm_muon": _fs * 3 + [_u, _u, _f, _f, _f, _f, _u, _i, _i],
    "hm_weighted_mean": _fs + [ct.POINTER(ct.c_double), _n] + _fs,
    "hm_dropout_mask": _fs + [_f, _u],
    "hm_mm_accelerate": _fs * 3 + [_u, _u, _u],
    "hm_accumulate": _fs * 2,
    "hm_norm2": _fs + [ct.POINTER(ct.c_double), _n],
    "hm_scale_grad": _fs + [_f],
    "hm_clip": _fs + [_f, ct.POINTER(ct.c_double), _n],
    "hm_adam": _fs * 4 + [_u, _f, _f, _f, _f],
    "blood_last_trap_code": [], "blood_thread_enter": [], "blood_thread_leave": [],
}.items():
    _fn = getattr(_lib, _key, None)
    if _fn is None:
        raise ImportError("Incompatible Hemera library. Run python3 build_backend.py --inplace")
    _fn.argtypes, _fn.restype = _signature, _i
_lib.blood_thread_leave.restype = None
_lib.blood_last_trap_msg.argtypes = []
_lib.blood_last_trap_msg.restype = ct.c_char_p
_ERRORS = {
    20: "Invalid Arrow IPC data", 21: "Unsupported Arrow IPC type or compression",
    22: "Missing or ambiguous Arrow column", 23: "Arrow column contains nulls",
    1: "incompatible shape or buffer length", 2: "tensor exceeds 16,777,216 elements",
    3: "unrelated tape", 4: "missing gradient", 5: "loss must have one element",
    11: "Nonfinite generation logits",
    10: "nonfinite value or FP16/BF16 overflow in matrix input",
    6: "backend unavailable", 7: "invalid graph", 8: "invalid optimizer configuration",
}


def _call(fn, *args):
    if _lib.blood_thread_enter():
        raise RuntimeError("Blood could not attach the calling thread")
    try:
        code = fn(*args)
        trap = _lib.blood_last_trap_code()
        if trap:
            message = (_lib.blood_last_trap_msg() or b"").decode(errors="replace")
            raise RuntimeError(f"Blood trap {trap} in {fn.__name__} {message}")
        return code
    finally:
        _lib.blood_thread_leave()


if _call(_lib.hm_abi) != 21:
    raise ImportError("Incompatible Hemera shared library")
HAS_ACCELERATE = bool(_call(_lib.hm_has_accelerate))
HAS_METAL = bool(_call(_lib.hm_has_metal))


def _slice(buf):
    kind = _f if buf.typecode == "f" else _u
    if buf.itemsize != ct.sizeof(kind):
        raise RuntimeError("Unsupported scalar width")
    # A view of element zero pins the whole array for the synchronous call.
    # ctypes passes it by reference for the typed pointer argument.
    return (kind.from_buffer(buf) if buf else None, len(buf))


def _octets(buf):
    return (ct.c_uint8.from_buffer(buf) if len(buf) else None, len(buf))


def arrow_column(src, cursor, file, name):
    out = array("Q", [0]) * 7
    _checked(_lib.hm_arrow_column, *_octets(src), cursor, file, *_octets(name), *_slice(out))
    return out


def arrow_text(name, data, offsets):
    info = array("Q", [0, 0])
    out = bytearray(len(data) + 4 * len(offsets) + len(name) + 1024)
    while True:
        _checked(_lib.hm_arrow_text, *_octets(name), *_octets(data), *_slice(offsets),
                 *_octets(out), *_slice(info))
        if info[0] <= len(out):
            return memoryview(out)[:info[0]], info[1]
        out = bytearray(info[0])


def decoder_memory(cfg, batch, steps, checkpoint):
    dims = array("Q", [cfg.vocab_size, cfg.context_length, cfg.width, cfg.layers, cfg.heads,
                       cfg.kv_heads, cfg.hidden, batch, steps, checkpoint,
                       {"auto": 0, "online": 1, "streaming": 2}[cfg.attention]])
    out = array("Q", [0]) * 6
    _checked(_lib.hm_decoder_memory, *_slice(dims), *_slice(out))
    return out


def bpe(data, merges):
    ids = array("Q", [0]) * len(data)
    size = array("Q", [0])
    _checked(_lib.hm_bpe, *_octets(data), *_slice(merges), *_slice(ids), *_slice(size))
    return ids[:size[0]].tolist()


class PrecisionOverflow(ValueError):
    """A finite-only native conversion rejected its input."""


def _checked(fn, *args):
    code = _call(fn, *args)
    if code == 10:
        raise PrecisionOverflow(_ERRORS[code])
    if code:
        raise ValueError(_ERRORS.get(code, f"Blood error {code}"))


_ZERO = array("f", [0])


def zeros(n):
    return _ZERO * n


def paged_step(backend, layout, weights, codes, segments, tokens, state, pool, count):
    result = zeros(count)
    mode = {"reference": 0, "accelerate": 1, "parallel": 3}[backend]
    _checked(_lib.hm_paged_step, mode, *_slice(layout), *_slice(weights), *_octets(codes),
             *_slice(segments), *_slice(tokens), *_slice(state), *_slice(pool), *_slice(result))
    return result


def paged_reserve(layout, segments, tokens, state):
    candidate = state[:]
    _checked(_lib.hm_paged_reserve, *_slice(layout), *_slice(segments), tokens, *_slice(candidate))
    return candidate


def gguf_graph(layout, buffers):
    plan = array("Q", [0]) * 5
    _checked(_lib.hm_gguf_graph, *_slice(layout), *_slice(buffers), *_slice(plan))
    return plan


def gguf_validate(kind, skip, cols, rows, codes):
    _checked(_lib.hm_gguf_validate, kind, skip, cols, rows, *_octets(codes))


def gguf_rows(kind, skip, cols, codes, rows):
    out = zeros(rows * cols)
    _checked(_lib.hm_gguf_rows, kind, skip, cols, *_octets(codes), *_slice(out))
    return out


def mesh_part(layout, x, weights, codes, requests, pool, eps, count):
    out = zeros(count)
    _checked(_lib.hm_mesh_part, *_slice(layout), *_slice(x), *_slice(weights), *_octets(codes),
             *_slice(requests), *_slice(pool), eps, *_slice(out))
    return out


def mesh_norm(data, gain, eps):
    out = data[:]
    _checked(_lib.hm_mesh_norm, *_slice(out), *_slice(gain), eps)
    return out


def mesh_rebind(plan, original, current):
    _checked(_lib.hm_mesh_rebind, *_slice(plan), *_slice(original), *_slice(current))


def mesh_graph(layout, buffers, eps):
    plan = array("Q", [0]) * 5
    _checked(_lib.hm_mesh_graph, *_slice(layout), *_slice(buffers), eps, *_slice(plan))
    return plan


def decode_graph(layout, buffers):
    plan = array("Q", [0]) * 4
    _checked(_lib.hm_decode_graph, *_slice(layout), *_slice(buffers), *_slice(plan))
    return plan


def decode_run(plan):
    _checked(_lib.hm_decode_run, *_slice(plan))


def decode_fork(buffers, runs, stride):
    _checked(_lib.hm_decode_fork, *_slice(buffers), *_slice(runs), stride)


def decode_store(buffers, rows, stride):
    _checked(_lib.hm_decode_store, *_slice(buffers), *_slice(rows), stride)


def metal_copy_rows(src, dest, cols, rows):
    _checked(_lib.hm_metal_copy_rows, src, dest, cols, *_slice(rows))


def paged_release(state, slots, slot):
    _checked(_lib.hm_paged_release, *_slice(state), slots, slot)


def quantize(rows, cols, kind, block, values):
    codes = bytearray(rows * cols if kind == 0 else (rows * cols + 1) // 2)
    scales = zeros(rows * ((cols + block - 1) // block))
    _checked(_lib.hm_quantize, rows, cols, kind, block, *_slice(values), *_octets(codes), *_slice(scales))
    return bytes(codes), scales.tobytes()


def packed_product(tokens, width, source, kind, block, adjoint, values, words, scales):
    rows, cols = (source, width) if adjoint else (width, source)
    length = rows * cols if kind == 0 else (rows * cols + 1) // 2
    codes = memoryview(words).cast("B")[:length]
    result = zeros(tokens * width)
    _checked(_lib.hm_packed_product, rows, cols, kind, block, int(adjoint),
             *_octets(codes), *_slice(scales), *_slice(values), *_slice(result))
    return result


def dequantize(rows, cols, program):
    values = zeros(rows * cols)
    _checked(_lib.hm_dequantize, rows, *_slice(program), *_slice(values))
    return values


_Exchange = ct.CFUNCTYPE(_i, _u, _i, *([ct.c_void_p, _n] * 3))


def _run_experts(backend, jobs, program, buffers):
    from contextlib import ExitStack
    failure = []

    def exchange(index, reverse, counts, nc, src, n, dest, m):
        try:
            if n != m or reverse not in (0, 1):
                raise ValueError("Invalid expert exchange")
            rows = tuple(array("Q", ct.string_at(counts, nc * 8))) if nc else ()
            # No borrowed pointer escapes the callback, even on a worker error.
            data = array("f")
            data.frombytes(ct.memoryview_at(src, n * 4, readonly=True))
            out = jobs[index].exchange(bool(reverse), rows, data)
            if out.typecode != "f" or len(out) != n:
                raise ValueError("Invalid expert result")
            ct.memmove(dest, out.buffer_info()[0], n * 4)
            return 0
        except BaseException as exc:
            failure.append(exc)
            return 1

    callback = _Exchange(exchange)
    mode = {"reference": 0, "accelerate": 1, "parallel": 3}[backend]
    # Serialize evaluations sharing a parameter cache, including their reverse passes.
    with ExitStack() as stack:
        for group in sorted({job.group for job in jobs}, key=id):
            stack.enter_context(group._lock)
            group._check()
        code = _call(_lib.hm_run_experts, mode, ct.cast(callback, ct.c_void_p).value,
                     *_slice(program), *buffers)
    if failure:
        raise failure[0]
    if code:
        raise ValueError(_ERRORS.get(code, f"Blood error {code}"))


def evaluate(program, inputs, count, backward, backend, seed=None, residents=(), *, workspace=None, experts=()):
    out = zeros(count)
    grad = workspace if workspace is not None else zeros(len(inputs) if backward else 0)
    buffers = (*_slice(inputs), *_slice(seed if seed is not None else zeros(0)), *_slice(out), *_slice(grad))
    if experts:
        _run_experts(backend, experts, program, buffers)
    elif backend in ("webgpu", "nvidia", "vulkan"):
        from .webgpu import _evaluate
        _evaluate(backend, program, residents, buffers)
    elif residents:
        handles = array("Q", (obj._handle() for obj in residents))
        _checked(_lib.hm_run_metal, *_slice(program), *_slice(handles), *buffers)
    else:
        _checked(_lib.hm_run, {"reference": 0, "accelerate": 1, "metal": 2, "parallel": 3}[backend], *_slice(program), *buffers)
    return out, grad


def sgd(values, grad, lr, velocity=None, momentum=0.0):
    if velocity is None:
        _checked(_lib.hm_sgd, *_slice(values), *_slice(grad), lr)
    else:
        _checked(_lib.hm_momentum, *_slice(values), *_slice(grad), *_slice(velocity), lr, momentum)


def muon(values, grad, velocity, shape, opt, backend):
    flags = int(opt.nesterov) | (int(opt.adjust_lr_fn == "match_rms_adamw") << 1)
    mode = {"parallel": 3, "accelerate": 1}.get(backend, 0)
    _checked(_lib.hm_muon, *_slice(values), *_slice(grad), *_slice(velocity), *shape,
             opt.lr, opt.momentum, opt.weight_decay, opt.eps, opt.ns_steps, flags, mode)


def adam(values, grad, lr, first, second, step, betas, eps):
    _checked(_lib.hm_adam, *_slice(values), *_slice(grad), *_slice(first), *_slice(second),
             step, lr, *betas, eps)


def adamw(values, grad, lr, first, second, step, betas, eps, decay):
    _checked(_lib.hm_adamw, *_slice(values), *_slice(grad), *_slice(first), *_slice(second),
             step, lr, decay, *betas, eps)


def dropout_mask(n, probability, seed):
    out = zeros(n)
    _checked(_lib.hm_dropout_mask, *_slice(out), probability, seed)
    return out


def norm2(grad):
    result = ct.c_double()
    _checked(_lib.hm_norm2, *_slice(grad), ct.byref(result), 1)
    return result.value


def scale_grad(grad, factor):
    _checked(_lib.hm_scale_grad, *_slice(grad), factor)


def clip(grad, limit):
    norm = ct.c_double()
    _checked(_lib.hm_clip, *_slice(grad), limit, ct.byref(norm), 1)
    return norm.value


def resident_plan(left, right, flags):
    # Six header words followed by one extent and two strides per batch axis.
    words = array("I", [0]) * (3 * max(len(left), len(right)))
    _checked(_lib.hm_resident_plan, *_slice(array("Q", left)), *_slice(array("Q", right)), flags,
             (ct.c_uint32 * len(words)).from_buffer(words), len(words))
    return words


def metal_upload(shape, values, half):
    handle = array("Q", [0])
    _checked(_lib.hm_metal_upload, *_slice(array("Q", shape)), *_slice(values), half, *_slice(handle))
    return handle[0]


def metal_release(handle):
    _checked(_lib.hm_metal_release, handle)


def metal_write(handle, values, half):
    _checked(_lib.hm_metal_write, handle, half, *_slice(values))


def metal_boundary(handle, data, *, write):
    raw = array("Q", [handle])
    _checked(_lib.hm_metal_boundary, int(write), *_slice(raw), ct.c_uint16.from_buffer(data), len(data))
    return raw[0]


def metal_read(handle, count, half):
    values = zeros(count)
    _checked(_lib.hm_metal_read, handle, half, *_slice(values))
    return values


def stream_swiglu(gate, other, seed=None):
    result = zeros(len(gate))
    _checked(_lib.hm_stream_swiglu, *_slice(gate), *_slice(other),
             *_slice(seed if seed is not None else zeros(0)), *_slice(result))
    return result


def metal_graph(op, rows, cols, buffers, params, dest=0):
    handle = array("Q", [dest])
    _checked(_lib.hm_metal_graph, op, rows, cols, *_slice(array("Q", buffers)),
             *_slice(array("f", params)), *_slice(handle))
    return handle[0]


def metal_product(a, ad, b, bd, flags, alpha, beta, shape, dest):
    handle = array("Q", [dest])
    _checked(_lib.hm_metal_product, a, *_slice(array("Q", ad)), b, *_slice(array("Q", bd)),
             flags, alpha, beta, *_slice(array("Q", shape)), *_slice(handle))
    return handle[0]


def weighted_mean(values, weights, out):
    coeffs = (ct.c_double * len(weights))(*weights)
    _checked(_lib.hm_weighted_mean, *_slice(values), coeffs, len(weights), *_slice(out))


def pack16(data, bfloat):
    out = array("H", [0]) * len(data)
    _checked(_lib.hm_pack16, bfloat, *_slice(data), ct.c_uint16.from_buffer(out), len(out))
    return out


def unpack16(data, bfloat):
    out = zeros(len(data))
    _checked(_lib.hm_unpack16, bfloat, ct.c_uint16.from_buffer(data), len(data), *_slice(out))
    return out


def pack_half(data):
    packed = array("H", [0]) * (len(data) + len(data) % 2)
    _checked(_lib.hm_pack_half, *_slice(data), (ct.c_uint16 * len(packed)).from_buffer(packed), len(packed))
    return packed


def accumulate(grad, delta, start=None):
    if start is None:
        _checked(_lib.hm_accumulate, *_slice(grad), *_slice(delta))
        return
    if not 0 <= start <= len(delta) - len(grad) or delta.typecode != "f":
        raise ValueError("Invalid gradient range")
    _checked(_lib.hm_accumulate, *_slice(grad), _f.from_buffer(delta, start * 4), len(grad))


def mm_accelerate(a, b, m, k, n):
    result = zeros(m * n)
    _checked(_lib.hm_mm_accelerate, *_slice(a), *_slice(b), *_slice(result), m, k, n)
    return result
