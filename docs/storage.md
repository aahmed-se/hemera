# Typed storage and views

Use Python 3.15+ and Blood 0.0.22. Run `make inplace` after updating from 0.9.0.
The typed storage build needs two additional exports from the native library.

## Own a buffer or borrow it

```python
from array import array
import hemera as hm

source = array("f", [1, 2, 3, 4, 5, 6])
x = hm.from_buffer(source, shape=(2, 3), copy=False)
column = x[:, 1]
assert column.shares_storage(x)
assert column.strides == (3,) and column.storage_offset == 1
assert column.nbytes == 8 and column.storage_nbytes == 24
source[1] = 8
assert column.tolist() == [8, 5]

owned = hm.tensor(x)
assert not owned.shares_storage(x)
assert memoryview(owned).readonly
```

- `tensor(data)` creates independent storage. Python lists default to FP32. Passing a Hemera tensor preserves its dtype unless overridden.
- `from_buffer` and `from_numpy` copy by default. Both infer supported native-endian formats. Use `dtype=` with a raw byte buffer to specify its element encoding. A typed input must match the requested format. For conversion use `to(dtype)`.
- `copy=False` pins the exporter, including a memory map, for the lifetime of the storage. Resizing or closing the exporter may fail while any views are alive. Strided imports require a copy. Avoid concurrent writes. Backward rejects changed borrowed inputs after evaluating the same loss. Evaluating a borrowed graph can retain a snapshot of those inputs for this check.
- `memoryview(x)` exports contiguous, stored FP32, integer and Boolean tensors as read-only buffers. `x.numpy()` makes an independent array if NumPy is installed. `x.numpy(copy=False)` shares compatible storage, including strided views, read-only. BF16 requires conversion to FP32 for NumPy.
- `hm.profile_storage()` counts newly owned and borrowed tensor bytes, view creations and bytes packed for the tape. These are cumulative counts in the Python context. They exclude native scratch space, gradients, allocator overhead and temporary conversions. Run `python3 -m benchmarks.storage` to measure input construction separately from training.

## Layouts and gradients

```python
import hemera as hm

x = hm.tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
assert x.T.shares_storage(x)
assert x.view(6).shares_storage(x)
assert x[:, ::-1].strides == (3, -1)
loss = x[:, 1:].sum() + x[:, ::-2].sum()
loss.backward()
assert x.grad.tolist() == [[1, 1, 2], [1, 1, 2]]
```

A materialized tensor can share its backing store with a transpose, a basic slice, an integer index, or a contiguous reshape. Steps and offsets count elements. Ellipses and inserted axes are supported. Empty axes and advanced indexing are unsupported. `view` refuses reshapes requiring a copy. Use `reshape` to allow materialization or `contiguous()` to request a dense layout. `clone()` preserves gradient flow. `detach()` takes an independent snapshot.

An unevaluated expression has no shareable buffer. A view of a tracked tensor records a differentiable operation. The current Python-to-Blood execution path still packs the operands and materializes dense FP32 tape nodes. The storage sharing guarantee covers the CPU view itself, not every subsequent operation.

## Dtypes and training

| Storage | Uses |
|---|---|
| `hm.float32` | Default math, optimizer calculations, reductions and gradients |
| `hm.float16`, `hm.bfloat16` | Two bytes per element. Cast to FP32 for computation. Round back only on explicit conversion or parameter writeback |
| `hm.int32`, `hm.int64`, `hm.uint8` | Discrete IDs and loss targets. Same-type integer addition, subtraction and multiplication use checked outputs. Integer sums produce int64 |
| `hm.bool` | Masks with one byte per value. Sums count true entries |

```python
import hemera as hm

@hm.check_shapes(ids=hm.Shape("batch time", dtype=hm.int32))
def embed(ids):
    return table.gather_rows(ids)

table = hm.randn(16, 8, requires_grad=True)
ids = hm.tensor([[1, 5, 1]], dtype=hm.int32)
with hm.autocast(hm.bfloat16):
    y = embed(ids) @ hm.ones(8, 4)
assert y.dtype == hm.float32
y.sum().backward()
assert table.grad.dtype == hm.float32
```

Only floating-point tensors can require gradients. Floating operations produce FP32. Integer division, matrix multiplication and mixed integer/float arithmetic require explicit conversion. Integer values stay exact in storage. The current FP32 tape rejects discrete IDs outside ±16,777,216 before conversion. Legacy FP32 IDs and masks are still accepted. `ByteCorpus.batch` now returns int32 IDs.

`autocast` rounds matrix operands to the chosen 16-bit precision. BF16 uses round-to-nearest with ties to even. Accumulation and gradients stay FP32. This models mixed precision without requiring a BF16 hardware kernel. Very small updates to 16-bit parameters may round away. For training, prefer FP32 parameters with autocast. Python checkpoints containing non-FP32 types use version 2. All-FP32 files keep the version 1 format shared with native Blood.

## CPU DLPack

Use `hm.from_dlpack(producer)` to borrow compact CPU tensors or `copy=True` to take independent storage. Pass a detached, contiguous Hemera tensor to another library's `from_dlpack`. Consumers may mutate shared data. Only exchange capsules with trusted producers in the same process. Each capsule can be consumed once. A non-contiguous producer must materialize its data before import. Exporting an expression, read-only buffer, offset or non-contiguous layout requires a copy. GPU capsules are unsupported.

## Native Blood

```blood
let tokens = hemera.Storage.Int32([0i32, 1i32, 2i32, 3i32, 0i32])
let row = hemera.Layout.dense([1, 5])?
let inputs = row.slice(1, 0, 4)?
let targets = row.slice(1, 1, 4)?
let t = hemera.Tape.new()
let ids = t.from_storage(inputs, tokens)?
let labels = t.from_storage(targets, tokens)?
```

The typed owner and its layouts are independent. Layouts validate bounds and support positive-step slicing, swapping axes, and contiguous reshape. `Tape.from_storage` checks capacity and copies the selected values to the tape. `Tape.slice` records a differentiable slice with optional reversal. `Tape.round16` records a precision conversion with an FP32 adjoint. See the [native language model](../examples/native/language.blood) for the complete training loop.
