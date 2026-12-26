# Training on CPU and GPU

Use [`hm.plan`](planning.md) to check tensor sizes and host, device or unified memory budgets before training. A plan can target a remote machine without initializing a GPU.

Hemera supports CUDA-free GPU execution, mixed-precision matrix inputs, streaming attention and synchronous data parallelism. In the general mini-GPT trainer, the host tape, FP32 master parameters, normalization, attention, loss and AdamW run in Blood on the CPU. GPU backends handle matrix products. Each worker holds a whole model and optimizer. Plan memory for both the host and device copies.

The [resident training example](resident-training.md) uses a smaller decoder and a separate FP32 stream tape. Its full forward pass, gradients and optimizer buffers stay on the selected device. The host controls graph traversal and schedules the work.

For manual pipelines, [asynchronous streams](streams.md) queue transfers and products with dependency tracking. Try `python3 -m examples.pipeline --device metal` on a supported Mac. The example reuses two pairs of buffers across batches.

## CPU execution

The default `reference` layer is single-threaded. The optional `parallel` backend uses Blood's CPU pool for sufficiently large shared matrix products. Both support decoder activation checkpointing. Apple systems can also choose `accelerate`. See [pretraining](pretraining.md) for selection and limits.

## NVIDIA via Vulkan

Use a machine with an NVIDIA GPU exposed through a [Vulkan-capable driver](https://developer.nvidia.com/vulkan-driver) and a working Vulkan loader. The optional [wgpu backend](https://wgpu-py.readthedocs.io/en/stable/backends.html) compiles the [matrix shader](../hemera/matmul.wgsl). Hemera requires no CUDA SDK, cuBLAS, cuDNN or NCCL. The device path uses a synchronous Blood callback to wgpu in Python. A standalone Blood executable has the reference, parallel, Accelerate and Metal providers.

With Python 3.15 or newer, install the Linux x86-64 glibc wheel outside the checkout. The optional extra downloads wgpu and its dependencies. The base wheel can run without them.

```sh
python3 -m pip install './hemera_blood-0.9.0-py315-none-linux_x86_64.whl[webgpu]'
python3 -m hemera.gpu_check --backend nvidia
```

The check prints the device, driver API and vendor ID, then compares the loss, gradient norm, gradients and updated weights of a tiny decoder against the reference for FP32 and FP16 inputs. NVIDIA hardware has not been tested for this release. See [verification](CHECKS.md).

For a source build on the training host, use Blood 0.0.22. Run the following in the checkout, which includes the examples.

```sh
python3 -m pip install 'wgpu>=0.33,<0.34'
python3 build_backend.py --inplace
python3 -m hemera.gpu_check --backend nvidia
python3 -m examples.train_lm --backend nvidia --precision float16
python3 -m examples.resident --backend nvidia
```

Use `make wheel-linux-x64` with Blood, Zig and LLVM to build the Linux x86-64 glibc wheel. See the [build guide](build.md) for the other targets. Check the platform before installing a wheel.

### Select a device

```python
import hemera as hm

print(hm.available_backends())
print(hm.webgpu.adapters("nvidia"))
with hm.backend("nvidia", device=0), hm.autocast():
    x = hm.ones(32, 16, requires_grad=True)
    y = x @ hm.ones(16, 8)
    print(y.mean().backward_and_item())
```

| Backend | Selection |
|---|---|
| `reference` | Pure Blood on CPU, the default |
| `accelerate` | Apple's CPU BLAS |
| `metal` | Apple Metal Performance Shaders from Blood |
| `webgpu` | A discrete or integrated GPU enumerated by wgpu |
| `vulkan` | A WebGPU hardware adapter using Vulkan |
| `nvidia` | Vulkan plus NVIDIA vendor ID `0x10de` |

A missing adapter is an error. Check [adapter enumeration](https://wgpu-py.readthedocs.io/en/stable/generated/wgpu.GPU.html) in the training process. Indices refer to the filtered backend list and may differ from other device tools. A headless machine or container must expose the GPU and Vulkan driver to that process.

## What stays on the GPU

Python training graphs recognize `x @ weight.T` with a tracked two-dimensional leaf and matrix or batched input. This includes decoder projections and the tied vocabulary head. Hemera uploads the weight once and reuses it across microbatches. Replacing a parameter after an optimizer step or checkpoint load starts a new cache. Switching precision or device changes the cached copy. FP32 can also reuse it for the input gradient. The tape still receives FP32 host values and reads activation results back after each matrix product. Eager `no_grad()` materializes each operation separately.

For manual computation, use explicit resident tensors. The [Python example](../examples/resident.py) learns a linear map using only device products and updates between the initial upload and final download. The [Blood example](../examples/native/resident.blood) uses linear ownership and explicit release on Metal.

```python
from functools import partial
import hemera as hm

upload = partial(hm.webgpu.tensor, backend="nvidia", device=0)
with upload([[1, 2]]) as x, upload([[3], [4]]) as w, x @ w as y:
    y.addmm_(x, w, alpha=-0.25)
    print(y.cpu().item())  # 8.25
```

Use `hm.metal.tensor` for native Metal or the common [device tensor API](devices.md) for either backend. Both support batched broadcasting, matching FP16 or FP32 operands, FP32 results, transpose flags and `dest.addmm_(a, b, alpha=..., beta=...)` for a separate FP32 destination. Explicit buffers use manual differentiation. Detach a tracked host tensor before upload. Keep buffers in one process and use `with` or `close()` for early release.

## Precision policy

`with hm.autocast():` records FP16 matrix inputs when building a graph. An inner `hm.autocast(enabled=False)` restores full precision temporarily. In Blood use `Tape.new(true)` for a mixed tape. All regular host tensors stay FP32. Inputs that cannot narrow to finite FP16 values raise an error. CPU reference and Accelerate simulate FP16 input rounding. Metal uses FP16 MPS matrices. WebGPU packs pairs of halves and unpacks them into FP32 for tiled multiply and accumulation. This path makes no Tensor Core or speedup guarantee.

The reverse pass uses FP32 upstream gradients and FP32 products with the rounded forward operands. Master weights and optimizer slots stay FP32. This policy has no dynamic loss scaler. Disable autocast for finite-difference gradient checks because FP16 rounding is discontinuous.

## Attention memory

On CPU, `nn.scaled_dot_product_attention` uses blocks of up to 32 query rows for eligible inputs without a padding mask. For causal attention, each block multiplies only the keys visible to its last query and masks later positions within each row. Other shapes and padded inputs stream one row at a time. Native `Tape.attention` defaults to one row. Use `Tape.tiled()` to enable the same block selection in Blood. The stable softmax subtracts the row maximum and backward recomputes the probabilities. The score scratch space is linear in key length. Arithmetic remains quadratic for full self-attention. Broadcast batch and group axes, different value widths, causal masking and binary padding masks are supported. Fully hidden rows yield zero output and zero gradient.

Use `implementation="dense"` in Python to compare results. Requesting weights from `MultiheadAttention` uses the dense path. Set `need_weights=False` for streaming. Both paths still impose the per-tensor limit of 16,777,216 elements.

## Synchronous data parallelism

```sh
python3 -m examples.train_lm --world-size 2 --precision float16
python3 -m examples.train_lm --backend nvidia --world-size 2 --device-index 0 --precision float16
```

The second command requires two NVIDIA Vulkan adapters. WebGPU workers take consecutive device indices beginning at `--device-index`. Native Metal workers share the default GPU. More workers can slow down small jobs. Each rank samples its own deterministic batch indices and dropout stream. The example averages gradients after local accumulation, then clips the global gradient and runs AdamW on each replica. Only rank zero writes the checkpoint and generates text. Keep worker count, execution options and data unchanged for reproducible resume.

For your own script, define a module-level function `worker(group, ...)` and call `hm.distributed.run(worker, ..., world_size=2)` under the Python main guard. Use `group.broadcast_parameters(model)` before the first step. Initialize optimizer state consistently. After backward call `group.average_gradients(model, weight=valid_tokens)` for local mean losses, then clip and update. The default weight is one for equal-sized batches. `group.mean(value, weight=...)` reports a weighted scalar.

Local workers communicate over private socket pairs. To connect externally launched processes, supply already connected, authenticated byte streams to `ProcessGroup(rank, world_size, streams, timeout=60)`. Rank zero takes one ordered stream for each other rank, each peer takes one stream to zero. All ranks must have the same byte order, named shapes, gradient presence and collective order. The group performs no network discovery, authentication or encryption. It owns and closes the streams. A failed collective invalidates the group. Resume from a checkpoint after a worker failure.

The coordinator combines chunks of up to 65,536 FP32 values per rank using FP64 arithmetic in Blood. Transfers go through host memory. This is a centralized reduction with no optimizer sharding, direct GPU networking or fault recovery. Tests cover local processes only.
