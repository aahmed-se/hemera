# Device-aware tensors in Hemera 0.59

A tensor's `.device` identifies the owner of its storage. `hm.backend(...)` selects where Hemera runs matrix products. A training graph can use GPU matrix products while keeping its master parameters, activations, gradients and optimizer state on the CPU.

Use Python 3.15 or newer and the matching 0.59 development wheel. In a source checkout, rebuild with `make inplace` after updating the source.

The examples here use `hm.DeviceTensor`. Use [asynchronous streams](streams.md) to queue transfers and matrix products on `hm.StreamTensor` buffers. Each stream owns its buffers, even if two streams select the same adapter.

## Upload, compute and read back

```python
import hemera as hm

x = hm.tensor([[1, 2], [3, 4]])
w = hm.tensor([[5], [6]])
with x.to("metal") as a, w.to("metal") as b, a @ b as result:
    print(result.device, result.dtype, result.shape)  # metal float32 (2, 1)
    print(result.cpu().tolist())                      # [[17.0], [39.0]]
```

Use `"webgpu"` for the first available WebGPU adapter or `"nvidia:0"` for the first NVIDIA adapter using Vulkan. The WebGPU path needs the optional wgpu package and a working driver. A missing device raises an error. The CPU API never silently downloads a resident tensor.

- `hm.Device("cpu")` and `hm.Device("metal")` address host storage and the default native Metal device.
- `hm.Device("webgpu", 1)` and `"webgpu:1"` select the second adapter in `hm.webgpu.adapters()`. Bare WebGPU selectors default to index zero.
- `"vulkan:N"` and `"nvidia:N"` index the corresponding filtered adapter list. `hm.Device("nvidia:0").resolve()` gives the canonical `webgpu:N` label a tensor reports in this process. Native Metal and WebGPU on the same physical chip have independent allocation owners.
- `hm.plan(..., device="nvidia:1")` can describe remote hardware. `validate()` checks the local index. `validate(require_available=False)` skips discovery.

`hm.upload(x, selector)` is the shape-preserving typed upload. The equivalent `x.to(device=selector)` accepts an optional dtype. The `tensor`, `ones`, `zeros` and `randn` factories accept a device keyword and stage their initial values on the host. The existing `hm.metal.tensor` and `hm.webgpu.tensor` entry points remain available.

Uploads accept untracked floating-point tensors and FP16 or FP32 storage. For a tracked parameter, use `hm.upload(weight.detach(), "metal")` to create an independent copy for manual computation. The upload and download do not record autograd edges. A GPU download via `.cpu()` returns a new FP32 tensor. Use `.to("cpu", dtype=hm.float16)` for an explicit host conversion. To change GPU owner or stored precision, stage the copy explicitly with `.cpu().to(device=..., dtype=...)`. A request for the same placement and dtype returns the existing object, so closing it closes every alias.

## Contracts before dispatch

```python
import hemera as hm

@hm.check_shapes(
    x=hm.Shape("B T K", device="$worker", dtype=hm.float16),
    w=hm.Shape("K N", device="$worker", dtype=hm.float16),
    returns=hm.Shape("B T N", device="$worker", dtype=hm.float32),
)
def project(x: hm.DeviceTensor, w: hm.DeviceTensor) -> hm.DeviceTensor:
    return x @ w

with (hm.ones(2, 3, 4, device="metal", dtype=hm.float16) as x,
      hm.ones(4, 5, device="metal", dtype=hm.float16) as w,
      project(x, w) as y):
    print(y.shape, y.cpu().sum().item())  # (2, 3, 5) 120.0
```

A `$name` binds one allocation owner per call across arguments and returns. Use `device="gpu"` for any live GPU buffer, `device="cpu"` for host storage or a specific device selector for an exact match. An input mismatch raises `ShapeError` before the function executes. Return contracts run after it returns. The checks use metadata only.

Generic annotations also work without explicit patterns. `hm.Tensor[*Dims]` is a CPU tensor, `hm.DeviceTensor[*Dims]` is an explicit GPU buffer, and `hm.metal.MetalTensor[*Dims]` or `hm.webgpu.GPUTensor[*Dims]` constrain the interface. Use `hm.require_same_device(a, b, ...)` for an immediate ownership and liveness check. It returns their common device. A mismatch raises `DeviceError`. Closed and foreign-process buffers raise `RuntimeError`.

Both GPU interfaces support `@`, `matmul` with transpose flags and `addmm_` into a separate FP32 destination. The two inputs must have matching dtypes and rank at least two. Leading batch dimensions broadcast and outputs use FP32. See the [resident SGD example](../examples/resident.py) for a full loop with one final download.

## Lifetime and training

Use a context manager or call `.close()` for early release. `.closed` reports unusable buffers, including buffers inherited from a different process. Explicit GPU buffers cannot be copied or pickled. Transfer a host copy before sending data to another worker.

`parameter.cached_device` reports a live projection cache, if present. The parameter stays on `cpu`. Replacing a parameter after a training update starts a new version with an empty cache. A closed cache is rebuilt on the next eligible projection. The decoder training tape still uses synchronous host callbacks and manual GPU tensors do not implement automatic differentiation.

In Blood, `Storage.residency()` reports the CPU owner and byte count. `MetalTensor.residency()?` verifies the native Metal allocation length and reports its size without a readback. Blood's linear ownership still requires an explicit release. See [native Metal training](../examples/native/resident.blood). WebGPU allocations are owned by Python.
