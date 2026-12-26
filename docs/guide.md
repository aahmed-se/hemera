# Hemera user guide

See [tensor parallel inference](tensor-parallel.md) and [Hugging Face import](huggingface.md) for larger sharded model snapshots.

For indexed datasets, gradient accumulation, schedules, checkpointing and the parallel CPU backend, see [resumable training](pretraining.md).

For [mixed precision and online attention](precision.md), start with the CPU trainer. For device-resident training on Metal and WebGPU, see the [resident decoder and stream optimizers](resident-training.md).

See the [language model training guide](language-models.md) for decoder configuration, training and generation.

See [typed storage and views](storage.md) and [streaming data and weights](streaming.md) for the development build. Use `make inplace` to rebuild the native engine before importing the Python package.

## Start with the wheel

On Apple Silicon with macOS 15 or later and a native Python 3.15+ interpreter, run these commands in the directory containing the wheel, outside the source checkout.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index ./hemera_blood-0.9.0-py315-none-macosx_15_0_arm64.whl
python -c 'import hemera as hm; print(hm.__version__, hm.available_backends())'
```

Try a gradient with a repeated operand. The graph must count both uses of `x` in the square, plus the direct path through the addition.

```python
import hemera as hm

x = hm.tensor([2, 3], requires_grad=True)
loss = (x * x + x).sum()
loss.backward()
print(loss.item())       # 18.0
print(x.grad.tolist())   # [5.0, 7.0]
```

## Catch shape errors at the call boundary

`Tensor[*Dims]` is a variadic generic. The `py.typed` marker lets a type checker use declared dimensions. A shared type parameter means the corresponding axes must have equal lengths. Use `Literal[3]` for a fixed size, `int` for an unconstrained axis, `*Batch` for zero or more leading axes, and `Tensor[()]` for a scalar.

```python
from typing import Literal
from hemera import Tensor, check_shapes, ones

@check_shapes
def project[*Batch, K, N](x: Tensor[*Batch, K], w: Tensor[K, N]) -> Tensor[*Batch, N]:
    return x @ w

@check_shapes
def rgb[B, H, W](x: Tensor[B, Literal[3], H, W]) -> Tensor[B, Literal[3], H, W]:
    return x.relu()

print(project(ones(2, 3, 4), ones(4, 8)).shape)  # (2, 3, 8)
```

Calling `project(ones(2, 3, 4), ones(5, 8))` raises `ShapeError` before the function runs. The message identifies both ends of the mismatch.

```text
project argument 'w' axis 0 (K) expected 4 from project argument 'x' axis 2, got 5 in shape (5, 8)
```

Pyright can detect contradictions when dimensions are statically declared, such as incompatible `Literal` arguments. Sizes read from data, untyped factories and general tensor expressions require runtime checks. The decorator binds dimensions afresh for every call, inspects only shape metadata and checks the returned tensor or tuple. Annotations alone do not activate runtime validation.

For existing code, named patterns express the same runtime checks. Each `_` matches any single axis independently. `...` matches any number of axes. A named group such as `*batch` must match wherever it recurs. Each tensor can have one variable-rank group.

```python
from hemera import check_shapes

@check_shapes(x="*batch tokens features", bias="features", returns="*batch tokens features")
def add_bias(x, bias):
    return x + bias
```

You can also annotate a parameter as `Annotated[Tensor, Shape("batch 3 height width")]` using `typing.Annotated` and `hemera.Shape`. Declared equalities are strict even when arithmetic would broadcast. Ordinary arithmetic retains singleton broadcasting.

For explicit GPU operations, use `DeviceTensor[*Dims]` and [device contracts](devices.md). For [asynchronous execution](streams.md), use `StreamTensor[*Dims]`. The same decorator checks shape, dtype and placement without reading tensor values.

## Work with batches and check gradients

The last two axes hold matrix rows and columns. Earlier dimensions broadcast, so a single weight matrix can serve every batch. A vector on the left acts as one row, a vector on the right as one column. Two vectors produce a scalar.

```python
import hemera as hm

x = hm.tensor([[[1, 2]], [[3, 4]]], requires_grad=True)
w = hm.tensor([[2], [-1]], requires_grad=True)
assert hm.gradcheck(lambda a, b: a @ b, (x, w))
out = x @ w                       # shape (2, 1, 1)
out.backward([[[1]], [[2]]])       # supply one weight per output
print(w.grad.tolist())             # [[7.0], [10.0]]
print(out.mean(dim=(0, 1)).tolist())  # [1.0]
```

`hm.autograd.gradcheck` compares the full Jacobian of a function returning one tensor against central differences. It checks each argument with `requires_grad=True` independently. It preserves accumulated gradients, including those of parameters captured by the function. Use a deterministic function and small inputs away from kinks. Defaults are `eps=0.002`, `atol=0.002`, `rtol=0.01`. Mismatches raise an error identifying the input and output coordinates. Set `raise_exception=False` to return a boolean on mismatch. The reverse-mode Jacobian takes memory proportional to the number of tracked input elements times output elements.

## Train a model

```python
import hemera as hm
from hemera import nn

hm.manual_seed(42)
x = hm.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = hm.tensor([[0], [1], [1], [0]])
net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
opt = hm.optim.Adam(net.parameters(), lr=0.03)

for step in range(200):
    opt.zero_grad()
    loss = nn.mse_loss(net(x), y)
    loss.backward()
    opt.step()

with hm.no_grad():
    print(net(x).tolist())
```

## Choose a backend

Check `hm.available_backends()` and put evaluation inside `with hm.backend("metal"):` or `with hm.backend("accelerate"):`. The default is `"reference"`. Backend selection is local to the execution context. Unsupported backends raise a clear error.

On compatible Macs, [Metal Performance Shaders](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication) runs the forward and backward matrix products on the GPU, including decoder projections. The Python training graph reuses Metal buffers for linear weights between updates. Other inputs and outputs cross the host boundary synchronously. Streaming attention, normalization, reductions and AdamW run on the CPU. Accelerate uses CPU BLAS and vForce. In FP32 the built-in tied decoder can send the complete model to the Blood tape in one graph instruction on either CPU backend. The tape still tracks each parameter, records dropout seeds and supports repeated backward calls. Padding masks, untied heads, autocast and customized layers use the ordinary module path. See the [CPU benchmarks](../benchmarks/) for timing and numerical checks.

When updating an existing checkout, run `make inplace` to refresh the shared library. Custom native `Compute` layers now supply `exp(mut dst: [f32], src: [f32]) fails { Error }` in addition to `gemm`. Each destination element is the exponential of the corresponding input element. See [execution](execution.md) for FP16, persistent buffers and parallel workers.

## Data, checkpoints and image models

`TensorDataset(x, y)` aligns tensors by their first dimension. Batches contain detached copies. The loader shuffles from a seed and epoch number, keeps a final partial batch unless `drop_last=True`, and advances the epoch on iteration. Use a fixed seed and `set_epoch` to reproduce the order.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import hemera as hm
from hemera import nn

dataset = hm.TensorDataset(hm.randn(6, 1, 8, 8), [0, 1, 0, 1, 0, 1])
loader = hm.DataLoader(dataset, batch_size=2, shuffle=True, seed=7)
model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(),
                      nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 2))
opt = hm.optim.Adam(model.parameters())
for images, labels in loader:
    opt.zero_grad()
    nn.cross_entropy(model(images), labels).backward()
    opt.step()

with TemporaryDirectory() as directory:
    path = Path(directory, "training.json")
    hm.save_checkpoint(path, model, opt, epoch=loader.epoch)
    loader.set_epoch(hm.load_checkpoint(path, model, opt))
```

Training snapshots store the next epoch, parameters, optimizer settings, moments or velocities, and Adam step counts. Restore into the same architecture with the same optimizer class and parameter order. Resume at an epoch boundary with the original loader seed. Training snapshots also record the Hemera RNG for dropout and the configuration of a `CausalLM`. They do not include a partially consumed iterator, input text, or external random number generators.

Use `hm.save(model.state_dict(), path)` and `model.load_state_dict(hm.load(path))` for portable model weights. Version 1 JSON holds names, shapes and finite float32 values. Python writes version 2 for mixed storage types, including an explicit dtype on non-FP32 entries. It is intended for small models. Native `Checkpoint.encode` and `Checkpoint.decode` support the version 1 model-only format. Python training snapshots add optimizer fields. Native `Sequential` numbers each activation as its own Python layer, so equivalent architectures share parameter keys.

Image tensors use [batch, channels, height, width] and filters use [out, in, kernel, kernel]. Kernels are square. Stride and zero padding are scalar. Max pooling routes ties to the first maximum and ignores padded cells. Average pooling counts the padding in its divisor. Convolution materializes patches, so the per-tensor limit also applies to that temporary.

## Transformer layers

`nn.Embedding` accepts integral-valued IDs. Repeated IDs accumulate gradients. `nn.MultiheadAttention` defaults to [batch, tokens, features] and returns output plus head-averaged weights, or `None` for weights when `need_weights=False`. `is_causal=True` blocks attention to future tokens. The post-norm encoder uses two residual connections and a ReLU feed-forward network. Pass a binary [batch, keys] tensor as `key_padding_mask` to block padded keys. The causal decoder supports residual dropout. The native `EncoderLayer` uses non-affine normalization, while the Python layer has trainable normalization weights and biases.

```python
import hemera as hm
from hemera import nn

x = nn.Embedding(10, 8)([[2, 3, 2], [1, 0, 4]])
layer = nn.TransformerEncoderLayer(d_model=8, nhead=2)
print(layer(x, is_causal=True).shape)  # (2, 3, 8)
```

When the wheel is installed, run the example files directly from the unpacked source directory with the same Python interpreter.

```sh
python examples/xor.py
python examples/xor.py accelerate
python examples/classify.py
python examples/batched.py
python examples/typed.py
python examples/vision.py
python examples/transformer.py metal  # on a Mac with Metal available
```

## Use Blood directly

Install [Blood 0.0.22](https://github.com/anomalyco/blood/releases/tag/v0.0.22) and its native compiler prerequisites. From this source directory, `blood run` checks a shared weight numerically and trains identical XOR classifiers with momentum SGD and Adam. See [demo.blood](../examples/native/demo.blood) for the complete training loop. Python is optional.

```sh
blood check
blood test
blood run
```

Create a fresh tape for each step. Keep the model and optimizer outside the loop. Bind once per step and reuse that binding to share parameters across forward passes. A successful update makes earlier bindings stale. An optimizer belongs to one model with a fixed layer layout. The example below checks a gradient on the first batch and then trains a two-class network.

```blood
namespace client

pub fn main() fails { hemera.Error } {
    provide { hemera.Reference, std.sys.SystemStdio } {
        let model = hemera.Sequential.new()
        model.add(hemera.Linear.new(2, 4, 12)?, .Tanh)?
        model.add(hemera.Linear.new(4, 2, 17)?)?
        let opt = hemera.Optimizer.adam(0.03f32)?
        for step in 0..101 {
            let t = hemera.Tape.new()
            let x = t.nd([2, 2], [1.0f32, 0.0f32, 0.0f32, 1.0f32])?
            let bound = model.bind(mut t)?
            let logits = bound.forward(mut t, x)?
            let loss = t.cross_entropy_ids(logits, [0, 1])?
            if step == 0 && !t.gradcheck(loss, x)? { fail hemera.Error.InvalidCheck }
            if step % 100 == 0 {
                let value = t.item(loss)?
                std.sys.Stdio.eprintln("step $step   loss $value")
            }
            t.backward(loss)?
            opt.step(mut model, t, bound)?
        }
    }
}
```

To run this as a second package, make sibling folders `client/` and `hemera/` in a new workspace. Copy `native/`, `examples/native/` and `package.blood` into `hemera/`, preserving their relative paths. Move the toolchain pin from the manifest to the workspace file. Put the code above in `client/main.blood`.

```blood
// workspace.blood
Workspace { members: ["hemera", "client"], toolchain: "0.0.22" }
```

```blood
// client/package.blood
Package {
    name: "client"
    entry: "client.main"
    deps: [Dep { name: "hemera", allow_ffi: true }]
}
```

Run `blood run client.main` from the workspace. On macOS, substitute `hemera.Apple, hemera.Accelerate` for `hemera.Reference` to select Accelerate or use `hemera.MetalSys, hemera.Metal` on a supported GPU. Handle `hemera.Error.BackendUnavailable` on machines without Metal. The manifest declares FFI for Python entry points, Apple matrix multiply and the synchronous WebGPU callback. Review native dependencies before granting `allow_ffi`.

## Build the Python package from source

The local [PEP 517 backend](../tools/build_backend.py) uses the Python standard library and defaults to the host. The [build guide](build.md) covers the Make targets for Windows, Linux with glibc or musl, and macOS. The Mac builds have runtime checks. Foreign Linux and Windows wheels still need runtime testing on the target OS.

```sh
python3 build_backend.py --inplace
python3 -m unittest discover -s tests -v
python3 -m examples.xor reference
python3 -m examples.classify
python3 build_backend.py --out dist
```

Alternatively, `python3 -m pip wheel --no-deps --no-index .` builds through PEP 517. Set `BLOOD` to an absolute compiler path if it is outside PATH. When working from a checkout, the local `hemera/` directory takes precedence over an installed wheel. Use `--inplace` before importing there.

The optional comparison suite runs a separate PyTorch process. Set `TORCH_PYTHON` to the absolute path of an interpreter with PyTorch installed if it differs from the Python 3.15+ interpreter running Hemera.

```sh
python3 -m tests.torch_parity
```

## Native tensor conventions

Use `t.nd([batch, rows, cols], data)?` with flat row-major data, or `t.tensor(rows, cols, data)?` for matrices. `t.dims(x)?` gives the exact dimensions, including an empty slice for a scalar. The compatibility accessor `t.shape(x)?` returns a row/column pair for rank 0 to 2. Native axis reductions preserve the reduced dimension at size one. Chain them to reduce multiple axes and use `reshape` to remove singleton dimensions. `t.transpose(x)?` swaps the last two axes.

`t.backward_with(out, seed)?` takes a flat slice with one float32 per output. `t.gradcheck(loss, leaf)?` checks a scalar loss against one leaf by replaying the tape. It returns a boolean, uses the Python defaults and leaves existing gradients intact. Compare several leaves by calling it once for each.

## Supported operations

| Area | Python | Blood |
|---|---|---|
| Construction | `tensor`, `ones`, `zeros`, `randn`, `manual_seed` | `Tape.new`, `nd`, `tensor`, `scalar`, `zeros`, `ones`, `full` |
| Arithmetic | `+`, `-`, `*`, `/`, `** 2`, `@`, `.T`, `.mT`, `reshape` | `add`, `sub`, `mul`, `div`, `matmul`, `transpose`, `reshape` |
| Nonlinear | `relu`, `sigmoid`, `tanh`, `exp`, `log`, `log_softmax`, `softmax` | Same primitives |
| Reductions | `sum`, `mean`, optional axis or tuple and `keepdim` | `sum`, `mean`, `sum_dim`, `mean_dim`, `sum_rows`, `sum_cols` |
| Training | `backward(gradient=None)`, `.grad`, `no_grad`, `detach`, `gradcheck` | `backward`, `backward_with`, `grad`, `gradcheck`, `values`, `dims`, `shape`, `item` |
| Networks | `nn.Linear`, `Sequential`, `Flatten`, `ReLU`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Parameter` | `Linear.new`, `Sequential.new`, `add` with `Activation`, `bind`, `forward` |
| Vision | `nn.Conv2d`, `MaxPool2d`, `AvgPool2d` | `Conv2d`, `Tape.conv2d`, `unfold`, `max_pool2d`, `avg_pool2d` |
| Sequences | `nn.Embedding`, `LayerNorm`, `MultiheadAttention`, `TransformerEncoderLayer` | `Tape.gather`, `layer_norm`, `attention`, `multi_head_attention`, `EncoderLayer` |
| Data | `TensorDataset`, `DataLoader`, `save`, `load`, `save_checkpoint`, `load_checkpoint` | `DataLoader.new`, `next`, `Tape.gather`, `Checkpoint`, `Sequential.state_dict`, `load_state_dict` |
| Decoder | `nn.CausalLM`, `DecoderConfig`, `RMSNorm`, `GroupedQueryAttention`, `SwiGLU`, `Dropout` | `CausalLM.new`, `bind`, `BoundLM.forward`, `Tape.rms_norm`, `rope`, `swiglu`, `dropout` |
| Losses | `nn.mse_loss`, `token_cross_entropy`, `cross_entropy`, `binary_cross_entropy_with_logits`, `MSELoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss` | `mse`, `token_loss`, `cross_entropy` for dense targets, `cross_entropy_ids`, `bce_with_logits` |
| Updates | `optim.SGD`, `optim.Adam`, `optim.AdamW`, `nn.clip_grad_norm_` | `Optimizer.sgd`, `Optimizer.adam`, `Optimizer.adamw`, `step`, `Linear.step`, flat `sgd`, `momentum_sgd`, `adam` |
| Parameters | `parameters()`, `named_parameters()`, `state_dict()`, `load_state_dict()` | `Linear.weight` and `Linear.bias` |

SGD defaults to zero momentum. Adam defaults to betas (0.9, 0.999) and epsilon 1e-8. Configure them via `hm.optim.Adam(params, lr=0.01, betas=(0.8, 0.95), eps=1e-6)` or `hemera.Optimizer.adam(0.01f32, 0.8f32, 0.95f32, 0.000001f32)?`. Losses return a scalar mean. Cross entropy accepts logits shaped [batch, classes] with class IDs or dense probability rows. Binary cross entropy takes raw logits and equal-shaped targets in [0, 1].

## Execution and limits

- Typed host tensors and optional FP16 or FP32 Metal or WebGPU buffers, up to 32 axes and 16,777,216 elements per tensor. Each axis must be nonempty. Total graph memory can be much larger. Stored tensors share memory for transposes, basic slices and contiguous reshapes. The FP32 execution tape materializes its inputs. Softmax operates on the last axis.
- Native operations run eagerly. Python records expressions, packs each unique leaf once and asks Blood to run the tape on `item()`, `tolist()`, `numpy()`, `detach()` or `backward()`. Reading a loss and then backpropagating runs its forward pass twice. Use `loss.backward_and_item()` for a single evaluation. `no_grad()` materializes detached outputs as operations are called.
- Backpropagation computes first derivatives. Outputs with more than one element require an explicit gradient. Python accumulates gradients on tracked leaves until `zero_grad()`. Native `Tape.backward` replaces the tape's gradients. Rebuild the expression after updating parameters. Old expressions preserve their forward values and reject backward through changed parameters.
- Packed inputs and outputs cross a synchronous C ABI by copy. The Metal and WebGPU bridges also own process-local buffers. `numpy()` copies by default. Use `numpy(copy=False)` on compatible CPU storage to request a read-only view. Independent graphs can run on different threads. Do not mutate the same model from multiple threads.
- Initializers in Python and Blood use different random streams. Higher derivatives, training-time model sharding and PyTorch pickle compatibility are outside this release.
