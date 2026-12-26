# Resident training in Hemera 0.20

A stream can hold FP32 weights, activations, gradients and optimizer buffers on one device for an entire training loop. Python records the graph and schedules its reverse pass. The tensor values stay on the selected device until you explicitly request a host copy.

Use Python 3.15 or newer with the matching wheel. In a source checkout, run `make inplace` first.

## Train a small causal decoder

Run the [resident decoder](../mini_gpt/resident.py) from the checkout or the extracted starter folder. Select one device.

```sh
python3.15 -m mini_gpt.resident --device cpu --steps 12
python3.15 -m mini_gpt.resident --device metal --steps 12
python3.15 -m mini_gpt.resident --device webgpu --steps 12
python3.15 -m mini_gpt.resident --device nvidia:0 --steps 12
```

Metal uses the system frameworks on a compatible Mac. For WebGPU, install `wgpu>=0.33,<0.34` and a supported driver. The `nvidia:0` selector requires an NVIDIA Vulkan adapter. The example needs no CUDA toolkit.

The example takes the first 24 characters and their next-character targets from the bundled training text. It uses a learned position table, one causal attention head, a SiLU feed-forward layer, two residual connections and a shared input and output embedding table. It runs 12 AdamW updates and checks the number of downloads before reading the initial and final losses.

On the development Mac, the CPU, Metal and WebGPU runs all went from 2.710747 to 0.249676 nats per token. Each run read back two scalar tensors after training. Fitting one repeated window checks that the update works. It gives no estimate of validation quality, large-model throughput or memory savings.

## Write a training step

```python
import hemera as hm

with hm.Stream("cpu") as stream:
    x = stream.upload(hm.tensor([[1., 0.], [0., 1.]]))
    labels = stream.upload(hm.tensor([[0., 1.], [1., 0.]]))
    weight = stream.parameter(hm.zeros(2, 2))
    bias = stream.parameter(hm.zeros(2))
    optimizer = hm.optim.AdamW([weight, bias], lr=0.05)

    for _ in range(10):
        optimizer.zero_grad()
        loss = hm.nn.cross_entropy(x @ weight + bias, labels)
        loss.backward()
        optimizer.step()

    stream.synchronize()
    assert stream.stats.downloads == 0
    with hm.no_grad():
        final = hm.nn.cross_entropy(x @ weight + bias, labels)
    print(final.cpu().item())
```

Change the stream device to run the same code on a GPU. Inputs are untracked host tensors. Upload makes a host snapshot before queuing the transfer. To start from a tracked host weight, call `stream.parameter(weight.detach())`. This creates an independent leaf.

## Gradients and updates

- `stream.parameter(host)` creates a trainable FP32 leaf. A regular `stream.upload(host)` is untracked. For FP32 inputs, `stream.upload(host, requires_grad=True)` also records gradients.
- `loss.backward()` queues reverse operations. For non-scalar outputs, pass an untracked FP32 gradient of the same shape on the same stream. A shared parameter receives contributions from every use.
- `weight.grad` is a stream tensor after backward. Gradients accumulate until `zero_grad()`. To accumulate microbatches, scale each scalar loss by its fraction of the total example count before calling backward.
- `hm.optim.SGD` supports optional momentum. `hm.optim.Adam` and `hm.optim.AdamW` store both moment tensors on the stream. Per-parameter step counters and scalar hyperparameters stay in Python. Parameters without gradients skip the update and weight decay.
- The optimizer queues replacement buffers. Earlier submitted reads retain their original storage. Running backward through a graph whose inputs changed raises an error. Recompute the loss after an update. Keep saved handles open through backward.
- Submit training steps from one controlling thread. `stream.synchronize()` waits for completion and reports asynchronous failures. A failed stream must be closed. A host download is unnecessary for synchronization.

## Supported operations

| Operation | Scope |
|---|---|
| Matrix products | Rank two or higher with equal batch axes or a shared rank-two matrix. Either input may be transposed. |
| Addition and subtraction | Matching shapes or a final-axis bias vector. |
| Multiplication | Matching shapes or a finite scalar. |
| Activation and normalization | Sigmoid, SiLU, exponential and last-axis softmax or log-softmax. |
| Reduction | Sum or mean over the entire tensor. |
| Loss | Equal-shaped MSE or cross entropy with dense FP32 targets shaped like the two-dimensional logits. |

Manual FP16 matrix products still work. The training tape requires FP32, supports first derivatives and uses the [stream scheduler](streams.md) to order reads and writes. Metal uses Blood bindings to MPS and MPSGraph. Python generates WebGPU compute programs for stream operations. Queue metadata, scalar coefficients and graph scheduling remain on the host.

The regular `mini_gpt.pretrain` command continues to use the host tape, with checkpointing, gradient clipping, token IDs and resumable training. The resident example uses dense one-hot inputs and targets, materializes attention scores and has no checkpoint support. It is intended for small experiments.

## Native Blood on Metal

Run `blood run hemera.adamw_demo.main --release` in a source checkout. The [native example](../examples/native/adamw.blood) fits a linear map with explicit derivatives. Provide `MetalSys` and `MetalGraphSys` at the entry point. `MetalTensor.difference` forms the residual for half the squared error sum. `MetalTensor.matmul_backward` returns both rank-two gradients. Create a separate `MetalAdamW` for each weight and release it with `defer MetalAdamW.release(move opt)`. The Python stream layer automates the graph traversal.
