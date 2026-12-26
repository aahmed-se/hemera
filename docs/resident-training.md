# Resident training in Hemera 0.42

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

The example fits the next-character targets for the first 24 characters in the bundled text. A single attention head uses rotary position embeddings (RoPE). RMSNorm precedes both the attention and SwiGLU blocks. The same table maps input IDs to embeddings and projects the final hidden states back to vocabulary logits.

Try `python3 -m mini_gpt.resident --device cpu --optimizer muon` for the [hybrid optimizer](muon.md). Muon keeps one velocity per hidden matrix and AdamW keeps both moments for the embedding and three normalization gains. The native Metal example is `examples/native/muon.blood`.

On the development Mac, 12 AdamW updates reduced loss from 2.87585 to 0.36356 nats per token on CPU, Metal and WebGPU. Each run read back two scalar tensors after training. Fitting one window checks the update. It gives no estimate of validation quality or large-model throughput.

## Train with integer tokens

This small next-token example updates the same table through lookup and projection. The fourth label is ignored, so the mean loss covers three tokens.

```python
import hemera as hm

with hm.Stream("cpu") as stream:
    ids = stream.tokens(hm.tensor([0, 1, 0, 2], dtype=hm.int32))
    targets = stream.tokens(hm.tensor([1, 0, 1, -100], dtype=hm.int32))
    table = stream.parameter(hm.tensor([[0.3, 0.1], [0.1, 0.3], [-0.2, 0.1]]))
    gain = stream.parameter(hm.ones(2))
    optimizer = hm.optim.AdamW([table, gain], lr=0.05)

    def objective():
        hidden = hm.nn.rms_norm(table.gather_rows(ids), gain)
        logits = hidden.matmul(table, transpose_right=True)
        return hm.nn.token_cross_entropy(logits, targets)

    for _ in range(10):
        optimizer.zero_grad()
        objective().backward()
        optimizer.step()

    stream.synchronize()
    assert stream.stats.downloads == 0
    with hm.no_grad():
        print(objective().cpu().item())
```

Change the stream device to run the same code on a GPU. A host upload snapshots logical values, including strided views. Use `stream.parameter(weight.detach())` to create an independent leaf from a tracked host weight.

## Shapes and token validation

- `stream.tokens(ids)` snapshots a host int32, int64 or uint8 tensor into an immutable int32 stream buffer. The valid range is 0 through 16,777,215. Only labels may use the extra value `-100`. Submit a new handle for a new batch. The pool can recycle the previous storage after its final use.
- `table.gather_rows(ids)` maps a table of shape `[V, D]` and IDs of shape `[*batch, T]` to `[*batch, T, D]`. Every ID must be less than V. Repeated IDs add their gradients to the same table row. IDs have no derivative.
- `hm.nn.rms_norm(x, weight, eps=1e-6)` normalizes the last dimension. The optional weight is a vector of that width.
- `hm.nn.rotary_embedding(x, base=10000)` rotates adjacent pairs on the final axis of `[..., time, even_width]`. Positions restart at zero for each sequence or head.
- `hm.nn.swiglu(gate, up)` multiplies the SiLU of the gate by the up projection. The shapes must match exactly. The decoder applies its down projection afterward.
- `hm.nn.token_cross_entropy(logits, targets)` accepts logits shaped `[..., V]` and integer targets matching all leading axes. At least one target must be valid. Ignored rows have zero gradient. ID bounds and the valid count are recorded at upload, so checks need no GPU readback.

The model keeps integer inputs and labels instead of expanding both to one-hot matrices. Vocabulary logits and the embedding gradient are still dense. On WebGPU, each feature column accumulates repeated IDs in token order.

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
| Decoder | Indexed lookup, weighted RMSNorm, RoPE, SwiGLU, sigmoid, SiLU, exponential and last-axis softmax or log-softmax. |
| Attention | Rank-two FP32 Q, K and V with optional causal masking. The score tile spans up to 32 query rows and all keys. |
| Reduction | Sum or mean over the entire tensor. |
| Loss | Masked token cross entropy, equal-shaped MSE and two-dimensional cross entropy with dense FP32 targets. |

Set `--precision bfloat16` or `--precision float16` for [rounded projection inputs](precision.md). Manual FP16 matrix products still work. Differentiable storage uses FP32. The tape supports first derivatives and uses the [stream scheduler](streams.md) to order reads and writes. Metal uses Blood bindings to MPS and MPSGraph. Python generates WebGPU compute programs for stream operations. Queue metadata, scalar coefficients and graph scheduling remain on the host.

The regular `mini_gpt.pretrain` command continues to use the host tape, with checkpointing, gradient clipping, token IDs and resumable training. The resident example replays query tiles of up to 32 rows and has no checkpoint support. It is intended for small experiments.

## Native Blood on Metal

Run `blood run hemera.token_demo.main --release` in the Hemera checkout. The [token example](../examples/native/tokens.blood) uploads immutable `MetalTokens`, calls `gather_rows` and `token_loss`, then computes explicit derivatives with `token_loss_backward` and `gather_backward`. It performs ten AdamW updates and reads two scalars. Use `defer MetalTokens.release(move ids)` for each ID allocation.

Run `blood run hemera.feature_demo.main --release` to see [weighted normalization, rotary attention scores and SwiGLU](../examples/native/features.blood). Use `rope(base, true)` for the inverse rotation in a reverse pass.

Run `blood run hemera.adamw_demo.main --release` in a source checkout. The [native example](../examples/native/adamw.blood) fits a linear map with explicit derivatives. Provide `MetalSys` and `MetalGraphSys` at the entry point. `MetalTensor.difference` forms the residual for half the squared error sum. `MetalTensor.matmul_backward` returns both rank-two gradients. Create a separate `MetalAdamW` for each weight and release it with `defer MetalAdamW.release(move opt)`. The Python stream layer automates the graph traversal.
