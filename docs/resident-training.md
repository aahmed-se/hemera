# Resident training in Hemera 0.60

See [combined parallel training](parallel-training.md) for global token weighting, pipeline stages with tensor shards and multi-process restart in the indexed trainer.

See [tensor-parallel training](tensor-training.md) to split individual weights within a layer on local streams.

A stream can hold FP32 weights, activations, gradients and optimizer buffers on one device for an entire training loop. Python records the graph and schedules its reverse pass. The tensor values stay on the selected device until you explicitly request a host copy.

Use Python 3.15 or newer with the matching wheel. In a source checkout, run `make inplace` first.

For [resident LoRA and QLoRA](resident-adapters.md), pass a standard tied `AdapterLM` with dropout disabled. Only its low-rank matrices become trainable parameters. The rest of this guide covers dense training.

## Train a decoder on changing batches

The [Mini-GPT training command](../mini_gpt/train_resident.py) uses the bundled training and validation files. The default model has 26,784 parameters, two layers, four query heads and two KV heads. Each step samples two new windows of 24 UTF-8 bytes, predicts the next byte at every position and updates the model with AdamW.

```sh
python3.15 -m mini_gpt.train_resident --device cpu --steps 8 --checkpoint runs/decoder.json
python3.15 -m mini_gpt.train_resident --device cpu --steps 8 --checkpoint runs/decoder.json --resume --export runs/decoder.safetensors
```

The second command adds eight steps, continuing the corpus sampling sequence. You can switch the device to `webgpu`, `metal` or a supported Vulkan adapter such as `nvidia:0`. The WebGPU path requires the optional `wgpu` package. The checkpoints can move between CPU and GPU. Different backends can round floating-point operations differently.

Use `--text` and `--validation` with your own files. The starter checks their SHA-256 digests, the decoder configuration, batch size, accumulation, seed, tile size, learning rate, precision and optimizer before resuming. Keep those settings the same. The JSON checkpoint stores model weights, optimizer state and the completed update count in the epoch field. SafeTensors exports contain only the named weights.

### Run the Python API

```python
import hemera as hm

config = hm.nn.DecoderConfig(width=32, hidden=64, heads=4, kv_heads=2,
                             layers=2, context_length=24)
hm.manual_seed(7)
data = hm.ByteCorpus("mini_gpt/train.txt", context_length=24, batch_size=2, seed=7)
with hm.Stream("webgpu", webgpu_batch_size=16) as stream:
    model = hm.ResidentLM(hm.nn.CausalLM(config), stream)
    optimizer = hm.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(8):
        x, y = data.batch(step)
        optimizer.zero_grad()
        loss = model.loss(stream.tokens(x), stream.tokens(y))
        loss.backward()
        optimizer.step()
    stream.synchronize()
    assert stream.stats.download_bytes == 0
    print(loss.cpu().item())  # Last training batch, before its update
    hm.save_checkpoint("decoder.json", model, optimizer, epoch=8)
```

`ResidentLM` copies a standard dense `CausalLM` once. The source model remains independent. The caller owns the stream. Input IDs and labels have shape `[batch, time]`. Labels may contain `-100` to skip loss positions. Calling `model(ids)` returns logits of shape `[batch, time, vocabulary]`. The model supports tied or independent output weights. Parameters, accumulated gradients and optimizer tensors stay in FP32. Try `hm.optim.MuonWithAdamW.for_decoder(model)` to route hidden matrices to Muon.

For explicit export use `hm.save(model.state_dict(), "weights.safetensors")`. To load a JSON checkpoint in the Python API, pass a model and matching optimizer to `hm.load_checkpoint(path, model, optimizer)`. It returns the saved epoch. Model and optimizer restore also work with a regular host `CausalLM` of the same configuration. Saving deliberately reads weights and optimizer buffers back to the host.

### Memory and scheduling

- Query heads in each group share one key and value head. In reverse, their gradient contributions accumulate in the transposed products. The default path replays query tiles of up to `batch × heads × tile_rows × time` scores during backward. Set `--tile-rows` to trade memory for more operations. With [online attention](online-attention.md), `--attention online` also caps each score tile at 128 keys and 64 queries per head.
- The model caches position maps for the most recent batch shape and reuses them across layers and updates. A new shape needs new maps. The fixed-shape starter builds them during the initial evaluation. During training only the two int32 arrays cross the stream boundary, eight bytes per predicted token.
- The starter uses `--webgpu-batch-size 16` to group adjacent compute passes. Use `1` to time individual submissions. `hm.Stream` defaults to one pass unless configured. Transfers end a group. Each event becomes ready after the shared GPU fence. No CUDA runtime is involved.
- Set `--accumulation 2` to average two equally sized microbatches per update. The CLI uses fully labeled batches. With ignored labels in your own loop, weight each microbatch loss by its share of valid targets.
- `--precision bfloat16` and `--precision float16` round projection inputs and use FP32 accumulation. The training model requires zero dropout. Sparse experts and padding masks are outside this path. To divide a model across local streams, see [sharded training](sharded-training.md). Each tensor is limited to 16,777,216 elements, including the dense vocabulary logits.
- See [activation checkpointing](activation-checkpointing.md) for `--checkpoint-blocks` and `--loss-chunk-size`. The latter bounds each group of logits during training even if the full output exceeds the per-tensor limit.
- `--profile runs/profile` captures update timings, stream lanes and transfer counts. Open `runs/profile/report.html` locally. Profiling synchronizes around the forward pass and after each update to measure retained buffers. The CLI times the update loop separately from evaluation, loading and saving. The two validation losses use one identical held-out batch. They are a quick check of training behavior.

### Measurements on one Apple M1 Pro

With the default decoder and 384 training tokens per run, four pairs of WebGPU runs used the same data and model initialization. Each method warmed up for two updates. The order alternated across pairs. Rates divide the 384 tokens by median elapsed time for eight updates.

| Maximum passes per submission | Compute submissions | Median tokens/s |
| ---: | ---: | ---: |
| 1 | 2,424 | 61.6 |
| 16 | 152 | 378.4 |

All eight weight exports matched byte for byte, including the comparison with a separate run resumed after step four. The fixed validation loss fell from 5.6030 to 5.0007 nats per token. Core training uploaded 3,072 bytes and downloaded zero. Evaluation downloaded eight bytes. Checkpoint and export costs are separate. The speed ratio compares WebGPU scheduling modes on this small model. Other model sizes, devices and drivers may behave differently.

For a larger example with multiple attention tiles, use the following command.

```sh
python3.15 -m mini_gpt.train_resident --device webgpu --layers 4 --width 128 --hidden 352 --heads 8 --kv-heads 2 --length 80 --batch-size 2 --tile-rows 32 --accumulation 2 --precision bfloat16 --steps 3 --lr .001
```

This run used 738,432 parameters and 960 training tokens. Held-out batch loss changed from 5.5460 to 5.0259. The stream uploaded 7,680 bytes during training and downloaded zero.

## Fit a single window with the low-level stream API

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
| Attention | The low-level function accepts rank-two FP32 Q, K and V with optional causal masking. ResidentLM adds batched grouped-query attention with configurable tiles. |
| Reduction | Sum or mean over the entire tensor. |
| Loss | Masked token cross entropy, equal-shaped MSE and two-dimensional cross entropy with dense FP32 targets. |

Set `--precision bfloat16` or `--precision float16` for [rounded projection inputs](precision.md). Manual FP16 matrix products still work. Differentiable storage uses FP32. The tape supports first derivatives and uses the [stream scheduler](streams.md) to order reads and writes. Metal uses Blood bindings to MPS and MPSGraph. Python generates WebGPU compute programs for stream operations. Queue metadata, scalar coefficients and graph scheduling remain on the host.

The regular `mini_gpt.pretrain` command continues to use the host tape, with checkpointing, gradient clipping, token IDs and resumable training. The single-window demo in `mini_gpt.resident` replays query tiles of up to 32 rows. Use `mini_gpt.train_resident` for checkpoint support.

## Native Blood on Metal

Run `blood run hemera.token_demo.main --release` in the Hemera checkout. The [token example](../examples/native/tokens.blood) uploads immutable `MetalTokens`, calls `gather_rows` and `token_loss`, then computes explicit derivatives with `token_loss_backward` and `gather_backward`. It performs ten AdamW updates and reads two scalars. Use `defer MetalTokens.release(move ids)` for each ID allocation.

Run `blood run hemera.feature_demo.main --release` to see [weighted normalization, rotary attention scores and SwiGLU](../examples/native/features.blood). Use `rope(base, true)` for the inverse rotation in a reverse pass.

Run `blood run hemera.adamw_demo.main --release` in a source checkout. The [native example](../examples/native/adamw.blood) fits a linear map with explicit derivatives. Provide `MetalSys` and `MetalGraphSys` at the entry point. `MetalTensor.difference` forms the residual for half the squared error sum. `MetalTensor.matmul_backward` returns both rank-two gradients. Create a separate `MetalAdamW` for each weight and release it with `defer MetalAdamW.release(move opt)`. The Python stream layer automates the graph traversal.
