# Compact activation storage in Hemera 0.59

Use Python 3.15+ with the matching ABI 22 wheel or run `make inplace PYTHON=python3.15` in the checkout. Resident and sharded Transformer training support FP32, FP16 and BF16 block boundaries. The default is FP32. This feature operates on Hemera streams. The host-only state-space decoder uses a different tape.

## Train and resume

```sh
python3.15 -m mini_gpt.train_indexed --out runs/compact --steps 2 --accumulation 2 --devices cpu cpu --pipeline --activation-dtype bfloat16 --retries 1 --export
python3.15 -m mini_gpt.verify_indexed runs/compact
python3.15 -m mini_gpt.train_indexed --out runs/compact --resume --steps 1 --retries 1 --export
python3.15 -m mini_gpt.verify_indexed runs/compact
```

`--activation-dtype` chooses storage for the embedding output, checkpointed block outputs and both directions of stage traffic. Compact storage enables block recomputation. Separately, `--precision` selects matrix input rounding. Leave it at `float32` to isolate the effect of saving smaller activations. Both options also work with `mini_gpt.train_resident`.

To keep everything in FP32, use `--activation-dtype float32 --precision float32`. This is also the fallback for unsupported hardware. Omit `--checkpoint-blocks` on a fresh FP32 run to keep the full tape. For comparable memory measurements, use checkpointing for all three formats.

```python
import hemera as hm

hm.manual_seed(57)
cfg = hm.nn.DecoderConfig(width=32, hidden=64, layers=4)
with hm.Stream("cpu") as first, hm.Stream("cpu") as last:
    model = hm.ShardedLM(cfg, [first, last], activation_dtype=hm.bfloat16)
    ids = model.input_stream.tokens(hm.tensor([[1, 2, 3]], dtype=hm.int32))
    labels = model.output_stream.tokens(hm.tensor([[2, 3, 4]], dtype=hm.int32))
    loss = model.loss(ids, labels)
    loss.backward()
    model.synchronize()
    print(loss.cpu().item(), model.forward_bytes, model.backward_bytes)
    assert all(p.grad.dtype == hm.float32 for p in model.parameters())
```

For a single stream pass `activation_dtype=hm.float16` or `hm.bfloat16` to `hm.ResidentLM`. For planning, pass the same argument to `hm.plan_shards` or `hm.tune_shards`. Passing `checkpoint_blocks=False` together with a compact dtype is an error.

## Memory and numerical behavior

Boundary values occupy two bytes per element in compact mode. Blood converts host buffers, Metal uses MPSGraph casts, and the WebGPU backend packs pairs into 32-bit words. At a stage crossing, the producing stream sends the compact payload through host memory. The receiver expands only when it needs FP32 arithmetic. This applies to [sequential sharding](sharded-training.md) and the [pipeline](pipeline.md), including the return to a tied vocabulary head.

Within a stage, gradients, parameters, AdamW moments, reductions and accumulation stay FP32. Gradient seeds are rounded only for transmission between stages. Repartitioning can therefore change the numerical trajectory. The stage planner counts each payload once. Adding uploads and downloads double-counts the same bytes. Position-map and token uploads are separate.

The [indexed trainer](indexed-resident.md) saves the storage policy with the recipe. Older recipes without this field retain FP32 storage. It checks the loss and gradient norm before stepping. With `--retries 1` a nonfinite attempt retries once with FP32 storage and FP32 matrix inputs, on the same samples, step and learning rate. The next update returns to the configured policy. Each committed row records `activation_dtype`, `precision`, `fp32_retry`, `retries` and `stage_bytes` for the successful attempt. A failed attempt consumes no tokens. FP32 retry may require additional memory. Hardware, driver and allocation errors propagate to the caller.

## Reproduce the measurement

```sh
python3.15 -m mini_gpt.benchmark_storage --devices cpu cpu
python3.15 -m mini_gpt.benchmark_storage --devices cpu metal
python3.15 -m mini_gpt.benchmark_storage --devices cpu webgpu
```

The second and third commands require the relevant device backend. The benchmark uses one fixed microbatch of two 16-byte sequences and four width-32 Transformer layers. Every trial starts from identical weights with FP32 matmuls, a tied head and block replay. Persistent position maps are initialized before measuring retained bytes. The benchmark inspects live stream slots after forward and compares the planner with actual uploads and downloads through backward.

| Storage | Seven saved boundaries | Retained forward bytes | Stage traffic, both ways | Maximum absolute loss change | Relative gradient L2 error |
|---|---:|---:|---:|---:|---:|
| FP32 | 28,672 B | 73,864 B | 16,384 B | 0 | 0 |
| FP16 | 14,336 B | 63,624 B | 8,192 B | 0.00000954 | 0.060% |
| BF16 | 14,336 B | 63,624 B | 8,192 B | 0.000114 | 0.527% |

The table shows the largest observed numerical changes across two CPU streams, CPU with Metal, and CPU with WebGPU on an Apple M1 Pro. Gradient error is the norm of the difference divided by the FP32 gradient norm. The byte counts were the same for all placements. Retained forward storage fell by 13.9%. The final normalized head still needs FP32 data, and expansion can increase transient peaks. The measurements exclude cached pool capacity, host-side staging, driver overhead and persistent parameters. They do not predict a speedup, model quality or savings for the whole training process.
