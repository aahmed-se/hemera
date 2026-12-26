# Activation checkpointing and chunked loss in Hemera 0.60

Resident training can trade compute time for lower memory use on CPU, WebGPU and native Metal. Both controls are optional and work with dense decoders, LoRA and QLoRA. Use Python 3.15+ and Blood ABI 22. Install the matching development wheel, or run `make inplace` from the checkout. WebGPU requires `wgpu>=0.33,<0.34` and a compatible driver.

## Choosing a setting

| When memory is dominated by | Try | What changes |
|---|---|---|
| Intermediate activations across many decoder layers | `--checkpoint-blocks` | Save each block input. Recompute its internals during backward. |
| Logits or their gradient | `--loss-chunk-size 16` | Project up to 16 token positions at a time, across batch and sequence axes. |
| Attention scores within a layer | `--tile-rows 16` | Compute fewer query rows per attention tile. |
| Model weights | `--adapter nf4` | Fine-tune adapters on a packed, frozen base. |

Start with replay for deep models. For a batch of B sequences of length T and a vocabulary of V tokens, full logits use B × T × V elements. A chunk of K tokens uses at most K × V elements per logit buffer. The largest usable K is bounded by `16_777_216 // V`. Choose a smaller size if other tensors need more headroom. A chunk at least as large as B × T selects the normal full loss path.

## Run the starter

```sh
python3.15 -m mini_gpt.train_resident --device cpu --checkpoint-blocks \
  --loss-chunk-size 16 --steps 4 --checkpoint runs/dense.json

python3.15 -m mini_gpt.train_resident --device cpu --adapter nf4 --checkpoint-blocks \
  --loss-chunk-size 16 --steps 4 --checkpoint runs/tune.json --profile runs/tune-profile

python3.15 -m mini_gpt.train_resident --device cpu --adapter nf4 --checkpoint-blocks \
  --loss-chunk-size 16 --steps 4 --checkpoint runs/tune.json --resume \
  --export runs/adapter.safetensors
```

Replace `cpu` with `webgpu` or `metal` on supported hardware. `--checkpoint` saves weights, optimizer and run state to disk. `--checkpoint-blocks` controls activation lifetime within an update. You can enable or disable replay when resuming older dense and adapter checkpoints. Changing chunk size can slightly change floating-point summation, so repeat both options for reproducibility.

## Python API

```python
import hemera as hm

hm.manual_seed(50)
cfg = hm.nn.DecoderConfig(width=32, hidden=64, heads=4, kv_heads=2,
                          layers=4, context_length=24, dropout=0.0)
source = hm.nn.CausalLM(cfg)
with hm.Stream("cpu", webgpu_batch_size=16) as stream:
    net = hm.ResidentLM(source, stream, checkpoint_blocks=True, loss_chunk_size=2)
    opt = hm.optim.AdamW(net.parameters(), lr=0.003)
    ids = stream.tokens(hm.tensor([[1, 2, 3, 4, 5]], dtype=hm.int32))
    labels = stream.tokens(hm.tensor([[-100, -100, 4, 5, 6]], dtype=hm.int32))
    stream.synchronize()
    stream.reset_peak_memory_stats()
    opt.zero_grad()
    with hm.autocast("bfloat16"):
        loss = net.loss(ids, labels)
    loss.backward()
    opt.step()
    stream.synchronize()
    print(stream.stats.peak_live_bytes, loss.cpu().item())
```

[Compact activation storage](activation-storage.md) selects FP16 or BF16 block boundaries and enables checkpointing. With FP32 storage the resident model inherits the source decoder's `checkpoint_blocks` setting. Passing a boolean overrides it. For adapters, pass a standard tied `AdapterLM` with dropout disabled via `eval()`. Only the adapter matrices receive gradients. Replay remembers the precision and attention layout of each forward pass, even if another batch shape runs before backward. Parameters must remain unchanged until backward finishes.

Use `net.loss(ids, labels)` for chunking. The loss divides by the total number of valid labels across the batch. A chunk containing only ignored labels contributes zero. The whole batch must contain at least one valid target. Backward reconstructs each chunk of logits and accumulates its contribution to the vocabulary matrix and hidden gradients. A stream event limits outstanding chunk buffers without transferring tensor values to the host. Calling `net(ids)` explicitly requests all logits and still requires them to fit in one tensor.

## Measure the tradeoff

```sh
python3.15 -m mini_gpt.benchmark_checkpointing --device webgpu
```

This command compares three modes on the same weights and batches. Each trial uses a fresh stream and one AdamW warmup update. A synchronized forward probe measures the additional payload retained by the live loss. Three separate updates measure throughput and peak live stream bytes. The order rotates over three trials. The table shows medians on one Apple M1 Pro with a six-layer byte decoder, width 64, hidden width 160, four query heads, two KV heads, batch size two, 96 tokens per sequence, FP32 and 32-row attention tiles.

| WebGPU mode | Retained after forward | Peak live bytes | Tokens/s |
|---|---:|---:|---:|
| Standard | 6,439,688 B | 13,946,380 | 499.4 |
| Block replay | 688,904 B | 8,763,404 | 352.7 |
| Replay and 48-token loss chunks | 491,524 B | 8,516,872 | 368.9 |

Combining both options cut retained forward bytes by 92.4% and peak live bytes by 38.9%. Throughput fell 26.1% versus standard training. The two replay modes had overlapping timing ranges. All modes produced the same median probe loss of 4.768179. No training updates downloaded tensor values. These are short local measurements, and timings vary by shape and device.

In a separate WebGPU run, four sequences of 128 tokens with a 32,769-entry vocabulary required 16,777,728 logits. That exceeds the single-tensor limit by 512 elements. Training with 64-token chunks used up to 2,097,216 logits per chunk. The maximum absolute difference in parameter gradients was below 0.000000008 compared with averaging four single-sequence runs using full logits.

## Reading memory counters

- `stream.stats.live_bytes` counts the payload of live stream slots including buffers leased by queued operations. Synchronize before sampling to isolate retained tensors.
- `stream.stats.peak_live_bytes` is the high-water mark since stream creation or the last `stream.reset_peak_memory_stats()`. Resetting starts at the current live payload.
- `stream.stats.pooled_bytes` covers reusable buffers held separately. Neither live counter measures process RSS or physical GPU memory. Driver allocations, native scratch, cached buffers and other host objects can increase actual memory use.
- Open `runs/tune-profile/report.html` for retained forward bytes, peak live bytes, logical transfers and replay spans. Profiling adds synchronization around forward and after each update. Use the unprofiled benchmark for timing.

The model, optimizer, hidden states, per-block scratch and dense vocabulary weights still need to fit. The 16,777,216-element limit applies to each tensor. These controls also work with [layer-wise sharding](sharded-training.md). Both paths support [online attention](online-attention.md) with dropout disabled and no mixture of experts.
