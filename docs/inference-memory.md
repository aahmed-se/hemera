# Inference memory in Hemera 0.50

Use Python 3.15+ and the matching Blood ABI 18 wheel or run `make inplace` in the checkout. The CPU path needs no optional packages. Install `wgpu>=0.33,<0.34` for WebGPU. The commands below use a local [Qwen3 1.7B Q4_K_M checkpoint](https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF/blob/dcb19155b962dbb6389f4691a982043a8e651022/Qwen_Qwen3-1.7B-Q4_K_M.gguf) saved as `model.gguf`. A supported SafeTensors directory also works.

## Plan before loading

```sh
python3.15 -m mini_gpt.pretrained model.gguf --device auto --kv-dtype int8 --reserve-tokens 1024 --memory-budget 2GiB --offload auto --plan-only
```

This reads the model description, checks tensor names and dimensions, and computes expected buffer sizes. It skips tokenizer construction, weight conversion and device uploads. Loading still validates the tokenizer and tensor payloads. Remove `--plan-only` to generate text. The CLI includes predicted and live memory in its JSON output.

```python
import hemera as hm

options = dict(
    device="auto",
    memory_budget="2GiB",
    reserve_tokens=1024,
    offload="auto",
    kv_dtype="int8",
    staging_bytes="4MiB",
)
plan = hm.plan_pretrained("model.gguf", **options)
print(plan.summary())

with hm.from_pretrained("model.gguf", **options) as model:
    print(model.memory_summary())
    for fragment in model.stream("The capital of France is", max_tokens=12):
        print(fragment, end="", flush=True)
    print()
```

Text streaming buffers partial UTF-8 sequences. A token-ID prompt yields generated IDs instead. Use a context manager for the model and any manually created caches. Close an abandoned stream with `stream.close()` to release its pages immediately.

## What counts toward the budget

- An integer means bytes. `GB` and `GiB` use decimal and binary units respectively. `device="auto"` selects an available WebGPU adapter first and otherwise uses CPU. Omitting the device keeps the CPU default.
- A GPU budget counts the model's accelerator weight buffers plus every open cache's accelerator KV buffers. On a CPU-only mesh it counts logical CPU weights and KV. The cap is per model. Leave additional room for host weights, the mapped file, tokenizers, driver allocations, temporary tensors, logits and attention workspaces. On unified-memory systems both CPU and GPU allocations use physical RAM.
- `reserve_tokens` sets the total planned cache capacity across requests. It defaults to up to 1,024 tokens rounded to 16-token pages. Use a page-aligned value. The actual reservation is `num_pages * page_size`. Every cache creation checks the combined live allocation. Use `model.cache_pages(tokens, page_size=16)` to size one request and sum across concurrent slots. An oversized request raises `BufferError`.
- On a single GPU, `offload="auto"` places leading decoder layers and their KV pages on CPU until the remaining accelerator buffers fit. An integer fixes the number of CPU layers. The default of zero requires the full model to fit. When all layers move to CPU, the vocabulary also moves. Placement is fixed at load time. Changing a cache size never migrates live pages. Mixed placement uses host reductions and can be much slower. CPU layers store FP16 requests in FP32. The plan includes this difference.
- For mapped GGUF blocks and dense SafeTensors, a single WebGPU destination receives aligned row chunks. `staging_bytes` bounds each mapped write and must fit one aligned row group, including a full head for rotary reordering. The runtime reports `largest_mapped_upload`. Explicit weight requantization, native Metal and CPU conversion use separate native blocks. The staging setting does not limit total process memory.
- On one fully resident WebGPU adapter, plans within a cache reuse compatible buffers. `cache.execution_stats` reports `scratch_bytes` and `scratch_reuses`. The cache frees a shared buffer when its last plan goes away. Separate caches never share mutable scratch or KV.

## KV compression and sliding attention

The default remains FP32 with full causal attention. For imported models or `hm.tensor_parallel`, choose `kv_dtype="int8"` or `"int4"` on CPU or WebGPU. Native Metal supports FP32 and FP16 KV. The weight format is independent of the KV setting. Keys are quantized after rotary encoding. Each token stores separate K and V scales. INT8 uses one FP32 scale per head. INT4 uses one FP32 scale per group of up to 16 values. Groups occupy whole 32-bit words. Attention unpacks only the values it needs.

```sh
python3.15 -m mini_gpt.benchmark_context model.gguf --device webgpu --kv-dtype int8 --sliding-window 512 --lengths 128 512 1024 --steps 8 --repeats 3
python3.15 -m mini_gpt.serve --gguf model.gguf --device auto --kv-dtype int8 --sliding-window 512 --page-size 16 --pages 132 --batch-size 4 --memory-budget 2GiB --offload auto
```

`sliding_window=W` lets a query see at most W keys, including itself. Absolute rotary positions advance across page evictions. A slot needs at most `1 + ceil((W - 1) / page_size)` pages, bounded by the original model context. The extra space permits one partially filled page at the boundary. For W of 512 and pages of 16 tokens that is 33 pages per long request. The scheduler chunks large prompts and reclaims pages as it goes. A direct append spanning multiple rotations saves committed pages for rollback and can temporarily use additional host memory.

This changes full-attention model behavior and does not extend the model's trained context. The scheduler retains its existing replay policy at the model context limit. Explicit prefix forks retain copy-on-write behavior. Automatic prefix matches stop while an evicted history is live so equal suffixes from different histories cannot alias. Hemera continues to reject checkpoints with unsupported architecture-specific attention settings.

## Local validation

On one Apple M1 Pro using WebGPU over Metal, the Qwen3 1.7B Q4_K_M checkpoint used 1,276,487,680 bytes of weights. The table shows the actual KV allocation for 64 positions, including scale words. Each comparison evaluated eight next-token predictions for each of four short prompts, always feeding the FP32 choice into the next step so all variants saw the same history.

| KV format | Bytes per token | KV for 64 tokens | Reduction from FP32 | Same top prediction |
|---|---:|---:|---:|---:|
| FP32 | 229,376 | 14 MiB | 0% | 32/32 |
| INT8 | 59,136 | 3.609375 MiB | 74.22% | 30/32 |
| INT4 | 43,008 | 2.625 MiB | 81.25% | 28/32 |

These small checks measure agreement with the same model under FP32 KV. They do not establish accuracy on a task. Use FP32 when reproducing results and evaluate compression on representative inputs.

The [Qwen3 4B Q4_K_M checkpoint](https://huggingface.co/bartowski/Qwen_Qwen3-4B-GGUF/blob/cb76885dc66d50759b207c5a48c4e78dfa00c638/Qwen_Qwen3-4B-Q4_K_M.gguf) used two local projection partitions on one GPU. Device weights occupied 2,491,360,768 bytes. Its 64-token INT8 cache occupied 4,866,048 bytes. WebGPU INT8 KV and Blood CPU FP32 KV agreed on all four greedy IDs after “The capital of France is”. GPU validation used one Mac. NVIDIA, Vulkan hardware and multiple physical GPUs remain untested.

### Placement and attention window checks

With a 100 MiB accelerator budget, 1,024 reserved slots and INT8 KV, the SmolLM2 135M Q4_K_M plan placed four layers on CPU and 26 on WebGPU. The estimated persistent device allocation was 104,292,096 bytes. The installed starter loaded that placement and generated four tokens.

SmolLM2 ended its reply immediately when a 32-token window hid the start of a 37-token chat prompt. CPU and WebGPU both produced the end token with FP32 and INT8 KV. With either full attention or a 64-token window on WebGPU it replied “The capital of France is Paris.” A window can discard important instructions even on a short prompt. Keep full attention unless you have evaluated a shorter window on your workload.

The local server completed four requests with INT8 KV, two WebGPU partitions and a 64-token window. An 89-token prompt crossed the window boundary and returned the same text as standalone generation. The server peaked at 17 four-token pages with a single active request and released all pages.
