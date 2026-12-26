# GPU inference in Hemera 0.60

For imported decoders, see [planning inference memory](inference-memory.md) for CPU layer placement, compressed KV, streaming and sliding windows. The default uses full attention and FP32 KV.

Run a dense, INT4 or INT8 decoder through direct generation, continuous batching or the local HTTP server. Weights and KV buffers stay on one GPU across ticks. The CPU manages page ownership and HTTP. Greedy selection runs on the GPU. Temperature sampling uses the original per-request Python random generator. All paths are CUDA-free.

For [packed GGUF files](gguf.md), use `mini_gpt.pretrained` or `mini_gpt.serve --gguf`. That loader uses the mesh decoder. With one WebGPU adapter and one or more local partitions, greedy generation returns only token IDs and the residual stream stays on device. Native Metal and larger meshes use host reductions. The examples below use the separate single-device path for the bundled mini-GPT.

## Quick start

Install the matching Python 3.15+ wheel or build native ABI 22 with `make inplace` from a checkout. Use the bundled mini-GPT from the source tree or extracted starter.

```sh
python3.15 -m mini_gpt.generate --device metal --format int4 --kv-dtype float16 --prompt "The model " --tokens 6 --profile profiles/gpu
python3.15 -m mini_gpt.serve --device metal --format int8 --kv-dtype float16 --port 8000
```

From another terminal run `python3.15 -m mini_gpt.client --stream --prompt "The model "`. Inspect `/metrics` for device selection, active and reserved pages, and transfer counters. Stop the server with Ctrl-C.

| Device | Requirements |
|---|---|
| `cpu` | Default. Blood CPU reference, with parallel or Accelerate available through the backend context. |
| `metal` | Supported Mac with Metal and MPSGraph. No extra Python packages. |
| `webgpu` or `webgpu:0` | Install the optional dependency with `python3.15 -m pip install 'wgpu>=0.33,<0.34'`. Select a hardware adapter. |
| `vulkan:0` or `nvidia:0` | Same extra plus a working Vulkan driver. The NVIDIA selector also checks the vendor. Hardware validation is pending. |

The device index is relative to the selected filter. Check available devices with `python3.15 -c 'import hemera as hm; print(hm.available_backends(), hm.webgpu.adapters())'`. The CPU and GPU can differ numerically. Near ties can change the selected token.

## Python

```python
import hemera as hm
from mini_gpt.finetune import read_base
from mini_gpt.model import DEMO

model = hm.nn.QuantizedLM(read_base(DEMO), "int4", block_size=32).eval()
prompts = [hm.ByteTokenizer.encode(t) for t in ("The model ", "A tensor ")]
answers = model.generate_batch(prompts, 6, device="metal", page_size=4, kv_dtype="float16")
print([hm.ByteTokenizer.decode(seq) for seq in answers])

with hm.ContinuousBatcher(model, device="metal", max_batch_size=2,
                          max_batch_tokens=4, page_size=4, kv_dtype="float16") as engine:
    first = engine.submit(prompts[0], 6)
    second = engine.submit(prompts[1], 6)
    engine.step()
    assert engine.cancel(first)
    while engine:
        for event in engine.step():
            assert event.request_id == second
            print(event.token_id)
    assert engine.stats.used_pages == 0
    print(engine.cache.transfers, engine.cache.execution_stats, engine.cache.prefix_stats)
```

`model.generate(prompt, 6, device="metal")` selects the paged path for one request. The paged APIs inherit the active backend when the device is omitted. Explicit `device="cpu"` selects CPU even in a GPU context. `PagedKVCache`, `ContinuousBatcher` and `InferenceServer` accept the same device selectors. Use one batcher per device. Closing a batcher cancels pending work and releases owned device buffers.

## Execution and memory

* **Packed weights.** The snapshot contains the original INT4 nibbles or INT8 bytes and one FP32 scale per group. Embeddings, the tied output matrix and norms stay in FP32. No dense projection copy is uploaded. WebGPU unpacks the code and applies its scale inside each dot product. Metal performs unpack, scaling and matrix multiplication in one MPSGraph. The Metal compiler can allocate a temporary dense tensor, so budget additional scratch space.
* **Reusable plans.** Each decoder keeps up to eight plans keyed by input rows, a power-of-two history bucket capped at pool capacity, output rows and sampling mode. A Metal plan retains the graph, queue, bindings and scratch. WebGPU caches pipelines across shapes and encodes all layers in one compute pass with reusable buffers and bind groups. A new shape can take longer, particularly on Metal.
* **Shared attention.** The [live page table](inference.md) finds overlapping histories. Each tile uses one index per distinct physical history row before bucket padding. Causal masks exclude unrelated histories and future keys. Metal gathers a panel and computes grouped attention. WebGPU streams the panel through workgroup memory, sharing a KV head across up to 32 query rows and computing online softmax. The decoder splits oversized prefills into bounded tiles.
* **Storage precision.** The default `kv_dtype="float32"` is supported everywhere. GPU `"float16"` halves the allocated KV bytes. Attention and projection arithmetic remain FP32. WebGPU packs two half values into each 32-bit word. The caller still owns its original model and can release it once the snapshot is constructed.

## Transfers and profiling

Each tile uploads token IDs, positions, final-row indices and page or mask metadata. Forking a shared tail copies the visible KV rows directly on the GPU. On success the scheduler publishes the new lengths and ownership. If a call fails, data past the committed length remains invisible and is overwritten before reuse.

The low-level `PagedKVCache.append` always returns logits. In a batcher, a greedy tick reads back one four-byte ID per unique output row. Identical prompts can share one row. If any ready request uses a nonzero temperature the tick returns logits for host sampling. An unfinished prefill chunk may also produce a row that the scheduler discards. The model upload and decode counters measure logical payloads. They exclude alignment padding, driver traffic and internal copies.

Inspect `transfers`, `prefix` and `execution` in the generator output or server metrics. `submissions` counts explicit decoder command batches per tile. WebGPU uses one submission. Native Metal uses a graph run and one KV blit, with an extra blit for a divergent partial page. These counters exclude readback commands issued internally by drivers. The HTML report and JSON summary separate input bytes, logit bytes and token ID bytes. The sample with three prompts, six greedy ticks and a 256-token vocabulary downloaded 72 bytes of IDs. Returning every logit would take 18,432 bytes.

## Other model state

`ContinuousBatcher.from_state(state)` accepts a fresh implementation of `hm.DecodeState`. The batcher owns the state until close. Each implementation defines its own capacity, reservation cost, token budget and input window. The scheduler owns fairness, queuing, sampling, cancellation and request IDs.

* `prepare` initializes the request window. `chunk` selects input rows within a positive budget and returns a `DecodeChunk`. Its `ready` flag says whether to sample from this tick. A partial prefill must track or consume the processed prefix.
* `append` takes an ordered slot-to-token mapping and returns one logit row per selected slot, in that order. `advance` chooses the next window after sampling.
* `release` clears one slot. `close` releases owned resources. The existing page counters correspond to capacity units for custom state.

The built-in transformer replays the visible window when positions shift. A fixed-size recurrence can consume every input once and retain one state per slot. The [state-space decoder](state-space.md) uses this interface on the CPU. A hybrid model also retains K/V rows for its attention layers. Pretrained state-space import and image inputs remain future work.

## Limits

The single-graph GPU path requires a built-in decoder with tied embeddings and autocast disabled. NF4 and unmerged LoRA or QLoRA adapters use CPU. A merged dense adapter can be loaded as ordinary dense weights. For sharded inference and external weights use the separate [mesh decoder](tensor-parallel.md). MoE decoding remains unsupported. Each tensor and the aggregate KV pool are limited to 16,777,216 elements. Use bounded prefill for larger batches. Some macOS versions print `Failed to import MPS module` on graph compilation. On the development Mac the graphs still executed and passed numerical checks.

## Local measurements from v0.38

The bundled 26,784-parameter mini-GPT ran with INT4 weights on an M1 Pro, Python 3.15.3. CPU used FP32 KV and both GPU paths used FP16 KV on the same hardware. All 48 loopback completions matched the corresponding CPU token streams after text decoding. Each cell for throughput covers eight requests of four generated tokens after one warmup. The run included client overhead, new shape compilation and other local work.

| Path | One client, tokens/s | Four clients, aggregate tokens/s | Four clients, median first text |
|---|---:|---:|---:|
| Blood reference CPU | 1,548 | 3,036 | 2.65 ms |
| WebGPU on Apple Silicon | 92 | 462 | 12.18 ms |
| Native Metal | 49 | 56 | 66.70 ms |

The second test timed four prompts with a shared 16-byte prefix and different final bytes. Each produced four greedy tokens. Both modes returned the same IDs as CPU. Sharing cut forwarded rows from 80 to 32 and peak live pages from 20 to 8. Reservations and the fixed pool allocation stayed the same. The table reports median end-to-end batch latency over 11 repetitions after one warmup per mode.

| Path | Independent pages | Shared pages |
|---|---:|---:|
| Blood reference CPU | 1.30 ms | 0.93 ms |
| WebGPU | 8.47 ms | 7.61 ms |
| Native Metal | 20.27 ms | 23.54 ms |

CPU is the fastest option for this tiny demo. Sharing saved work in all three cases. On Metal the shared batch took longer. These samples cannot predict larger-model or NVIDIA performance. To reproduce the GPU rows, choose `metal` or `webgpu`. For CPU use `--device cpu --kv-dtype float32`.

```sh
python3.15 -m mini_gpt.benchmark_server --format int4 --device webgpu --kv-dtype float16 --requests 8 --concurrency 4 --tokens 4 --out timings.json
python3.15 -m mini_gpt.compare_prefix --format int4 --device webgpu --kv-dtype float16 --repeats 11 --out prefix.json
```
