# GPU inference in Hemera 0.37

Run the same dense decoder through direct generation, continuous batching or the local HTTP server. The weights and KV buffers stay on one GPU across scheduler ticks. The CPU manages page ownership, selects tokens from final logits and handles HTTP. No CUDA runtime is needed.

## Quick start

Install the matching Python 3.15+ wheel or build native ABI 11 with `make inplace` from a checkout. Use the bundled mini-GPT from the source tree or extracted starter.

```sh
python3.15 -m mini_gpt.generate --device metal --prompt "The model " --tokens 6 --profile profiles/gpu
python3.15 -m mini_gpt.serve --device metal --port 8000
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

model = read_base(DEMO).eval()
prompts = [hm.ByteTokenizer.encode(t) for t in ("The model ", "A tensor ")]
answers = model.generate_batch(prompts, 6, device="metal", page_size=4)
print([hm.ByteTokenizer.decode(seq) for seq in answers])

with hm.ContinuousBatcher(model, device="metal", max_batch_size=2,
                          max_batch_tokens=4, page_size=4) as engine:
    first = engine.submit(prompts[0], 6)
    second = engine.submit(prompts[1], 6)
    engine.step()
    assert engine.cancel(first)
    while engine:
        for event in engine.step():
            assert event.request_id == second
            print(event.token_id)
    assert engine.stats.used_pages == 0
    print(engine.cache.transfers)
```

`model.generate(prompt, 6, device="metal")` selects the paged path for one request. The paged APIs inherit the active backend when the device is omitted. Explicit `device="cpu"` selects CPU even in a GPU context. `PagedKVCache`, `ContinuousBatcher` and `InferenceServer` accept the same device selectors. Use one batcher per device. Closing a batcher cancels pending work and releases owned device buffers.

## What crosses the device boundary

1. Construction uploads an immutable FP32 snapshot once and allocates a fixed pool for every layer. The model passed to the constructor remains owned by the caller.
2. Each tick reserves a candidate page table through Blood, then uploads token IDs, positions, final-row indices and address metadata. Only newly appended key and value rows are copied into the pool, directly on the GPU.
3. Embedding lookup, weighted RMSNorm, projections, RoPE, causal grouped-query attention, residuals, SwiGLU and the tied vocabulary projection execute on the GPU. Metal gathers through a shared index vector per active slot and bounds score tiles to 64 queries. WebGPU streams the paged keys and values with online softmax, one workgroup per query head.
4. The final logit row for each selected sequence returns to the host, including partial prefill chunks. The host checks for nonfinite results before committing the candidate. A failed append can leave values past the committed length. They remain invisible and are overwritten before use.

The HTML profiler and JSON summary show input and logit bytes. The model upload is counted separately in the API. These counters cover logical payloads and exclude dispatch headers, internal copies and driver traffic. For three prompts with six ticks and a 256-token vocabulary, the downloaded logits total 3 × 6 × 256 × 4 = 18,432 bytes. Tests instrument GPU downloads to verify that no KV tensors or intermediate activations return to the host.

## Other model state

`ContinuousBatcher.from_state(state)` accepts a fresh implementation of `hm.DecodeState`. The batcher owns the state until close. Each implementation defines its own capacity, reservation cost, token budget and input window. The scheduler owns fairness, queuing, sampling, cancellation and request IDs.

* `prepare` initializes the request window. `chunk` selects input rows within a positive budget and returns a `DecodeChunk`. Its `ready` flag says whether to sample from this tick. A partial prefill must track or consume the processed prefix.
* `append` takes an ordered slot-to-token mapping and returns one logit row per selected slot, in that order. `advance` chooses the next window after sampling.
* `release` clears one slot. `close` releases owned resources. The existing page counters correspond to capacity units for custom state.

The built-in transformer replays the visible window when positions shift. A fixed-size recurrence can consume every input once and retain one state per slot. The test suite exercises that behavior with a small accumulator. Pretrained state space models and image inputs remain future work.

## Limits

GPU decoding currently requires a built-in dense FP32 model with tied embeddings and autocast disabled. Packed INT4, INT8, NF4, LoRA and QLoRA inference still use CPU. A merged dense adapter can be loaded as ordinary dense weights. MoE decoding and tensor parallelism are outside this release. Each tensor and the aggregate KV pool are limited to 16,777,216 elements. Metal limits each score tile to the same size. Use bounded prefill to limit temporary storage.

## Local measurements

On one M1 Pro with Python 3.15.3, the 26,784-parameter byte model gave the following results in one short loopback run. Each entry covers eight streaming requests of four output tokens each after one warmup. All 48 requests matched direct CPU generation, including usage, and no KV pages remained allocated after the runs.

| Path | One client, tokens/s | Four clients, aggregate tokens/s | Four clients, median first text |
|---|---:|---:|---:|
| Blood reference CPU | 2,306 | 5,404 | 1.57 ms |
| WebGPU on Apple Silicon | 107 | 277 | 19.88 ms |
| Native Metal | 3 | 11 | 395.95 ms |

Use CPU for the bundled demo. The native Metal implementation constructs and executes many small synchronous MPSGraph operations per tick. Graph reuse and fewer submissions are the next performance priorities. These small samples include client and loopback overhead and were collected during development with other local work running. They cannot predict larger model or NVIDIA performance.

To reproduce a row, run the following with `cpu`, `webgpu` or `metal`.

```sh
python3.15 -m mini_gpt.benchmark_server --device cpu --requests 8 --concurrency 4 --tokens 4 --out timings.json
```
