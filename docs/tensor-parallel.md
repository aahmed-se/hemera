# Tensor parallel inference in Hemera

See [tensor-parallel training](tensor-training.md) to split individual weights within a layer on local streams.

For imported decoders, see [planning inference memory](inference-memory.md) for CPU layer placement, compressed KV, streaming and sliding windows. The default uses full attention and FP32 KV.

A `DeviceMesh` names the ranks that share one decoder. Use repeated CPU ranks to test the partitioning on one machine. For separate GPUs, use distinct WebGPU adapters. Tensor parallelism here is for inference. The training and expert-parallel APIs have their own execution paths.

## Run the same model on two CPU ranks

```python
import hemera as hm
from mini_gpt.finetune import read_base
from mini_gpt.model import DEMO

model = read_base(DEMO).eval()
ids = hm.ByteTokenizer.encode("The model ")
mesh = hm.DeviceMesh.cpu(2)
with hm.tensor_parallel(model, mesh) as parallel:
    assert parallel.generate(ids, 4) == model.generate(ids, 4)
    with parallel.cache(page_size=4, num_pages=8, max_sequences=2, share_prefix=True) as cache:
        cache.append({0: ids})
        cache.fork(0, 1)
        logits = cache.append({0: [65], 1: [66]})
        print(logits.shape, cache.page_refcounts)
        print(cache.execution_stats, cache.transfers)
```

Use `hm.DeviceMesh(["cpu", "webgpu:0"])` for a mixed mesh. On a machine with two NVIDIA Vulkan adapters, use `hm.DeviceMesh(["nvidia:0", "nvidia:1"])`. Install the optional WebGPU extra first. Aliases resolving to the same adapter are rejected. The loader also rejects mixing native Metal and a WebGPU Metal adapter on a mesh because they may identify the same device. There is no CUDA, NCCL or automatic device substitution.

## Linear layers and collectives

```python
import hemera as hm

mesh = hm.DeviceMesh.cpu(2)
x = hm.randn((3, 5))
w = hm.randn((7, 5))
with mesh.shard(w, axis=0) as columns, mesh.shard(w, axis=1) as rows:
    print(columns.linear(x).shape, rows.linear(x).shape)
    print(columns.gather().shape)
```

Linear weights have shape [output features, input features]. A column-parallel layer partitions output features along weight axis 0 and gathers the result. A row-parallel layer partitions input features along weight axis 1 and sums partial results. `DistributedTensor` holds untracked FP32 shards. `gather()` and `mesh.all_reduce(parts)` return host tensors. For multi-rank execution the decoder sends the common residual to all ranks on the next branch.

The decoder partitions query heads together with their KV groups. Each rank owns local Q, K, V and output slices, gate and up rows, down columns, and a vocabulary range. A rank can own multiple groups when a projection would otherwise exceed the native block limit. The number of physical ranks cannot exceed the number of KV heads. Uneven groups are supported. Each rank stores its own KV history and applies the same transactional page plan, including partial-page copy-on-write. FP16 KV requires all ranks to be GPUs. Projection storage supports FP32, packed INT4 or INT8 and the ten [GGUF block formats](gguf.md). Quantization respects original group boundaries even when a rank owns only part of a group.

## Memory and communication

With one WebGPU adapter the [resident decoder](gguf.md) keeps embeddings, attention, feed-forward projections, normalization, residuals and the output head on device. One compute submission handles a complete tile across all layers. Greedy generation returns token IDs. Explicit logit requests and sampled batches return logits.

By default Hemera chooses enough partitions to keep each local projection within the native 16,777,216-element limit. You can pass `partitions=N` to `hm.tensor_parallel`, `hm.from_pretrained` or `hm.from_gguf`. The requested count must cover all ranks and fit the KV heads, feed-forward channels and vocabulary. Every local slice must fit the native limit. Partitions map to ranks in round-robin order. If one KV group alone exceeds the limit, the model is still unsupported.

One WebGPU rank reuses scratch buffers sized to its widest partition. It accumulates local attention and feed-forward outputs in partition order before adding each residual once. The combined model must fit GPU memory. Partitioning can change floating-point accumulation and near-tied greedy decisions.

Native Metal and meshes with several physical ranks use host coordination. The host manages residuals, outer RMS normalization, sampling and reductions. Packed GGUF embedding tables on GPU ranks decode only requested rows and return them to the host. Other embeddings use host lookup. Projection weights and attention history for GPU ranks stay on their devices. After each branch the coordinator waits for every rank, sums in a stable order and adds the residual once. Two reductions per block and one final vocabulary gather are required for a multi-rank forward.

* `cache.execution_stats` reports physical ranks, projection partitions, vocabulary gathers, GPU submissions and plan reuse. `device_reductions` counts local elementwise sum operations across partitions on the resident path. `all_reduces` counts cross-rank reductions.
* `cache.transfers` separates GPU upload, input, partial-result, logit and token ID bytes. `collective_bytes` models the logical reduction and broadcast payload as twice the rank count minus two, times the FP32 activation bytes. It excludes the vocabulary gather. This logical estimate overlaps the transfer counters. Do not add them together.
* The profiler records each resident tile with its transfer and submission counts. For staged execution it records each branch with its layer, operation and collective payload. The HTML summary shows reduction counts and logical bytes. These are host-staged operations. The device driver can issue additional internal copies.

Default mesh caches reserve up to 1,024 token positions across slots, rounded to pages, with at least one page per slot. An explicit `num_pages` overrides this policy. Generation with a known request size budgets from that request. Each rank-local KV buffer must fit the native block limit. A CPU layer stores both K and V in one buffer. A GPU layer stores them separately. Packed GGUF vocabulary weights are uploaded once per GPU shard. Tied output and embedding weights share the same buffer. Dense embeddings use device lookup on the resident path and host lookup on the staged path. `weight_bytes` measures logical parameters, including replicated per-head gains. `device_bytes` is the model's allocated device weight payload.

Use the [checkpoint guide](huggingface.md) to reproduce the real-model checks. The development machine had one physical GPU. Multiple CPU ranks and mixed CPU/GPU ranks exercised the algorithm. The two-adapter integration test requires two physical WebGPU devices.
