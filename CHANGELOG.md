# Hemera milestones

| Version | Main additions |
|---|---|
| 0.60 (development) | [Combined parallel training](docs/parallel-training.md) with process groups, tensor-sliced pipeline stages, valid-token weighting, coordinated retries and restart across data and pipeline partitions. Blood ABI 22. |
| 0.59 (development) | [Tensor-parallel training](docs/tensor-training.md) with vocabulary-parallel cross entropy, grouped attention and feed-forward splits, tied weights, a memory planner and rank-local checkpoints. Blood ABI 22. |
| 0.58 (development) | [Online attention on resident streams](docs/online-attention.md) with bounded score tiles, FP32 row statistics, grouped-query reverse replay and a 4,096-token memory audit. Blood ABI 21. |
| 0.57 (development) | [Compact activation storage](docs/activation-storage.md) on CPU, Metal and WebGPU. FP16 and BF16 checkpoint boundaries and stage transfers, FP32 gradient accumulation, overflow retry and benchmark. Blood ABI 20. |
| 0.56 (development) | [Selective state-space training](docs/state-space.md), a Mamba-style mixer, hybrid language models, continuous batched generation and a CPU starter. Blood ABI 19 adds scan, time concatenation, softplus, and position offsets. |
| 0.55 (development) | [10M decoder baseline](docs/indexed-resident.md), global clipping across resident stages, nonfinite update retry, fused CPU AdamW in Blood and clean-process export verification. |
| 0.54 (development) | [Indexed resident training](docs/indexed-resident.md) with packed BPE samples, a warmup and cosine schedule, resumable cursors and token-order fingerprints. |
| 0.53 (development) | [Schedule tuning](docs/indexed-resident.md) with paired trials, held-out inputs, per-stream budgets, bounded pipeline windows and stage timings. |
| 0.52 (development) | [Pipeline training](docs/pipeline.md) with one forward and one backward in steady state, asynchronous host transfers, token-weighted gradients, per-stage timelines and a paired benchmark. |
| 0.51 (development) | [Sharded resident training](docs/sharded-training.md) with layer placement, local optimizer state, stage transfer profiling and portable SafeTensors shards. |
| 0.50 (development) | [Activation checkpointing and chunked loss](docs/activation-checkpointing.md) for resident dense and adapter training, with live buffer counters and a paired benchmark. Requires Blood ABI 18. |
| 0.49 (development) | [Resident LoRA and QLoRA](docs/resident-adapters.md) on CPU, WebGPU and Metal. Adds packed projection gradients, adapter-only exports, resumable AdamW state and storage counters. Requires Blood ABI 17. |
| 0.48 (development) | [Resident decoder training](docs/resident-training.md) with batched grouped-query attention, bounded query tiles, grouped WebGPU commands, host-compatible optimizer checkpoints and transfer counters. |
| 0.47 (development) | [Speculative decoding](docs/speculative.md) with a smaller model or prompt lookup, batched verification, adaptive width, seeded sampling, stream cleanup and profile counters. |
| 0.46 (development) | [Compressed KV pages and sliding attention](docs/inference-memory.md) on CPU and WebGPU, absolute rotary positions, rollback during eviction and CPU placement of KV with its layer. |
| 0.45 (development) | [Inference memory planning](docs/inference-memory.md), bounded mapped uploads, scratch reuse, CPU layer offload, streaming text and Qwen3 1.7B and 4B checks. |
| 0.44 (development) | [WebGPU inference](docs/gguf.md) across multiple local partitions with on-device sums, tiled prompt projections, compact page tables and parallel long-context attention. |
| 0.43 (development) | [Fused WebGPU decoding](docs/gguf.md) for single-partition models, GPU residuals and RMS normalization, parallel short-batch attention, chunked vocabulary lookup and greedy token readback. |
| 0.42 (development) | [GPU GGUF inference](docs/gguf.md) with packed embeddings, projections and output heads. Ten GGML formats run on Metal and WebGPU, with mixed CPU/GPU meshes, FP16 KV and scale validation before upload. |
| 0.41 (development) | [GGUF inference](docs/gguf.md) for selected Llama and Qwen3 checkpoints, split files, embedded byte BPE, ten GGML block types, packed CPU tensor parallelism and explicit GPU conversion |
| 0.40 (development) | [Hugging Face import](docs/huggingface.md) for selected Llama and Qwen3 models, indexed SafeTensors, byte-level BPE, model-aware text and chat serving, independent Transformers comparisons |
| 0.39 (development) | [Tensor parallelism](docs/tensor-parallel.md) with device meshes, row and column parallel linear operations, sharded grouped attention, rank-local KV, packed weights, profiled host reductions and 64-bit mapped weight offsets |
| 0.38 (development) | [Packed INT4 and INT8 GPU inference](docs/gpu-inference.md) on Metal and WebGPU, FP16 KV storage, greedy token readback, cached execution plans and [live prefix sharing](docs/inference.md) with copy-on-write |
| 0.37 (development) | [GPU-resident KV cache and attention](docs/gpu-inference.md) for dense FP32 decoders, shared decode state, per-device serving, transfer counters and cancellation tests |
| 0.36 (development) | [CUDA-free inference server](docs/server.md) with a shared paged decoder, text and chat completions, SSE, stop strings, disconnect cancellation, capacity limits and metrics |
| 0.35 (development) | [Graph compilation and kernel fusion](docs/compiler.md) with bounded execution plan reuse, fused gradients, stream SwiGLU, profiler counters and paired benchmarks |
| 0.34 (development) | [Local expert parallelism](docs/experts.md) with host-staged dispatch and reverse, per-device streams, versioned weight caches, placement-independent checkpoints and per-worker profiling |
| 0.33 (development) | [Paged KV caching and continuous batching](docs/inference.md) with chunked prefill, cancellation, per-request sampling, packed weights and inference profiles |
| 0.32 (development) | [LoRA and QLoRA](docs/adapters.md) with frozen dense decoders, adapter-only SafeTensors, exact trainer resume, FP32 merge and mini-GPT fine-tuning |
| 0.31 (development) | [Weight quantization](docs/adapters.md) with INT8, INT4, NF4, direct packed CPU forward and backward, and standalone compressed decoders |
| 0.30 (development) | [Training profiler](docs/fabric.md) with per-rank timelines, communication bytes, sampled steps, stream activity, an offline report and Perfetto traces |
| 0.29 (development) | [Linux RDMA and TCP](docs/fabric.md) with explicit rendezvous, verbs device enumeration, external ranks and sharded training over rdma-core rsockets |
| 0.28 (development) | [Sharded optimizer state](docs/distributed.md), per-worker memory estimates and collective checkpoint directories with checksum validation |
| 0.27 (development) | [Multi-device mini-GPT training](docs/distributed.md), token-weighted gradient buckets, uneven batches and synchronized FP16 retries |
| 0.26 (development) | [Online attention](docs/precision.md) with bounded CPU score tiles, replayed gradients, resident query tiling and memory estimates |
| 0.25 (development) | [Mixed-precision training](docs/precision.md) for FP16 and BF16 projections, FP32 optimizer state, loss scaling, overflow retries and resumable training |
| 0.24 (development) | [Grouped matrix products](docs/moe.md) with variable row counts, CPU spans, Metal and WebGPU batches, reverse-mode gradients and paired benchmarks |
| 0.23 (development) | [Mixture of Experts](docs/moe.md) with top-k routing, shared experts, auxiliary losses, expert counts and resumable mini-MoE training |
| 0.22 (development) | [Muon and hybrid Muon with AdamW](docs/muon.md), resident matrix updates, optimizer memory estimates, exact training resume and a paired mini-GPT benchmark |
| 0.21 (development) | [Resident decoder operations](docs/resident-training.md), integer token buffers, embedding lookup with repeated-ID gradients, RMSNorm, RoPE, SwiGLU and masked token cross entropy |
| 0.20 (development) | [Resident FP32 training](docs/resident-training.md), reverse-mode stream operations, SGD, Adam and AdamW, a causal decoder example and native Metal backward and AdamW APIs |
| 0.19 (development) | [Asynchronous streams](docs/streams.md) for CPU, Metal and WebGPU, dependency tracking, bounded buffer reuse and native Blood Metal submissions |
| 0.18 (development) | [Device-aware tensors](docs/devices.md), explicit uploads and downloads, residency contracts, indexed GPU plans and batched WebGPU products |
| 0.17 (development) | [Decoder memory planning](docs/planning.md) in Blood and Python, hardware budgets, GPU transfer estimates and mini-GPT preflight |
| 0.16 (development) | Parallel Blood matrix products, SIMD AdamW, transposed CPU projections and a 10M-parameter training comparison |
| 0.15 (development) | Decoder block replay, fused residual dropout and token loss, gradient workspace reuse and lower-copy clipping |
| 0.14 (development) | Token-weighted gradient accumulation, warmup schedules and exact update-boundary resume |
| 0.13 (development) | Memory-mapped token caches, ordered parallel preparation, packed sequences and seekable shards |
| 0.12 (development) | Arrow IPC datasets, byte-pair tokenization, streaming language-model batches and Safetensors weights |
| 0.11 (development) | Integer, Boolean, FP16 and BF16 storage, dtype contracts, CPU DLPack and mixed-type Python checkpoints |
| 0.10 (development) | Buffer ingestion, storage accounting, shared CPU views and differentiable slices |
| 0.9 | Native greedy decoding with a per-call KV cache, tiled CPU attention, SIMD matrix multiplication, fused decoder operations and reproducible PyTorch benchmarks |
| 0.8 | Offline mini-GPT starter, row-wise attention with recomputed gradients, FP16 matrix inputs, persistent Metal and WebGPU buffers, Vulkan support for NVIDIA and synchronous data parallelism |
| 0.7 | Causal decoder, rotary positions, grouped-query attention, RMSNorm, SwiGLU, tied embeddings, byte batches and sampling |
| 0.6 | AdamW, global gradient clipping, dropout, train/eval modes, padding masks, ignored token targets and reproducible checkpoint resume |
| 0.5 | Python 3.15 shape contracts, Metal, embeddings and transformer encoders |
| 0.4 | Convolution, pooling, data loaders and portable checkpoints |
| 0.1–0.3 | Tensors, autograd, gradient checks, dense layers and optimizers |

## Upgrading to 0.9.0

Install the matching Python wheel, or run `make inplace` after updating the source. The Python wrapper needs two new native exports. Custom Blood `Compute` layers need an `exp` implementation, and exhaustive matches on `Error` need to handle `NonfiniteLogits`.

The built-in FP32 CPU decoder reuses keys and values until the context slides. At that point it rebuilds the visible window. Greedy generation uses the existing Python API. Blood callers can use `BoundLM.greedy`. See the [language model guide](docs/language-models.md) and [benchmark protocol](benchmarks/).
