# Hemera

A small tensor and automatic differentiation engine written in [Blood](https://github.com/anomalyco/blood). Train a decoder in Python or Blood, then follow its gradients all the way down to the kernels. The reference CPU backend is pure Blood and the Python API uses the same engine.

[Download wheels](https://github.com/aahmed-se/hemera/releases/tag/v0.60.0) · [Mini-GPT](mini_gpt/) · [Python and Blood APIs](docs/guide.md) · [Build](docs/build.md) · [GPU execution](docs/execution.md) · [Test results](docs/CHECKS.md)

## Install Hemera 0.60.0

Use Python 3.15 or newer. Download the [wheel for your platform](https://github.com/aahmed-se/hemera/releases/tag/v0.60.0) and run these commands outside the source checkout. This example uses macOS 15+ on Apple Silicon.

```sh
python3.15 -m pip install --no-index ./hemera_blood-0.60.0-py315-none-macosx_15_0_arm64.whl
python3.15 -c 'import hemera as hm; print(hm.__version__, hm.available_backends())'
```

The CPU backend is included. The [platform guide](docs/build.md#cross-compilation) covers Windows, Linux with glibc or musl, and macOS on x86-64 and ARM64. The [mini-GPT starter](mini_gpt/) and examples are in the source archive. For a source checkout, run `make inplace PYTHON=python3.15` before importing the local package.

## Release highlights

Hemera 0.60 adds [combined data, pipeline and tensor parallelism](docs/parallel-training.md). Use `python3.15 -m mini_gpt.train_indexed --out runs/pair --replicas 2 --steps 3 --export` for two CPU processes. The replicas share a global sample cursor and weight each gradient by its valid targets. Restart with a different number of replicas or pipeline stages. Physical multi-GPU and multi-host validation remains open.

Hemera 0.59 introduced [tensor-parallel decoder training](docs/tensor-training.md). Split attention, feed-forward projections and vocabulary rows across local streams. Try `python3.15 -m mini_gpt.train_indexed --out runs/tp --tensor-parallel --devices cpu cpu --steps 3 --export`. Tied embeddings share weights and gradients. The first implementation stages communication through the host.

Hemera 0.58 introduced [online attention for resident training](docs/online-attention.md) on CPU, Metal and WebGPU. Set `--attention online` to bound score tiles along both axes. Run `python3.15 -m mini_gpt.benchmark_attention` to compare peak live buffers, time and gradients through 4,096 tokens. The default keeps the existing query-only tiling.

Hemera 0.57 introduced [compact activation storage](docs/activation-storage.md) for resident training. Use `--activation-dtype float16` or `--activation-dtype bfloat16` to halve the payload of each retained block boundary and both directions of stage traffic. FP32 remains the default.

Hemera 0.56 introduced [state-space and hybrid decoders](docs/state-space.md). Train a gated selective mixer on the Blood CPU tape, carry gradients through chunks, and generate from a fixed-size recurrent state or a combination of recurrence and cached attention. Try `python3.15 -m mini_gpt.train_hybrid --steps 20`.

Hemera 0.55 introduced a [10M-parameter training recipe](docs/indexed-resident.md), global gradient clipping and recovery after a nonfinite gradient. Version 0.54 connects indexed BPE datasets to the resident trainer. Version 0.53 compares schedules on disposable models under a per-stream memory budget. See the [roadmap](docs/roadmap.md) for remaining work.

Hemera 0.52 introduced [pipeline training](docs/pipeline.md) to the sharded decoder. Overlap microbatches on local streams, measure host overlap by stage and switch schedules when resuming. Sequential training remains the default. See the [training roadmap](docs/roadmap.md) for the proposed next phases.

Hemera 0.51 introduced [layer-wise sharded training](docs/sharded-training.md) across local CPU, WebGPU and Metal streams. Each stage owns its layers, gradients and optimizer state. Plan the split offline and resume from a different device layout. Hidden states and their gradients travel through host memory.

Hemera 0.50 introduced [activation checkpointing and chunked loss](docs/activation-checkpointing.md) for resident dense, LoRA and QLoRA training. Replay decoder blocks during backward, compute the vocabulary loss in smaller groups of tokens, or combine both options. The benchmark measures how much memory and throughput change on your machine.

Hemera 0.49 introduced [resident LoRA and QLoRA training](docs/resident-adapters.md) on CPU, WebGPU and native Metal. Fine-tune the bundled Mini-GPT with 896 trainable parameters. Keep the frozen projections in NF4, INT4, INT8 or FP32 and export an adapter that verifies the base weights when loaded.

Hemera 0.48 introduced [resident Mini-GPT training](docs/resident-training.md) on CPU, Metal and WebGPU. A dense decoder can train on changing batches with grouped-query attention, AdamW or hybrid Muon and resumable checkpoints. Only token IDs and labels cross the stream boundary during fixed-shape updates.

Hemera 0.47 introduced [speculative decoding](docs/speculative.md) for single requests. Try prompt lookup on repetitive text or a smaller model with the same token IDs. The target checks several predictions in one pass. Use the paired benchmark to check speed and exact output IDs on your own prompts.

Hemera runs GGUF and SafeTensors text decoders on CPU, WebGPU and native Metal. [Plan model memory](docs/inference-memory.md) before loading a checkpoint. You can place leading layers and their KV pages on CPU, compress KV on CPU and WebGPU, or limit each query to a rolling window. FP32 KV and full causal attention remain the defaults. Use Python 3.15+ and Blood ABI 22. No CUDA runtime is required.

```sh
make inplace
python3.15 -m mini_gpt.train_indexed --out runs/indexed --steps 10 --accumulation 3 --export
python3.15 -m mini_gpt.verify_indexed runs/indexed
python3.15 -m mini_gpt.train_resident --devices cpu cpu --layers 4 --steps 4 --checkpoint-dir runs/shards
python3.15 -m mini_gpt.train_resident --devices cpu cpu --layers 4 --steps 2 --pipeline --accumulation 4 --profile runs/pipeline
python3.15 -m mini_gpt.train_resident --device cpu --steps 4 --checkpoint-blocks --loss-chunk-size 16
python3.15 -m mini_gpt.train_resident --device cpu --adapter nf4 --steps 8 --export runs/adapter.safetensors
python3.15 -m mini_gpt.train_resident --device cpu --steps 8 --checkpoint runs/resident.json
python3.15 -m mini_gpt.speculate ./model.gguf --draft lookup --tokens 24 --repeats 3
python3.15 -m mini_gpt.pretrained ./model.gguf --device auto --kv-dtype int8 --memory-budget 2GiB --offload auto --plan-only
python3.15 -m mini_gpt.pretrained ./model.gguf --mesh cpu cpu cpu --prompt "The capital of France is" --tokens 8
python3.15 -m mini_gpt.pretrained ./model.gguf --mesh webgpu --kv-dtype float16 --prompt "The capital of France is" --tokens 8
python3.15 -m mini_gpt.benchmark_context ./model.gguf --device webgpu --lengths 128 512 1024
python3.15 -m mini_gpt.serve --gguf ./model.gguf --port 8000
```

For the WebGPU example, install the optional dependency with `python3.15 -m pip install 'wgpu>=0.33,<0.34'`. On macOS, select `--mesh metal` to use the native backend without additional packages. On NVIDIA Vulkan, use `--mesh nvidia:0`. Packed Metal reduces stored weight bytes but has high graph execution costs on the test Mac. The [GGUF guide](docs/gguf.md) explains the tradeoffs and how to request FP32 expansion.

Version 0.40 introduced [Hugging Face checkpoints](docs/huggingface.md) for selected Llama and Qwen3 decoders. Version 0.39 added [tensor parallel inference](docs/tensor-parallel.md). Partition a model over CPU ranks or separate GPU adapters and inspect the collective and memory counters.

```sh
make inplace
python3.15 -m mini_gpt.pretrained HuggingFaceTB/SmolLM2-135M-Instruct --download --cache-dir runs/models --mesh cpu cpu cpu --chat --prompt "What is the capital of France?" --tokens 12
```

The download is optional. Pass a local checkpoint directory in place of the model ID for offline use. No Transformers, PyTorch or tokenizer library is needed at runtime.

Version 0.38 introduced [packed INT4 and INT8 projections](docs/gpu-inference.md) on Metal and WebGPU. The GPU decoder reuses execution plans and buffers, shares live prompt prefixes, stores KV pages in FP32 or FP16 and selects greedy tokens on the device. The [continuous batcher](docs/inference.md) also shares live pages on the Blood CPU backend.

```sh
make inplace
python3.15 -m mini_gpt.generate --device metal --format int4 --kv-dtype float16 --profile profiles/gpu
python3.15 -m mini_gpt.compare_prefix --device metal --format int4 --kv-dtype float16
python3.15 -m mini_gpt.serve --device metal --format int8 --port 8000
```

On a Vulkan system with the WebGPU extra, replace `metal` with `nvidia:0` or `vulkan:0`. Use `cpu` with FP32 KV for NF4 and unmerged adapters. The small bundled example runs fastest on CPU on the development Mac.

Version 0.36 added a [local inference server](docs/server.md) with streamed text and chat completions, bounded queues and continuous batching on the Blood CPU backend. Start with the bundled byte-level mini-GPT, packed weights, an adapter or a dense BPE training run.

```sh
make inplace
python3.15 -m mini_gpt.serve --port 8000
```

In another terminal, run `python3.15 -m mini_gpt.client --prompt "The model " --stream`. The bundled model demonstrates the protocol and is too small for conversational use.

Version 0.35 added [graph compilation and kernel fusion](docs/compiler.md). Wrap a tensor function with `hm.compile` or use `--compile` for mini-GPT. Execution plans reuse Blood bytecode across batches. The compiler can fuse SwiGLU, weighted RMSNorm and square reductions, including reverse-mode gradients.

```sh
make inplace
python3.15 -m mini_gpt.compare_compile
python3.15 -m mini_gpt.pretrain --preset moe --compile --steps 5 --pack --out runs/compiled
```

Version 0.34 added [single-host expert parallelism](docs/experts.md). A Blood CPU router sends selected rows to independent worker streams. Run the portable check on two CPU workers or use `--expert-devices nvidia:0 nvidia:1` with two NVIDIA Vulkan adapters and the WebGPU extra.

```sh
make inplace
python3.15 -m mini_gpt.pretrain --preset moe --expert-devices cpu cpu --steps 5 --out runs/experts
python3.15 -m mini_gpt.compare_experts
```

The grouped CPU path is faster for this tiny model on the development Mac. The new mode demonstrates placement, gradients, training and checkpoint portability. Transfers use host memory.

Version 0.33 added [paged KV caching and continuous batching](docs/inference.md). Run multiple prompts on the CPU with dense, packed or adapter weights. The scheduler can admit and cancel requests between steps.

```sh
make inplace
python3.15 -m mini_gpt.generate --format nf4 --prompt "The model " --prompt "Train " --profile profiles/decode
python3.15 -m mini_gpt.compare_inference
```

Open `profiles/decode/report.html` for the generated token rate, peak page use and scheduler timings. The [native Blood example](examples/native/paged.blood) shows how to append unequal chunks and reuse slots.

Version 0.32 added [LoRA and QLoRA](docs/adapters.md) for dense, tied decoders. Version 0.31 added packed INT8, INT4 and NF4 projections on the CPU. Fine-tune the bundled mini-GPT with Python 3.15+ and the reference Blood backend.

```sh
make inplace
python3.15 -m mini_gpt.finetune --out runs/nf4 --steps 40 --merge
python3.15 -m mini_gpt.finetune --out runs/nf4 --resume --steps 10
```

The default run trains 896 parameters. It writes a packed base, a separate adapter, an exact training snapshot and held-out loss measurements. Use `--format float32` in a new directory for ordinary LoRA. The [native Blood example](examples/native/adapters.blood) trains a rank-one update.

For [training profiles and optional Linux RDMA](docs/fabric.md), profile the bundled decoder with `python3 -m mini_gpt.pretrain --devices cpu cpu --shard-optimizer --pack --steps 20 --out runs/pair --profile profiles/pair --profile-warmup 2 --profile-steps 10`. Open `profiles/pair/report.html` for an offline comparison of the workers or use `trace.json` in Perfetto.

The [distributed trainer](docs/distributed.md) uses local socket pairs by default. Externally launched workers can select TCP or rdma-core rsockets for host-memory transfers over InfiniBand or RoCE. The Linux RDMA libraries are optional and loaded on demand. Use `--resume --out runs/pair` to restore the local example.

For [mixed precision and online attention](docs/precision.md), try `python3 -m mini_gpt.pretrain --precision bfloat16 --attention online --checkpoint-blocks --out runs/mixed --steps 20 --pack`. Run `python3 -m mini_gpt.compare_precision` to measure validation loss, training speed and attention memory on your CPU. FP32 remains the default.

The [mini-MoE preset](docs/moe.md) selects two of four experts for each token. Run `python3 -m mini_gpt.pretrain --preset moe --steps 20 --pack --out runs/moe` to train with the bundled data. Use `python3 -m mini_gpt.compare_moe` to measure dense and sparse decoder performance.

For [Muon with AdamW](docs/muon.md), use `--optimizer muon` for hidden projection matrices and keep AdamW for embeddings, normalization weights and the output head. AdamW remains the default. Run `python3 -m mini_gpt.compare_optimizers` to compare held-out loss, throughput and optimizer state on the same training batches.

The [resident decoder](mini_gpt/resident.py) takes integer token IDs and trains with tied embeddings, RMSNorm, rotary attention, SwiGLU and masked token loss. [Training on a stream](docs/resident-training.md) keeps the forward pass, gradients, parameters and optimizer buffers on the selected device. Try `--device metal` on a compatible Mac or `--device nvidia:0` with the WebGPU extra and an NVIDIA Vulkan driver.

Build with Python 3.15+ and Blood 0.0.22. Try the [double-buffered pipeline](examples/pipeline.py) and the resident training example on CPU first. The remaining commands [estimate training memory](docs/planning.md), then [train and resume mini-GPT](docs/pretraining.md) on the bundled corpus. That general trainer still uses the synchronous host tape.

```sh
make inplace
python3 -m examples.pipeline --device cpu
python3 -m mini_gpt.resident --device cpu --steps 12
python3 -m mini_gpt.pretrain --plan-only --preset 10m --checkpoint-blocks
python3 -m mini_gpt.pretrain --out runs/demo --steps 20 --pack --accumulate 2 --backend parallel
python3 -m mini_gpt.pretrain --out runs/demo --resume --steps 10 --backend parallel
python3 -m mini_gpt.score_stream runs/demo
```

The parallel CPU backend is pure Blood. It distributes large matrix products across worker threads. Use `--checkpoint-blocks` to exchange additional computation for lower activation storage. [Run the 10M-parameter benchmark](benchmarks/README.md#decoder-training).


Run `make inplace` in the checkout for [typed buffers, shared views and DLPack](docs/storage.md) and the [streaming training example](docs/streaming.md). The 0.60.0 wheels also include the storage and streaming APIs.

```sh
python3 -m mini_gpt.stream --steps 20 --out runs/stream
```

This example converts the bundled text to Arrow IPC, learns byte-pair merges, trains a small decoder and verifies that reloading Safetensors weights reproduces greedy decoding. The Python API needs only the standard library and the Blood engine.

## Try mini-GPT

The repository includes the trainer, two text files and a **26,784-parameter** checkpoint trained on Hemera’s own documentation. You can score it and generate text offline on a CPU.

Install [Blood 0.0.22](https://github.com/anomalyco/blood/releases/tag/v0.0.22) with its matching standard library, Python 3.15+ and GNU Make. See the [platform prerequisites](docs/build.md#local-development) for compiler setup.

```sh
git clone https://github.com/aahmed-se/hemera.git
cd hemera
make mini-gpt
```

This builds the local library and compares the trained decoder with its initial weights on a held-out guide. On the reference CPU, mean loss fell from **5.58 to 2.94 nats per byte**. The model learns short patterns. It still generates mostly fragments of words.

To train your own copy, start a run and check its score. The trainer saves the model and optimizer under `runs/` after each epoch.

```sh
python3 -m mini_gpt.train --epochs 3
python3 -m mini_gpt.evaluate --checkpoint runs/mini-gpt.json
python3 -m mini_gpt.train --resume --epochs 2
```

On a Mac, try `python3 -m mini_gpt.train --backend accelerate --epochs 3` to use Apple’s CPU math libraries. The default `reference` backend runs in pure Blood. [Run the CPU benchmarks](benchmarks/) to compare both paths with eager PyTorch on your own machine.

The [starter walkthrough](mini_gpt/) shows how to reproduce the bundled run, train on another file and interpret the loss curve.

## Follow a gradient

```python
import hemera as hm

x = hm.tensor([2, 3], requires_grad=True)
loss = (x * x + x).sum()
loss.backward()

print(x.grad.tolist())  # [5.0, 7.0]
```

Both uses of `x` in the square contribute to the gradient. The [Python tensor](hemera/tensor.py) records the expression, the [Blood tape](native/core/tape.blood) evaluates it and the [reverse pass](native/core/backward.blood) accumulates the contributions.

For a native training loop, run `blood run hemera.language.main`. The [Blood example](examples/native/language.blood) trains a four-token decoder, restores its weights and predicts the next token. It uses Blood alone.

## What you can experiment with

| Area | Start here |
|---|---|
| Tensor shapes | [Checked dimensions](examples/typed.py), [batched matrix products](examples/batched.py) and broadcasting |
| Neural networks | [Dense classifiers](examples/classify.py), [convolutions](examples/vision.py), [transformers](examples/transformer.py), SGD, Adam, AdamW and [Muon](docs/muon.md) |
| Language models | [Causal decoding](docs/language-models.md), rotary positions, grouped-query attention, RMSNorm, SwiGLU and tied embeddings |
| Execution | [Streaming attention](native/nn/streaming.blood), [resident buffers](examples/resident.py), FP16 matrix inputs and [local data parallelism](docs/execution.md) |
| Packaging | [Build Python wheels](docs/build.md#cross-compilation) for macOS, Windows and Linux with glibc or musl on x86-64 and ARM64 |

**Scope.** Hemera is experimental. Each regular tensor and native computation block is capped at 16,777,216 elements. The inference loader maps larger weights and processes them in partitions. The standard training loop keeps its tape and optimizer on the CPU. The resident training example and paged decoder can keep attention and activations on Metal or WebGPU. The host handles temperature sampling. Data-parallel training keeps a full model replica per worker.

The NVIDIA backend uses Vulkan through wgpu and requires no CUDA toolkit. Metal and WebGPU have been tested on Apple Silicon. The NVIDIA path still needs a hardware run. See [device checks](docs/execution.md) before choosing a backend.

## Development

```sh
make doctor
make test
make test-wheel
```

See [Contributing](CONTRIBUTING.md) for the repository layout and test commands, and [Milestones](CHANGELOG.md) for the project history.

Hemera, the starter data and the bundled checkpoint are available under the [Apache License 2.0](LICENSE).
