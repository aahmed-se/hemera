# Train a mini-GPT on Hemera’s documentation

Start with a tiny byte-level decoder, watch it learn the patterns in a text file and compare it with its random initialization. All the data and demo weights are included. The CPU path needs no extra Python packages.

## Train a state-space or hybrid model

Run `python3.15 -m mini_gpt.train_hybrid --steps 20 --checkpoint runs/hybrid.json`. Add `--resume` to continue from the saved model and AdamW state. Use `--layout ssm,ssm` and another checkpoint path for a purely recurrent decoder. See [state-space training](../docs/state-space.md) for chunking and verification.

## Combine data, pipeline and tensor parallelism

Run `python3.15 -m mini_gpt.train_indexed --out runs/combined --replicas 2 --pipeline --tensor-parallel --layer-counts 1 1 --devices cpu cpu cpu cpu --accumulation 5 --steps 3 --export`. See [combined training](../docs/parallel-training.md) for TCP launch, changing the replica count and checking restart accuracy.

## Split individual weights across streams

Try `python3.15 -m mini_gpt.train_indexed --out runs/tp --devices cpu cpu --tensor-parallel --attention online --steps 3 --export`. Run `python3.15 -m mini_gpt.verify_indexed runs/tp` to check the export. The [tensor-parallel training guide](../docs/tensor-training.md) covers host transfers, the memory planner and the oversized embedding test.

## Bound attention memory

Run `python3.15 -m mini_gpt.benchmark_attention --lengths 256 512` for a quick comparison. The default sweep goes through 4,096 tokens. Select `--attention online` on a new resident or indexed run to tile both queries and keys. The [online attention guide](../docs/online-attention.md) explains how to read the memory audit and timings.

## Store and transfer compact activations

Use `python3.15 -m mini_gpt.train_indexed --out runs/compact --devices cpu cpu --pipeline --accumulation 2 --steps 3 --activation-dtype bfloat16 --retries 1 --export`. Compare storage formats with `python3.15 -m mini_gpt.benchmark_storage --devices cpu cpu`. The [activation guide](../docs/activation-storage.md) describes the measurements and the FP32 retry.

## Train from indexed text

Run `python3.15 -m mini_gpt.train_indexed --out runs/indexed --steps 10 --accumulation 3 --export` and check the exported validation logits with `python3.15 -m mini_gpt.verify_indexed runs/indexed`. See [indexed resident training](../docs/indexed-resident.md) for the 10M recipe, a tuning command and recovery across stage layouts.

## Overlap microbatches

Run `python3.15 -m mini_gpt.train_resident --devices cpu cpu --layers 4 --accumulation 4 --pipeline --steps 2 --profile runs/pipeline`. Compare schedules on your machine with `python3.15 -m mini_gpt.benchmark_pipeline --devices cpu cpu`. See [pipeline training](../docs/pipeline.md) for the memory tradeoff and restart example.

## Split the model across local devices

Run `python3.15 -m mini_gpt.train_resident --devices cpu cpu --layers 4 --steps 4 --checkpoint-dir runs/shards`. Replace the two CPU stages with distinct devices on supported hardware. Use `--plan-only` to inspect the layout or `--resume` to continue the run. See [sharded training](../docs/sharded-training.md) for hardware limits and checkpoint portability.

## Reduce training memory

Use `--checkpoint-blocks` to replay each decoder block and `--loss-chunk-size 16` to compute cross entropy in groups of 16 tokens. These options work independently in `mini_gpt.train_resident`. Run `python3.15 -m mini_gpt.benchmark_checkpointing --device cpu` to measure the tradeoff. See the [activation checkpointing guide](../docs/activation-checkpointing.md).

## Fine-tune on a single stream

Run `python3.15 -m mini_gpt.train_resident --device cpu --adapter nf4 --steps 8 --checkpoint runs/tune.json --export runs/adapter.safetensors`. Choose `--device webgpu` or `--device metal` on supported hardware. Add `--resume` for eight more steps. The [resident adapter guide](../docs/resident-adapters.md) covers packed bases, storage, profiling and reload.

## Train across changing batches

Run `python3.15 -m mini_gpt.train_resident --device cpu --steps 8 --checkpoint runs/resident.json`. Add `--resume` to train eight more updates. Choose `--device webgpu` or `--device metal` for GPU training. The [resident training guide](../docs/resident-training.md) covers grouped-query attention, memory transfers, checkpoint compatibility, profiling and weight export.

## Run a pretrained decoder

Use `python3.15 -m mini_gpt.pretrained ./model.gguf --device auto --memory-budget 2GiB --offload auto --kv-dtype int8 --plan-only` to preview [inference memory](../docs/inference-memory.md). Omit `--plan-only` to generate text.

Pass a [GGUF file](../docs/gguf.md) directly to `python3.15 -m mini_gpt.pretrained ./model.gguf --prompt "Hello" --tokens 8` or start a server with `python3.15 -m mini_gpt.serve --gguf ./model.gguf`. CPU, Metal and WebGPU keep quantized projections packed by default. Add `--mesh webgpu` to keep the entire decoder on one adapter across local partitions. Try `python3.15 -m mini_gpt.benchmark_context ./model.gguf --device webgpu --lengths 128 512 1024` for prefill and decode timings. Run `python3.15 -m mini_gpt.compare_gguf ./model.gguf --mesh webgpu --steps 32 --repeats 3` to compare full logit rows and throughput with Blood CPU.

See the [checkpoint guide](../docs/huggingface.md) for supported models and tokenizers. For a local SmolLM2-135M-Instruct directory run `python3.15 -m mini_gpt.pretrained ./smollm --mesh cpu cpu cpu --chat --prompt "What is the capital of France?" --tokens 12`. To expose it on loopback use `python3.15 -m mini_gpt.serve --hf ./smollm --mesh cpu cpu cpu`. The small demo and its training corpus are independent of these external weights.

## Compare speculative decoding

Run `python3.15 -m mini_gpt.speculate ./model.gguf --draft lookup --tokens 24 --repeats 3` to compare against ordinary generation. For a smaller draft model, replace `lookup` with a compatible checkpoint path. Add `--device webgpu --profile runs/speculative` for a separate trace. The [guide](../docs/speculative.md) covers token IDs, sampling, memory and when drafting helps.

## GPU inference

Run `python3.15 -m mini_gpt.generate --device metal --format int4 --kv-dtype float16 --profile profiles/gpu` on a supported Mac. For a local HTTP endpoint, run `python3.15 -m mini_gpt.serve --device metal`. Replace `metal` with `webgpu`, `nvidia:0` or `vulkan:0` for a compatible device and the optional WebGPU extra. The [GPU guide](../docs/gpu-inference.md) covers packed weights, storage precision and profiling. Run `python3.15 -m mini_gpt.compare_prefix` to compare four prompts with and without live prefix sharing. Use `--no-share-prefix` with the generator or HTTP server for isolated pages.

## Generate several continuations

```sh
python3.15 -m mini_gpt.generate --format nf4 --prompt "The model " --prompt "The data " --tokens 12
python3.15 -m mini_gpt.compare_inference
```

Read the [paged inference guide](../docs/inference.md) for admission, page budgets and streaming. To use a trained adapter, replace `--format nf4` with `--adapter runs/nf4`. Add `--profile profiles/decode` for an offline report.

## Fine-tune the bundled model

Run `make inplace` from the source checkout. Use the matching Python 3.15+ wheel in the standalone starter.

```sh
python3.15 -m mini_gpt.finetune --format nf4 --out runs/nf4 --steps 40 --merge
python3.15 -m mini_gpt.score_adapter runs/nf4
python3.15 -m mini_gpt.finetune --out runs/nf4 --resume --steps 10
python3.15 -m mini_gpt.finetune --format float32 --out runs/lora --steps 40
```

The [adapter guide](../docs/adapters.md) explains how to use custom text, select projections, compare storage and load the saved model. Each run validates the reloaded adapter against the held-out corpus.

## Serve the model

Run `python3.15 -m mini_gpt.serve`, then `python3.15 -m mini_gpt.client --stream` from another terminal. See the [server guide](../docs/server.md) for chat, packed weights, BPE runs, profiling and benchmarks. The [Hugging Face import guide](../docs/huggingface.md) covers the supported models and tokenizers.

## Compile a training graph

Run `python3.15 -m mini_gpt.compare_compile` for paired timings and gradient checks. Use `--compile` with `mini_gpt.pretrain` to enable [execution plan reuse and fused kernels](../docs/compiler.md) for a training run.

## Resume a run at an optimizer step

Use the [indexed starter](../docs/pretraining.md) in the 0.60 development checkout. Run `make inplace` once. The bundled text is the default.

```sh
python3 -m mini_gpt.pretrain --plan-only --accumulate 2
python3 -m mini_gpt.pretrain --out runs/indexed --workers 2 --pack --accumulate 2 --steps 20
python3 -m mini_gpt.pretrain --out runs/indexed --resume --steps 10
python3 -m mini_gpt.score_stream runs/indexed
```

For [training profiles and Linux RDMA](../docs/fabric.md), add `--profile profiles/demo` to the training command. Open `profiles/demo/report.html` locally or load the merged trace in Perfetto.

For [distributed training](../docs/distributed.md), add `--world-size 2 --shard-optimizer` on a new run. Run `python3 -m mini_gpt.compare_distributed` to compare optimizer state and throughput.

For [mixed precision and online attention](../docs/precision.md), use `--precision bfloat16 --attention online` on a new run. Compare precision modes with `python3 -m mini_gpt.compare_precision`.

Use `--preset 10m --backend parallel --checkpoint-blocks` for a larger model on the Blood CPU backend. Add `--plan-only` to [check its memory budget](../docs/planning.md) without creating a run. With `--pack`, each sequence can span multiple lines. Omit that flag for document isolation.

## Train a mixture of experts

For [expert parallelism](../docs/experts.md) use `python3.15 -m mini_gpt.pretrain --preset moe --expert-devices cpu cpu --out runs/experts --steps 5`. Choose `--expert-devices nvidia:0 nvidia:1` on a machine with two NVIDIA Vulkan adapters and the WebGPU extra. Repeat the selector on resume to keep the placement. Compare gradients and time with `python3.15 -m mini_gpt.compare_experts`.

Run `python3 -m mini_gpt.pretrain --preset moe --steps 20 --pack --out runs/moe`. Use `python3 -m mini_gpt.compare_moe` for a paired comparison with the dense decoder. The [MoE guide](../docs/moe.md) covers routing, grouped products, checkpoints and diagnostics.

## Compare AdamW and Muon

Run `python3 -m mini_gpt.compare_optimizers` to compare the same training batches and held-out targets across three seeds. Use `--json` to retain individual results. Add `--optimizer muon` to a new indexed or resident run to use [Muon for hidden matrices and AdamW for other parameters](../docs/muon.md). AdamW is the default.

## Train a tiny decoder on one device

Run `python3 -m mini_gpt.resident --device cpu` or choose `metal`, `webgpu` or `nvidia:0`. This [resident training example](../docs/resident-training.md) fits one short window, checks that training used zero downloads and reads back the two loss scalars. It uses separate weights from the resumable trainer.

## Train on streamed documents

Run `make inplace` followed by `python3 -m mini_gpt.stream --steps 20 --out runs/stream`. The [streaming example](../docs/streaming.md) uses a separate BPE vocabulary and saves weights in Safetensors. Supply `--text my.txt` for newline-separated documents or `--arrow docs.arrow --column text` for an existing IPC dataset. Choose a fresh output directory for each run. Score the result with `python3 -m mini_gpt.score_stream runs/stream`. Scores are in nats per BPE token and depend on the vocabulary.

## Run the demo

From the root of the [Hemera repository](https://github.com/aahmed-se/hemera), run `make mini-gpt` with Blood 0.0.22 and Python 3.15+. This builds Hemera and runs `python3 -m mini_gpt.evaluate`.

If you already installed the Hemera 0.9.0 wheel, put the `mini_gpt/` folder outside the source checkout and run the Python commands from its parent directory.

```sh
python3 -m mini_gpt.evaluate
python3 -m mini_gpt.evaluate --prompt "A tensor " --tokens 64 --temperature 0.7
```

The default run on the reference CPU printed this sample.

```text
Validation on 7,032 target bytes (nats per byte, lower is better)
Initial    5.58295
Epoch 15   2.94367
Generated 'The model seth sens thel teime` | antons `'
```

The model has picked up spaces, punctuation and word fragments. A lower loss means it assigned higher probabilities to the next bytes in the held-out text. It still cannot explain what a tensor is.

## Reproduce the training run

```sh
python3 -m mini_gpt.train --epochs 15 --validation mini_gpt/validation.txt
python3 -m mini_gpt.evaluate --checkpoint runs/mini-gpt.json
```

![Training loss fell from 4.15 to 2.92 and validation loss from 3.45 to 2.94 nats per byte over epochs 1 through 15.](loss.svg)

Each epoch is 20 AdamW updates. Each update accumulates two microbatches of two 24-byte sequences. A single worker samples 1,920 targets per epoch and **28,800 targets across 300 updates**. Windows can overlap. The orange line averages losses during an epoch. The green line scores the resulting weights with dropout disabled.

The first run creates `runs/mini-gpt.json` and updates it after each epoch. Continue with the same corpus, backend, precision and worker count. To start over, pass a fresh `--checkpoint` path.

```sh
python3 -m mini_gpt.train --resume --epochs 2 --validation mini_gpt/validation.txt
```

Training checkpoints include optimizer moments and random state. The bundled [demo](hemera-mini.json) contains only weights, decoder settings and the epoch. Training protects it from accidental writes.

## Use your own text

Put two different UTF-8 files in `runs/`. Each needs at least 25 bytes. Reserve the second file for evaluation. The trainer samples the training file directly from disk. Use a small validation file because evaluation reads it into memory and scores all complete windows.

```sh
python3 -m mini_gpt.train --text runs/train.txt --validation runs/held-out.txt \
  --checkpoint runs/custom.json --epochs 5 --prompt "Once "
python3 -m mini_gpt.evaluate --text runs/held-out.txt --checkpoint runs/custom.json \
  --prompt "Once " --temperature 0.8 --tokens 80
```

Use `--temperature 0` for greedy decoding or `--tokens 0` to evaluate without generating. Generation uses the last 24 bytes of context. Sampling may split a UTF-8 character, which the decoder displays as a replacement character.

## Inside the experiment

| File | Role |
|---|---|
| [model.py](model.py) | 26,784 parameters, two layers, width 32, hidden width 64, four query heads, two KV heads, tied embeddings, 256 byte IDs |
| [train.py](train.py) | Model seed 7, sampler seed 13, dropout 0.05, gradient clipping at 1.0, AdamW learning rate 0.008 |
| [evaluate.py](evaluate.py) | Compares initial and trained weights on 293 complete windows of 24 targets in the bundled validation set |
| [train.txt](train.txt) | 43,044 bytes from a fixed snapshot of the Hemera README, user guide, execution guide, build guide and verification notes |
| [validation.txt](validation.txt) | 7,043 bytes from a separate snapshot of the language model guide |

Both files come from this project and share style, terminology and some examples. The scores describe this one experiment. The text files remain fixed while the live documentation changes.

For decoder details, see the [language model guide](https://github.com/aahmed-se/hemera/blob/main/docs/language-models.md). For GPU selection and limits, see the [execution guide](https://github.com/aahmed-se/hemera/blob/main/docs/execution.md). Code, text and demo weights are licensed under [Apache-2.0](https://github.com/aahmed-se/hemera/blob/main/LICENSE).
