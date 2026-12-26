# Running Hugging Face checkpoints with Hemera 0.59

For imported decoders, see [planning inference memory](inference-memory.md) for CPU layer placement, compressed KV, streaming and sliding windows. The default uses full attention and FP32 KV.

For local quantized files see [GGUF inference](gguf.md).

Hemera imports selected Llama and Qwen3 causal decoders for inference. The runtime uses Python 3.15+ and Blood ABI 22. Build with `make inplace` in a checkout or install the matching wheel. PyTorch and Transformers are optional reference tools for developers.

## Quick start

Use a local directory containing `config.json`, `tokenizer.json` and `model.safetensors` or `model.safetensors.index.json` with all indexed shards. Keep `tokenizer_config.json` and `generation_config.json` with the checkpoint for its chat format and generation stop IDs.

```sh
python3.15 -m mini_gpt.pretrained ./smollm --mesh cpu cpu cpu --chat --prompt "What is the capital of France?" --tokens 12
python3.15 -m mini_gpt.serve --hf ./smollm --mesh cpu cpu cpu --model smol --pages 256
```

In a second terminal run `python3.15 -m mini_gpt.client --chat --stream --model smol --prompt "What is the capital of France?"`. The [local server](server.md) uses the checkpoint tokenizer and recognizes EOS. Streaming suppresses the control token and counts it in usage.

To fetch the public [SmolLM2-135M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) explicitly, run the following once. It downloads about 270 MB. This model is separate from the starter archive.

```sh
python3.15 -m mini_gpt.pretrained HuggingFaceTB/SmolLM2-135M-Instruct --download --cache-dir runs/models --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --mesh cpu cpu cpu --tokens 8
```

The downloader resolves a revision to an immutable commit and fetches only declared data files into a temporary directory before publishing the cache entry. Reuse the same ID, cache directory and revision without `--download`. Existing entries stay pinned, even if a branch moves. For the command above the model directory is `runs/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac`. The downloader supports public checkpoints only. It does not load remote Python, unpickle weights or evaluate templates.

## Python API

```python
import hemera as hm

with hm.models.from_pretrained("./smollm", mesh=hm.DeviceMesh.cpu(3)) as model:
    print(model.generate("The capital of France is", max_new_tokens=8))
    messages = [{"role": "user", "content": "What is the capital of France?"}]
    tokens = model.tokenizer.apply_chat_template(messages)
    ids = model.generate(tokens, max_new_tokens=12)
    print(model.tokenizer.decode(ids[len(tokens):], skip_special_tokens=True))
    print(model.weight_bytes, model.device_bytes)
```

Text input returns completion text. Token input returns prompt and generated IDs. `generate_batch` accepts lists of token ID sequences. `logits(ids)` returns a single last-token logit row. Use `model.cache()` for incremental append, release and fork. Generation defaults to greedy and honors model EOS IDs. Set an explicit temperature, seed and top-k for sampling. Other generation settings in a repository are not applied.

Models on one WebGPU adapter use the [resident execution path](tensor-parallel.md) for dense, INT4 and INT8 projections. This includes separate input and output tables and Qwen3 per-head normalization.

For a model on one GPU, pass `device="metal"` or `device="webgpu:0"`. For [tensor parallelism](tensor-parallel.md), pass a mesh instead. `dtype=hm.int4` and `dtype=hm.int8` convert dense projection groups during import. The default is FP32. `kv_dtype=hm.float16` halves KV storage on an all-GPU mesh. Packed projections change the numerical model. Near-tied logits can also change greedy choices across devices.

## Compatibility

| Feature | Supported scope |
|---|---|
| Architecture | Llama or Qwen3 dense causal decoders with SiLU, RMSNorm, full unscaled RoPE, GQA and bias-free projections. Explicit head dimensions, per-head Q/K normalization for Qwen3, tied and untied output weights. |
| Weights | F32, F16 and BF16 SafeTensors. Single files and indexed local shards. Shape checks precede device allocation. Duplicate keys, conflicting tied weights, missing or unexpected tensors and invalid index paths are rejected. |
| Tokenization | Byte-level BPE with GPT-2 splitting, optional individual digits, or the supported Qwen split and NFC. Added tokens and model EOS IDs are checked. The recognized SmolLM2 and Qwen3 templates support basic system, user and assistant text turns. |
| Exclusions | Scaled or partial RoPE, sliding-window attention, expert layers, adapter checkpoints, prepacked Hub quantization formats, generic Jinja, tools, multimodal messages and SentencePiece/Unigram tokenizers. |

The loader interleaves the two halves of every query and key head to match Hemera's adjacent-pair RoPE. It applies the same permutation to Qwen3's query and key normalization gains. The value projection retains its original order.

## Large weights

`hm.MappedWeights` validates and memory-maps SafeTensors with signed 64-bit logical sizes and file offsets. The importer reads bounded row and column ranges, then closes the mappings. Execution uses a materialized snapshot. This is not disk-offloaded inference. Standard Hemera tensors, the training tape and individual kernel buffers retain their 16,777,216-element limit. A single unsplittable attention group that exceeds that limit is rejected. The aggregate model and logical checkpoint matrices can be larger.

```python
import hemera as hm

with hm.MappedWeights("./smollm") as weights:
    table = weights["model.embed_tokens.weight"]
    print(table.shape, table.dtype)
    print(table.read(0, 2).shape)
    for first_row, block in table.blocks():
        print(first_row, block.shape)
```

The SmolLM2 table is 49,152 × 576, or 28,311,552 elements. The [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) table is 151,936 × 1,024, or 155,582,464 elements. A sparse-file regression test checks a row starting beyond the 4 GiB file boundary.

## Independent checks

On an M1 Pro, Hemera compared the full next-token logit vector and the chosen token with Transformers 4.57.6 running in a separate CPU process. Both loaded the same BF16 files as FP32. Tests used a plain completion and a chat prompt, with eight generated tokens per prompt for SmolLM2 and four for Qwen3. Each placement produced the same greedy IDs as Transformers. The maximum absolute error across all 96 full vocabulary rows was 0.000142 or less. Tokenizer IDs also matched on 600 randomized Unicode inputs per model.

The following observations come from a single short run per placement with other local work running. First-token time includes initial prefill and graph construction but excludes model loading. Decode rate covers the remaining plain-completion tokens only. Peak RSS is process-wide and excludes some driver allocations. These observations are too short for a general speed ranking.

| Checkpoint | Placement | First token | Decode tokens/s | Peak RSS |
|---|---|---:|---:|---:|
| SmolLM2-135M-Instruct | CPU | 671 ms | 6.58 | 624 MiB |
| SmolLM2-135M-Instruct | 3 CPU ranks | 233 ms | 16.89 | 861 MiB |
| SmolLM2-135M-Instruct | CPU + WebGPU | 711 ms | 4.47 | 947 MiB |
| SmolLM2-135M-Instruct | Metal | 2,013 ms | 1.56 | 939 MiB |
| Qwen3-0.6B | CPU | 3,770 ms | 0.84 | 2,366 MiB |
| Qwen3-0.6B | 2 CPU ranks | 2,423 ms | 1.57 | 2,697 MiB |
| Qwen3-0.6B | CPU + WebGPU | 2,750 ms | 2.74 | 2,588 MiB |
| Qwen3-0.6B | Metal | 2,852 ms | 0.48 | 1,957 MiB |

Both GPU interfaces used the same physical Apple device in separate runs. Two physical GPUs, NVIDIA hardware and larger Qwen checkpoints remain unverified. Metal printed a graph compiler diagnostic on this host while producing matching results.

To rerun the comparison, prepare a separate Python environment with Transformers 4.57.6, PyTorch, NumPy and SafeTensors. Replace the paths below with the local model and reference interpreter. This command does not download model data.

```sh
python3.15 -m tests.hf_parity ./smollm --reference-python ./reference/bin/python --mesh cpu cpu cpu --steps 8
python3.15 -m tests.hf_parity ./qwen3 --reference-python ./reference/bin/python --mesh cpu cpu --steps 4
```
