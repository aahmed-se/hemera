# GGUF inference in Hemera 0.41

Run a local quantized Llama or Qwen3 text decoder with Python 3.15+ and the Blood engine. Install the matching wheel or run `make inplace` for ABI 14 in a checkout. The file contains the tokenizer, model metadata and weights. Model downloads are separate. The loader never executes model code or a chat template.

## First run

The reference example uses [SmolLM2-135M-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf). Save it as `smol.gguf` in the working directory. The example uses three CPU ranks. Omit `--mesh cpu cpu cpu` for one rank.

```sh
python3.15 -m mini_gpt.pretrained smol.gguf --mesh cpu cpu cpu --chat --prompt "What is the capital of France?" --tokens 12
python3.15 -m mini_gpt.serve --gguf smol.gguf --model smol --mesh cpu cpu cpu --port 8000
```

The first command generated “The capital of France is Paris.” in local checks. The second starts the [HTTP server](server.md) on loopback. Use Ctrl-C to stop it. Pass the path to the first file in a numbered set such as `model-00001-of-00003.gguf` to load a split checkpoint. All parts must be in the same directory.

```python
import hemera as hm

with hm.from_gguf("smol.gguf", mesh=hm.DeviceMesh.cpu(3)) as model:
    print(model.format, model.weight_bytes)
    print(model.generate("The capital of France is", max_new_tokens=8))
```

`hm.from_pretrained("smol.gguf")` selects the same loader. A SafeTensors folder follows the [Hugging Face path](huggingface.md). Hub download options apply only to that path.

## Storage and execution

| Selection | Execution |
|---|---|
| CPU default or `dtype="gguf"` | Quantized projections, token embeddings and output weights retain the original blocks. Each rank owns its slices. Tied embeddings share storage. Blood unpacks a row into scratch space and reuses it across the current batch. |
| GPU or mixed mesh default, or `dtype="float32"` | Expand the weights to FP32 during loading. Budget about four bytes per parameter before KV, intermediate buffers and device copies. |
| `dtype="int4"` or `dtype="int8"` | Dequantize each projection slice and quantize it again into Hemera’s packed format. This changes the weights and may change the output. Vocabulary and normalization weights use FP32. |

Use `--format` to make the same selection in the CLI. Direct GGML block execution is CPU-only. Explicit `gguf` on a GPU fails. Metal and optional WebGPU use Hemera’s existing kernels. The two GPU interfaces on a Mac can share a physical device. A GPU mesh can use `kv_dtype="float16"`. CPU ranks require FP32 KV.

The on-disk [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) stores the type of each tensor. A name such as Q4_K_M describes a mixture. For example, the tested SmolLM2 file includes Q5_0, Q8_0, Q4_K, Q6_K and F32. A [tensor partition](tensor-parallel.md) that cuts through a block keeps that block on both ranks. Each rank uses only its own lanes. The original quantization scales remain intact.

On the prompt “The capital of France is”, the original SmolLM2 file and its INT8 conversion selected token 7042 (“ Paris”). The INT4 conversion selected token 260 (“ the”). CPU, Metal and WebGPU agreed within each converted format. This single prompt illustrates how a second quantization can affect output.

## Inspect the file

```python
from collections import Counter
import hemera as hm

with hm.GGUFFile("smol.gguf") as weights:
    print(weights.version, weights.metadata["general.architecture"])
    print(Counter(w.format for w in weights.values()))
    q = weights["blk.0.attn_q.weight"]
    print(q.shape, q.format, q.end - q.offset)
    patch = q.read(start=0, stop=4, left=3, right=17)
    print(patch.shape)
```

The mapping holds read-only file views. Descriptors expire on close. A returned FP32 tensor owns its data. Rows and columns are in Python order with exclusive ends. A single dense read is limited to 16,777,216 elements. Iterate over `weight.blocks(max_elements=1_048_576)` for pairs of starting row and FP32 tensor. A model snapshot remains usable after the loader closes the file.

## Compatibility

- Little-endian GGUF v2 and v3, vector and matrix weights, scalar metadata and flat arrays. The combined header budget is 128 MiB. The reader checks counts, UTF-8, duplicate names, alignment, overlapping ranges, truncation and shard order.
- F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K. Quantized rows must contain whole blocks. IQ and other unrecognized types fail explicitly.
- Dense Llama and Qwen3 decoders with full unscaled rotary attention, RMSNorm and SiLU. The importer handles Llama’s interleaved Q/K rows, Qwen3’s split halves, per-head Q/K gains and separate vocabulary projections. Mixture-of-experts, multimodal and scaled RoPE checkpoints are outside this loader’s scope.
- Embedded GPT-2 byte BPE with the supported GPT-2, SmolLM and Qwen2 pretokenizers. The loader requires token types and merges. Automatic BOS/EOS insertion and SentencePiece are unsupported. Only recognized SmolLM2 and Qwen3 simple text chat formats are rendered. Use plain prompts for unrecognized templates.

## Reference checks

On an Apple M1 Pro we compared two prompts per model against Transformers 4.57.6 with PyTorch 2.16.0, FP32 eager attention and the same GGUF weights. The second file was [Qwen3-0.6B-Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/blob/60b85c0e3d8fe0f6474f406922a26d12aca4550d/Qwen_Qwen3-0.6B-Q4_K_M.gguf). Each row below covers all vocabulary logits at every tested decoding step. All greedy token IDs agreed.

| Model | Placement | Stored weight bytes | Logit rows | Max absolute error |
|---|---|---:|---:|---:|
| SmolLM2 | CPU | 103,668,480 | 16 | 0.000069 |
| SmolLM2 | 3 CPU ranks | 103,668,480 | 16 | 0.000096 |
| SmolLM2 | Metal FP32 | 538,060,032 | 16 | 0.000062 |
| Qwen3 | CPU | 478,268,416 | 8 | 0.000151 |
| Qwen3 | 3 CPU ranks | 483,400,704 | 8 | 0.000109 |

Errors are rounded up. Stored weights exclude file mappings, tokenizer, KV cache, working memory and device copies. Three-way Qwen3 splits duplicate some boundary blocks. These are correctness checks on two specific files. Metal emitted an MPS import diagnostic while returning matching results. No NVIDIA hardware was used.

The optional checks below use a separate Python environment containing gguf 0.19.0, NumPy, PyTorch, Transformers and Accelerate. Set `REF_PYTHON` to that interpreter and provide a local model directory with the corresponding Transformers configuration and tokenizer. The [independent block decoder](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/quants.py) matched all 534,240 generated values and both partial windows per format exactly.

```sh
python3.15 -m tests.gguf_blocks --reference-python "$REF_PYTHON"
python3.15 -m tests.hf_parity ./smollm --gguf smol.gguf --reference-python "$REF_PYTHON" --mesh cpu cpu cpu --steps 8
```
