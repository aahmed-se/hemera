# Hemera 0.60 · Local inference server

For imported decoders, see [planning inference memory](inference-memory.md) for CPU layer placement, compressed KV, streaming and sliding windows. The default uses full attention and FP32 KV.

Serve a single decoder on one device or a tensor-parallel mesh with a shared KV page pool. The default CPU path uses Blood. Hemera provides a text-only subset of the OpenAI-style HTTP interface. The server and example client use the Python 3.15+ standard library and Hemera. CPU and native Metal serving need no additional Python dependencies. WebGPU uses the optional extra. All paths work without CUDA or a hosted account.

For a [GGUF checkpoint](gguf.md), run `python3.15 -m mini_gpt.serve --gguf ./model.gguf --mesh cpu cpu cpu --model local`. The default keeps GGUF blocks packed on CPU and GPU ranks. For fused device decoding use `--mesh webgpu` with the optional WebGPU extra. The server selects the number of local projection partitions automatically. Set `--partitions N` to request an exact count for GGUF or SafeTensors imports. Choose `--format float32` for explicit expansion. Allow for model loading and graph startup when setting a timeout.

## First request

In a source checkout, run `make inplace` for native ABI 22. With the extracted starter, install the local wheel as shown in its README. Start the server in the first terminal.

```sh
python3.15 -m mini_gpt.serve --port 8000 --profile profiles/server
```

In another terminal, send a completion. Stop the server with Ctrl-C to drain the scheduler and write the trace, JSON and offline HTML report.

```sh
python3.15 -m mini_gpt.client --prompt "The model " --tokens 12 --stream
curl -s http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hemera-mini","prompt":"The model ","max_tokens":12,"stream":true,"stream_options":{"include_usage":true}}'
curl -s http://127.0.0.1:8000/metrics
```

The bundled mini-GPT has 26,784 parameters and a 24-byte context. It produces fragments and repeated words. Chat requests use a simple role-and-content prompt ending in an assistant label. The model has no chat training. Long prompts use the last context window. Usage counts the full submitted token sequence, including chat formatting.

## Load a model

Choose one of these examples. Each command starts its own listener. Replace example paths with the directories you trained or extracted.

```sh
python3.15 -m mini_gpt.serve --format nf4
python3.15 -m mini_gpt.serve --adapter example-nf4
python3.15 -m mini_gpt.serve --base runs/nf4/merged.safetensors
python3.15 -m mini_gpt.pretrain --preset mini --pack --steps 10 --out runs/dense
python3.15 -m mini_gpt.serve --run runs/dense --model my-model
```

For a supported [Hugging Face model](huggingface.md), pass its local directory and choose the mesh at startup. Each request shares the model snapshot. The tokenizer renders supported chat turns. EOS ends the response with `stop` and contributes to token usage without sending the control token as text.

```sh
python3.15 -m mini_gpt.serve --hf ./smollm --model smol --mesh cpu cpu cpu --pages 256
python3.15 -m mini_gpt.client --model smol --chat --stream --prompt "What is the capital of France?"
```

`--hf` accepts `--format int4` or `--format int8` for conversion during loading. It uses the [tensor-parallel](tensor-parallel.md) execution path even with a single device. Bound the pool with `--pages` and the model window with `--context-length`. Mesh metrics include rank count, logical collective bytes, GPU partial bytes, vocabulary gathers and the KV allocation.

Use `--model my-model` on the client too. The byte-level starter accepts dense checkpoints, packed INT8, INT4 or NF4 weights, and LoRA or QLoRA run directories. The BPE path reads the run plan, checks the tokenizer digest and loads its SafeTensors model. The [paged decoder](inference.md) currently requires a built-in dense model with tied embeddings. MoE and generic Hugging Face directories are outside this version.

Use `--device metal` on Apple Silicon. Add `--format int4 --kv-dtype float16` to pack dense projections at startup and halve the KV pool size. For a previously packed checkpoint omit `--format`. Use `--device webgpu`, `--device vulkan:0` or `--device nvidia:0` with the WebGPU extra and a matching hardware adapter. One listener owns a single batcher. See [GPU inference](gpu-inference.md) for precision, transfers and limits. For NF4 weights and unmerged adapters choose a CPU backend with `--backend reference`, `--backend parallel` or, on supported Macs, `--backend accelerate`. Device and backend flags are mutually exclusive.

The server shares live prefix pages by default. Use `--no-share-prefix` for separate histories when prompts cross trust boundaries. The `/metrics` response includes `kv_dtype`, `prefix` reuse and copy counts, `execution` plan hits and submissions, and `transfers` for model upload, inputs, logits and token IDs. Run `python3.15 -m mini_gpt.benchmark_server --device metal --requests 8 --concurrency 4 --tokens 4` to check the local API against direct CPU generation.

## HTTP contract

| Method and path | Behavior |
|---|---|
| GET /health | Decoder availability and model ID |
| GET /metrics | Current queue size, request counts, first-token and completion time, batch and KV statistics |
| GET /v1/models | Single model in a list |
| GET /v1/models/{id} | The selected model |
| POST /v1/completions | One nonempty string prompt and one text choice |
| POST /v1/chat/completions | A nonempty list of messages with role and string content. Supported roles are system, developer, user and assistant |

Supply `model` and either `prompt` or `messages`. Optional fields include `max_tokens` (default 16 or the server limit), `temperature` (0 to 2, default greedy), `seed`, `top_k`, `stop`, `n=1` and `stream`. Chat also accepts `max_completion_tokens` in place of `max_tokens`. Stop accepts one string or up to four strings of 1 to 256 characters. Generated usage counts the token that completed a stop string. That string and any trailing text in its token stay out of the response.

With `stream=true`, the server emits UTF-8 text using server-sent events, a final choice with a finish reason and the `[DONE]` marker. Set `stream_options.include_usage` to true for a usage-only event before the marker. An incomplete UTF-8 character or a possible stop prefix can delay a chunk. Both response modes use the same decoder. Unsupported options, including tool calls and multimodal messages, return a JSON error. No Responses API, authentication service or TLS termination is included.

The following example uses an optional external client. The key is a dummy string for a server with authentication disabled. Requests go to loopback. Its model list, chat and legacy text completion calls were tested locally with the OpenAI Python client 3.76.1. See the [chat completion reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) and [legacy text completion reference](https://developers.openai.com/api/reference/resources/completions/methods/create) for the larger upstream interfaces.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
for chunk in client.chat.completions.create(
    model="hemera-mini",
    messages=[{"role": "user", "content": "The model "}],
    max_completion_tokens=12,
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Capacity and lifecycle

The default listener is `127.0.0.1:8000`. Use this local development server on a trusted machine. To require a bearer token, provide `--api-key-env HEMERA_API_KEY` on both commands with a preconfigured environment variable. The token applies to every route. The server uses plain HTTP. Keep the loopback binding unless you have a trusted deployment with appropriate transport and access controls.

* `--max-requests 32` bounds queued and running generations. A full queue returns HTTP 429. The socket handler separately caps open connections. Headers are limited to 16 KiB, JSON to 64 KiB and output to `--max-tokens 256` by default. Use one request per connection with a Content-Length header.
* `--batch-size 8` and `--batch-tokens 64` bound active slots and input work per tick. `--page-size 4` and `--pages` control the KV pool. A request that cannot fit by itself returns HTTP 400.
* `--timeout 60` limits a connection in seconds. Disconnecting cancels queued or active generation. The scheduler finishes the current native tick before recycling its pages. A per-client queue of 64 pending output chunks prevents an unresponsive consumer from blocking its peers.
* The server reports successful stop-string matches as completed requests. The lower-level batch counter may record a cancellation when early stopping releases the remaining decode work. A decoder failure ends pending requests, reports an unhealthy status and requires restarting the listener.

## Reproduce local measurements

```sh
python3.15 -m mini_gpt.benchmark_server --requests 128 --concurrency 8 --out timings.json
```

The harness creates and closes its own loopback servers. It warms each path once, runs 128 streaming requests with 12 generated byte tokens each and compares all responses to direct generation. Timings include local connection setup and client processing. The following is one run on an M1 Pro with Python 3.15.3 and the Blood reference backend.

| Clients | Aggregate tokens/s | Median first visible text | Request latency p95 | Peak batch |
|---:|---:|---:|---:|---:|
| 1 | 3,101 | 1.01 ms | 6.83 ms | 1 |
| 8 | 6,308 | 3.89 ms | 24.00 ms | 8 |

All 256 answers matched and both pools finished with zero allocated pages. Throughput increased with concurrency while individual requests took longer. These numbers describe the small byte-level model on loopback.
