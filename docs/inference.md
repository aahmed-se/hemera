# Paged KV caching and continuous batching

For imported decoders, see [planning inference memory](inference-memory.md) for CPU layer placement, compressed KV, streaming and sliding windows. The default uses full attention and FP32 KV.

For imported models, see the [Hugging Face guide](huggingface.md) and [tensor parallelism](tensor-parallel.md). The following examples use the original single-device decoder.

Hemera 0.50 batches independent prompts on CPU, Metal or WebGPU. The [GPU decoder](gpu-inference.md) supports dense FP32, INT4 and INT8 models. The Blood CPU decoder accepts dense FP32 weights, INT8, INT4, NF4 and unmerged LoRA or QLoRA adapters. It takes an inference snapshot at construction. A later training update cannot mix new weights with old cached keys and values.

To use this batcher over HTTP, see the [local inference server](server.md).

## Try mini-GPT

Use Python 3.15 or newer. In a source checkout run `make inplace` to build native ABI 18. With the extracted starter, install its local wheel using the README. The included checkpoint is a 26,784-parameter model with a 24-byte context. It demonstrates inference mechanics and produces fragments of text.

```sh
python3.15 -m mini_gpt.generate --format nf4 --prompt "The model " --prompt "Train " --tokens 12 --stream
python3.15 -m mini_gpt.generate --batch-size 2 --page-size 4 --batch-tokens 8 --profile profiles/decode
python3.15 -m mini_gpt.compare_inference --repeats 15 --out inference-results.json
```

The first command prints one JSON event per generated token and a final summary. For a saved fine-tune, replace `--format nf4` with `--adapter runs/nf4` or use `--adapter example-nf4` in the starter. Use `--base` for a matching FP32 or packed checkpoint. The second command uses three default prompts, so the third request can take a slot when it opens.

Open `profiles/decode/report.html` locally. The profile shows generated tokens, peak live pages, peak batch size and median and p95 tick durations. It counts prompt work and context replays as forwarded tokens. The generated token rate uses the total time inside scheduler ticks, including prefill. Startup, file I/O and user time between calls are excluded. The accompanying `trace.json` opens in Perfetto. Neither prompts nor logits are logged by these scopes.

## One call for several prompts

```python
import hemera as hm
from mini_gpt.finetune import read_base
from mini_gpt.model import DEMO

model = hm.nn.QuantizedLM(read_base(DEMO), "nf4")
prompts = [hm.ByteTokenizer.encode(text) for text in ["The ", "Train ", "Data "]]
outputs = model.generate_batch(prompts, 10, max_batch_size=2, page_size=4)
for ids in outputs:
    print(hm.ByteTokenizer.decode(ids))
assert outputs[0] == model.generate(prompts[0], 10, paged=True)
```

Results include the original prompt and follow input order. Temperature zero selects the highest logit. With sampling, `seed` initializes an independent generator per request. Use the scheduler API to assign different seeds, lengths or stop tokens. Ordinary `generate()` retains its existing behavior. Its built-in dense greedy path already caches a single prompt.

## Admit, stream and cancel

```python
import hemera as hm
from mini_gpt.finetune import read_base
from mini_gpt.model import DEMO

engine = hm.ContinuousBatcher(read_base(DEMO), max_batch_size=2, page_size=4,
                              num_pages=8, max_batch_tokens=6)
encode = hm.ByteTokenizer.encode
first = engine.submit(encode("The "), 8, temperature=0.7, top_k=12, seed=7)
second = engine.submit(encode("A "), 2)
tokens = {first: [], second: []}
for event in engine.step():
    tokens[event.request_id].append(event.token_id)

third = engine.submit(encode("Input "), 6)
tokens[third] = []
while engine:
    for event in engine.step():
        tokens[event.request_id].append(event.token_id)
        if event.finish_reason:
            print(event.request_id, event.finish_reason, hm.ByteTokenizer.decode(tokens[event.request_id]))
print(engine.stats)
assert engine.cache.free_pages == 8
```

* `submit` queues a request and returns a unique integer ID. Use `engine.cancel(id)` to remove waiting or active work and release its pages. It returns False if the request has already finished or is unknown.
* `step()` admits queued requests in arrival order. It batches unpadded token segments, then emits at most one event per ready request. A partial prompt can yield an empty list. Continue while the engine has work.
* An event contains a request ID, token ID and a finish reason of `None`, `"length"` or `"eos"`. An emitted EOS is included. Completed requests immediately return their pages. New arrivals can join on the next tick.
* `max_batch_tokens` bounds the input rows per tick. The scheduler rotates through active requests when the budget is smaller than the active set. With a larger budget, it reserves at least one row per selected request before spending extra rows on prompts.
* The engine is synchronous. A caller drives the loop, queues work and consumes events. Use one engine per model snapshot. Leave its cache under scheduler control while requests are active.

## Share a prompt and branch

`ContinuousBatcher`, `generate_batch` and the server share live prefixes by default. Pass `share_prefix=False` or use `--no-share-prefix` to isolate requests. Direct `PagedKVCache` callers opt in. Page lookup uses the full chain of preceding pages and token IDs. Equal text at a different position or after a different prompt cannot match. Reuse covers matching full pages and exact partial tails. The last reference frees a page immediately. There is no persistent cross-session prompt store.

```python
import hemera as hm
from mini_gpt.finetune import read_base
from mini_gpt.model import DEMO

with hm.PagedKVCache(read_base(DEMO), page_size=4, max_sequences=2, share_prefix=True) as cache:
    cache.append({0: [65, 66, 67]})
    cache.fork(0, 1)
    assert cache.page_table(0) == cache.page_table(1)
    scores = cache.append({0: [68], 1: [69]})
    assert scores.shape == (2, 256)
    assert cache.page_table(0) != cache.page_table(1)
    assert cache.prefix_stats["copied_pages"] == 1
```

A branch can extend the unused tail of a page. A sibling that needs a different continuation copies only its committed rows. Matching requests within one tick can share both the computation and the final logit row. If a new request matches a whole prompt from an earlier tick, the batcher replays one read-only query to recover logits. The scheduler counts actual forward rows in `forwarded_tokens`. `prefix_stats` reports skipped tokens, copied pages and current and peak page savings. `page_refcounts` exposes one reference count per physical page.

## Access last-token logits directly

```python
import hemera as hm
from mini_gpt.finetune import read_base
from mini_gpt.model import DEMO

cache = hm.PagedKVCache(read_base(DEMO), page_size=2, num_pages=4, max_sequences=2)
cache.append({0: [65, 66], 1: [67, 68]})
logits = cache.append({1: [69], 0: [70, 71]})
assert logits.shape == (2, 256)
assert cache.page_table(0) == (0, 3)
cache.release(1)
cache.release(0)
assert cache.free_pages == 4
```

Append only the new token IDs. Each output row scores the next token for one slot, in the mapping's iteration order. Each slot owns its position and page table. The physical pages can be noncontiguous. A failed append leaves the committed lengths and page ownership unchanged. A low-level caller must release and replay a sequence before shifting beyond the configured context length.

For the native API, run `.tools/blood/blood run hemera.paged_demo.main --release` in the source checkout. `PagedDecoder.new(model, page_size, num_pages, slots)` takes a dense model snapshot. `append([0, 2, 1, 1], [65, 66, 67])` sends two new tokens to slot zero and one to slot one. It returns two consecutive vocabulary rows. The native caller chooses the schedule and releases slots explicitly.

## Budget the pool

A page stores keys and values for every layer. With FP32 storage its byte count is

```text
page_size × layers × 2 × kv_heads × (width / heads) × 4
```

GPU `kv_dtype="float16"` halves this figure. The KV pool allocates `num_pages` such pages once. Physical pages are assigned to slots as tokens arrive. `cache.nbytes` is the fixed KV allocation. `cache.weight_bytes` covers the independent projection, adapter, norm and embedding buffers. Both counts exclude page metadata, temporaries and the caller's original model.

The scheduler reserves room for each request's largest possible visible prefix, capped at the context length. The last output token never needs to be forwarded. Reservations assume independent histories even when pages are shared. This prevents admission deadlock, though a large waiting request can hold up smaller arrivals. Requests that cannot fit alone raise `BufferError`. If omitted, the scheduler pool covers a full context per slot. The convenience batch call can size the pool from the known prompt and continuation lengths.

For the bundled model, a four-token page takes 1,024 bytes. The eight-slot benchmark allocated 48 pages (49,152 bytes), used at most 30 at once and returned all 48 at completion.

## Measured behavior

Apple Silicon, Python 3.15.3, Blood reference CPU. The benchmark runs 16 uneven requests with 94 prompt bytes and 128 generated bytes. It uses one warmup per path, rotates the order over 15 repetitions and reports generated tokens divided by the median elapsed time. Each measured paged run includes snapshot creation, queueing, prefill and decoding. Loading and initial conversion of the model are outside all timings.

| Weights | Sequential generate, tokens/s | One paged slot, tokens/s | Eight paged slots, tokens/s | Eight vs one paged slot |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 24,420 | 14,994 | 30,090 | 2.01× |
| NF4 | 486 | 11,632 | 24,381 | 2.10× |

All paths generated the same IDs for each format. The single-slot scheduler adds overhead to the existing dense greedy fast path. The old NF4 path evaluated the visible prefix again for every token. Its much larger difference includes both caching and a fused native forward pass. The eight-slot versus one-slot comparison isolates the benefit of processing multiple requests in the paged engine.

These small CPU results do not predict large-model throughput. This workload stays inside the context window. When the context slides, Hemera recomputes the visible window to preserve positional and deeper-layer semantics. Long continuations on a short-context model can spend most of their time rebuilding that window.

## Current scope

Paged inference uses FP32 activations with tied embeddings. KV storage defaults to FP32. CPU backends include reference, parallel and Apple Accelerate. Packed projections and adapters stay separate. Dropout is disabled without changing the original model's mode. Each logical tensor and the complete KV pool must fit Hemera's 16,777,216-element limit. The HTTP server supports CPU and GPU paging. MoE decoding remains separate work.
