# Speculative decoding in Hemera 0.52

A draft predicts a few tokens ahead. The target evaluates those predictions together and returns only verified tokens. Try this on a single request when a large model dominates latency. Measure it with your prompts first. Loading a second model and running it for every proposal can cost more than it saves.

Use Python 3.15+ with the 0.52 development wheel or run `make inplace` in the source checkout. Supply a local [GGUF](gguf.md) file or supported [SafeTensors checkpoint](huggingface.md). The examples default to CPU. WebGPU needs the optional `wgpu` package. No CUDA runtime is required.

## Compare both paths

```sh
python3.15 -m mini_gpt.speculate ./target.gguf --draft lookup --tokens 24 --repeats 3
python3.15 -m mini_gpt.speculate ./target.gguf --draft ./small.gguf --device webgpu --prompt "The capital of France is" --tokens 24 --repeats 3 --profile runs/speculative
```

The first command looks for the longest repeated suffix of up to six token IDs in the prompt and generated history. It proposes the tokens that followed the most recent earlier match, repeating the pattern on overlap. It uses a CPU index and needs no draft weights or second KV cache. No match means an ordinary target step.

The second command uses a draft model on the same device. Set `--draft-device cpu` to place it separately. The CLI checks token IDs against one ordinary run, warms up each method once and alternates which runs first across timed pairs. Results include raw seconds and median throughput. If any IDs differ, `same_tokens` is false and speedup and rates are null. Omit `--repeats` to run only the speculative path. A profile adds a separate untimed run. Open `runs/speculative/report.html` for acceptance, discarded tokens and device transfers.

## Generate or stream

```python
from contextlib import closing
import hemera as hm

with hm.from_pretrained("target.gguf") as target:
    print(target.generate("Start here", 24, draft="lookup"))

    with hm.from_pretrained("small.gguf") as draft:
        decoder = hm.SpeculativeDecoder(target, draft, draft_tokens=3)
        with closing(decoder.stream("The capital of France is", 24)) as pieces:
            for text in pieces:
                print(text, end="", flush=True)
        print()
        print(decoder.stats.summary())
```

You can also call `target.generate(prompt, 24, draft=draft)` or `target.stream(prompt, 24, draft=draft)`. Text inputs yield new text. For token IDs, `generate` returns prompt plus continuation and `stream` yields only new IDs. Both models must have equal vocabulary sizes, token bytes and special ID sets. If both are token-only models from `hm.tensor_parallel`, you must ensure the IDs have the same meaning. The target controls prompt encoding and stopping.

A decoder borrows both models and handles one active request at a time. Each request owns private paged KV caches. The draft cache opens only when a proposal can be used. Close a stream if you stop reading early. The latest statistics remain available after cleanup. Use separate [memory plans](inference-memory.md) for each model and allow space for both caches, workspaces and driver allocations. The CLI applies the memory budget, offload, reservation and window to the target. KV format and staging size apply to both. Use the Python API for independent settings.

## What happens at a mismatch

1. Ordinary prompt prefill produces the first token. The next pass feeds that pending token and the proposed continuation to the target under a causal mask. Each row predicts one next token. Long blocks can be split across device submissions.
2. Compare proposals in order. At the first mismatch, emit the target's correction and discard all later proposals. If every proposal matches, emit one extra target token when permitted. EOS and the output limit always stop generation.
3. Publish only verified cache rows. Page eviction waits until the accepted length is known. The next step overwrites any unreachable tail. The decoder falls back to ordinary generation when the draft exhausts its context or the target needs context replay.

Greedy resident GPU decoding reads back one ID per prediction. For sampling, use `temperature=0.7, top_k=20, seed=47`. The draft samples from a copy of the target's random state. The target samples each emitted ID from its own distribution, advancing its random state only along the accepted path. This works even for a lookup draft. Sampling transfers logits to the host. Different kernel shapes and floating-point rounding can change close choices, so check exact IDs on the chosen backend.

The adaptive policy starts with up to three draft tokens. Full acceptance grows the width by one up to `draft_tokens`. Partial acceptance reduces it. Repeated complete misses pause drafting for two to eight steps. Use `adaptive=False` or `--fixed` for a fixed requested width. Context, available pages, EOS and the remaining output length still bound each block.

## Measured on one Apple M1 Pro

Greedy Qwen3 Q4_K_M GGUF on WebGPU over Metal, FP32 KV, one request and 24 new tokens per run. Each row uses a fresh pair of measurements with three timed repeats per method after warm-up. Rates include cache creation, prefill, decoding and cleanup. Loading models, tokenization and separate profiling runs are excluded. All four comparisons matched ordinary token IDs on every run.

| Target | Draft | Prompt | Accepted | Target passes | Ordinary tok/s | Speculative tok/s | Ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4B | 0.6B | Capitals | 14/20 | 10 | 3.92 | 4.41 | 1.12× |
| 1.7B | 0.6B | Capitals | 15/18 | 9 | 9.17 | 9.01 | 0.98× |
| 1.7B | Lookup | Capitals | 5/12 | 19 | 8.93 | 8.02 | 0.90× |
| 1.7B | Lookup | Repetition | 14/17 | 10 | 8.79 | 13.60 | 1.55× |

“Capitals” used `The capital of France is`. “Repetition” used `red blue green ` five times including the trailing space. The model generated mostly repeated zeros in that case. Its high lookup speed reflects that repetition. The 4B model saved enough target work to offset 20 draft passes. The 1.7B model with the same draft spent about as long as ordinary generation. These short runs do not establish throughput on other prompts or hardware.

Target passes count logical forward calls including prefill. Each pass can perform several device submissions. Acceptance divides matched proposals by all proposals, including discarded suffixes. The transfer counters report logical payloads. This feature covers single-request Python generation and streaming. The continuous batcher and HTTP server still run ordinary decoding.
