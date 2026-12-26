# Hemera 0.60.0 verification

The following checks used the 0.60 development build on Apple Silicon with Python 3.15.3 and Blood 0.0.22. The release uses the same engine and training code.

| Check | Result |
|---|---|
| Source | 65 native tests and 3 build tests passed. Blood check and lint passed with an upstream Arrow advisory. Pyright reported zero errors and warnings. |
| [Combined training in 0.60](parallel-training.md) | Two CPU processes, each with two pipeline stages and two tensor ranks per stage, completed 10 updates on 1,046 valid targets. A local restart and a TCP loopback restart after terminating a worker at step 6 matched the uninterrupted export and all four checkpoint shards exactly. Changing to one or three processes with one stage preserved sample order with maximum weight error under 0.00002812. Two processes also shared one GPU via Metal and WebGPU in separate runs. |
| Gradient traffic in 0.60 | Three local CPU processes contributed 4, 7 and 12 targets to one update of 796,336 parameters. The profiler counted 12,741,376 gradient bytes plus 98 bytes of framing. Maximum gradient error was below 0.00000004 against one worker. A rejected overflow, timeout and a divergent checkpoint were also tested. |
| [Tensor-parallel training in 0.59](tensor-training.md) | Eight tied and untied comparisons on two and three CPU streams, CPU with WebGPU and CPU with Metal matched dense gradients within 0.000008. The two CPU ranks trained a 17,171,456-parameter model with a 16,777,472-element embedding. The largest physical slot held 8,388,864 values. A separate three-rank loss test covered 16,843,009 logical logits with a largest slot of 699,072 values. Its maximum gradient error was below 0.00000057. |
| Indexed replay in 0.59 | Restarting after step 10 reproduced all 20 updates over 960 targets with BF16 activation storage on two CPU streams. Every logged loss, gradient norm and sample-order digest matched. Both optimizer shards and the dense export were byte-identical. |
| [Resident online attention in 0.58](online-attention.md) | Twelve paired comparisons covered 256 to 4,096 tokens on CPU and WebGPU and 256 to 512 on native Metal. At 4,096, peak live stream buffers fell 80.8% on CPU and 79.4% on WebGPU. Both took longer. The largest online score product was 32 KiB. Neither path allocated a stream slot large enough for a full head of FP32 scores. Maximum absolute difference across outputs and dQ, dK and dV was below 0.000002. |
| Training in 0.58 | A 6,448-parameter decoder completed one CPU AdamW update on 4,096 byte targets using 12.96 MiB of peak live payload under a 16 MiB budget. The step downloaded zero bytes. The restored checkpoint and export agreed on all weights. Validation loss reproduced exactly. Another 171 host checks covered shared Q/K/V, parameter gradients and AdamW updates with maximum absolute difference below 0.000004. |
| [Activation storage in 0.57](activation-storage.md) | On CPU + CPU, CPU + Metal and CPU + WebGPU, both FP16 and BF16 reduced saved boundary bytes from 28,672 to 14,336 and stage payload from 16,384 to 8,192 per microbatch. The four-layer reference retained 73,864 bytes after forward in FP32 and 63,624 in compact storage. A 70,000-valued embedding after resume triggered FP16 overflow on CPU, Metal and WebGPU. A failed attempt preserved weights, slots and cursor, then FP32 retry succeeded. |
| Indexed training in 0.57 | Three two-stage CPU runs used the same 3,200 training targets and learning rates. After 100 updates, validation loss on 128 targets was 5.660641 in FP32, 5.660648 in FP16 and 5.660552 in BF16. All three exported probes matched. A v0.56 FP32 checkpoint resumed at 40 and verified at 41. |
| [State-space and hybrid models in 0.56](state-space.md) | Numerical scan checks covered both outputs, all seven arguments and shared inputs. Full and chunked parameter gradients agreed for both layouts. Pure recurrence retained 5,632 bytes at each of 61 chunk boundaries through 1,024 tokens and matched all 262,144 logits from one full pass. Both step-100 checkpoints matched 40 + 60 updates byte for byte. |
| [10M baseline in 0.55](indexed-resident.md) | A 10,061,760-parameter CPU Transformer completed 1,000 updates on 15,991 valid targets. Loss on the same 384 validation targets fell from 5.831 to 3.751. Forced termination after update 410 and restart at 400 reproduced all ten discarded updates. The exported logits matched in a fresh process. The separate step-800 archive reproduced update 801. |
| Indexed data in 0.54 | The 100-step CPU reference and 40 + 60 steps with a switch to two pipeline stages matched across 60 parameter and AdamW tensors, RNG state, token order and learning rates. CPU to WebGPU and back preserved sample order. Injecting a nonfinite gradient on one stage left weights, slots and cursor unchanged. |
| Schedule tuning in 0.53 | Five alternating trials per recipe plus held-out checks kept sequential execution on two CPU streams and on CPU with WebGPU. The tuner rejected placements that changed the update digest. |
| [Pipeline training in 0.52](pipeline.md) | Both schedules produced matching final weights in 18 timed runs across three configurations. With one M1 Pro GPU and the CPU, dense and NF4 exports also matched byte for byte with checkpointing enabled. Short benchmark results varied by placement and head tying. Physical two-GPU scaling remains unverified. |
| [Sharded training in 0.51](sharded-training.md) | All 30 update comparisons passed across CPU, CPU with WebGPU and CPU with Metal. For six layers, splitting across the CPU and WebGPU reduced the largest stage's weight, gradient and AdamW storage by 47.0%. The NF4 adapter matched byte for byte after resume. The machine had one GPU. |
| [Activation checkpointing in 0.50](activation-checkpointing.md) | On one M1 Pro the six-layer WebGPU benchmark used 38.9% fewer peak live stream bytes with replay and 48-token loss chunks. Throughput decreased 26.1%. CPU, WebGPU and Metal gradients agreed with standard execution to within 0.000001. The large-vocabulary check completed a 512-token batch with 32,769 classes. |
| [Resident adapters in 0.49](resident-adapters.md) | On one M1 Pro, all 45 packed projection checks and 24 decoder update comparisons passed across CPU, WebGPU and Metal. Naga compiled both packed training kernels to SPIR-V. The eight-step NF4 WebGPU run trained 896 parameters with zero downloads during updates. A checkpoint restart yielded a byte-identical adapter. |
| [Resident training in 0.48](resident-training.md) | On one M1 Pro, four paired WebGPU measurements yielded 61.6 tokens/s with individual dispatches and 378.4 with groups of up to 16. All eight exports and a resumed run matched byte for byte. CPU, Metal and WebGPU completed eight updates with zero training downloads. |
| [Speculative decoding in 0.47](speculative.md) | Four paired 24-token comparisons matched ordinary IDs on an M1 Pro. A 0.6B draft gave 1.12× on Qwen3 4B and 0.98× on 1.7B. Lookup gave 0.90× on a capitals prompt and 1.55× on repetitive output. |
| Python in 0.60 | 479 passed with Metal and WebGPU available. Five tests required a second GPU and one required a live RDMA endpoint. All six skipped. |
| Wheels in 0.60 | Eight ABI 22 wheels passed archive, architecture, checksum and 58 ABI export checks. The macOS arm64 wheel passed 443 tests in isolation with 42 skips. The extracted starter passed 45 focused tests with 9 skips, reproduced the measured gradient payload and resumed the step-5 checkpoint to match the supplied step-10 model and all four shards byte for byte. The remaining targets were cross-built and inspected only. |
| WebGPU in 0.46 | Naga compiled 402 shader variants to SPIR-V. Four local HTTP requests completed with INT8 KV and a 64-token window. All KV pages were released. |
| [Inference memory in 0.46](inference-memory.md) | Qwen3 1.7B and 4B matched the memory plan. At 32 fixed 1.7B prefixes, INT8 and INT4 KV preserved 30 and 28 FP32 top predictions respectively. On 4B, WebGPU INT8 KV matched all four greedy predictions on the Blood CPU FP32 KV path. |
| [Local WebGPU partitions and context benchmarks in 0.44](gguf.md) | SmolLM2 and Qwen3 matched 24 reference predictions on two and three local partitions. Automatic partitioning passed with a synthetic 17,301,504-element projection. SmolLM2 at 2,048 prompt tokens decoded at 38.84 tokens/s, up from 9.10. Naga translated 338 WGSL variants to SPIR-V. |
| [Fused WebGPU inference in 0.43](gguf.md) | On an M1 Pro, 24 full-vocabulary rows across two models agreed with the Transformers reference within 9e-5 and all greedy IDs matched. The 32-step SmolLM2 benchmark measured 60.72 decode tokens/s, up from 4.82 in 0.42. Naga translated 132 WGSL variants to SPIR-V. No Vulkan device was available. |
| [Packed GGUF on GPU in 0.42](gguf.md) | All 48 next-token predictions matched Transformers across SmolLM2 and Qwen3 on Metal and WebGPU. Maximum absolute logit error was 1.04e-4. The 20 WGSL lookup and projection variants translated to SPIR-V. Vulkan hardware remains untested. |
| [CPU GGUF in 0.41](gguf.md) | Ten Blood decoders matched gguf-py exactly on 534,240 values. All 64 full-vocabulary comparisons agreed on greedy IDs with Transformers, with maximum absolute error below 1.51e-4. Three CPU ranks served streamed and buffered SmolLM2 chat requests. |
| [Hugging Face checkpoints](huggingface.md) | 96 full vocabulary logit rows matched Transformers 4.57.6 within 1.42e-4 on SmolLM2-135M-Instruct and Qwen3-0.6B. Greedy IDs agreed across CPU, multiple CPU ranks, CPU + WebGPU and Metal. 1,200 randomized tokenizer inputs matched. |
| [Tensor parallel inference](tensor-parallel.md) | Verified dense, INT4 and INT8 projections, uneven shards and partial quantization groups, failure recovery, shared pages, cancellation, streaming and 64-bit offsets above 4 GiB. Two physical GPUs remain unverified. |
| [GPU paged decoding](gpu-inference.md) | 510 CPU comparisons over five decoder shapes on Metal and WebGPU on the same Mac. Maximum absolute logit error was 1.23e-6 or below with FP32 KV and 4.55e-4 or below with FP16 KV. All 48 INT4 streaming answers matched direct CPU decoding. Tests cover split prefill, shared tails, rollback, mixed sampling, cancellation and page reclamation. |
| [HTTP serving](server.md) | 16 protocol and server tests. The v0.36 CPU run matched all 256 streamed answers to direct generation. Local OpenAI Python client 3.76.1 exercised model discovery, text and chat completions and both response modes. |
| [Graph compilation](compiler.md) | Eager and compiled loss and gradient comparisons on five workloads. Maximum absolute gradient difference 8.20e-8. Fused stream tests reduced submissions from 18 to 10, including copies. |
| [Expert parallelism](experts.md) | 69 comparisons each for ordinary and compiled execution per placement against PyTorch 2.16.0 on CPU + CPU, CPU + Metal and CPU + WebGPU. Maximum absolute error 5.66e-7. BF16 hybrid Muon resumed byte for byte on two CPU workers. |
| Paged inference | 942 randomized next-token logit rows matched full-context CPU decoding across 32 dense and quantized configurations. [Mini-GPT inference](inference.md) returned identical token IDs on all three paths in 15 timed repetitions per format. |
| Adapter parity | 20 comparisons per CPU backend against a separate PyTorch 2.16.0 process. Maximum absolute error across the reference, parallel and Accelerate runs was 3.81e-6. |
| Mini-GPT | All 12 [adapter runs](adapters.md) improved loss over their initial frozen bases on 7,042 validation targets. The seed-7 NF4 run reproduced the same base, adapter, trainer state and merged weights after a split run. |

The earlier release below used a different validation window policy.

# Hemera 0.9.0 verification

Tested on an Apple M1 Pro with Blood 0.0.22 and Python 3.15.3.

| Check | Result |
|---|---|
| Source and build | Blood checks passed with zero lint findings. All 29 native tests and 3 build tests passed. Pyright reported no diagnostics |
| Python | All 88 tests passed with Metal and WebGPU available |
| PyTorch 2.16.0 | 325 comparisons passed on each of four backends. Maximum absolute difference was 1.43e-6 on reference and 9.54e-7 on Accelerate, Metal and WebGPU over Metal |
| Mini-GPT | The bundled checkpoint scored 2.94367 nats per byte on 7,032 targets, compared with 5.58295 at initialization |
| Wheels | All eight passed metadata, RECORD, architecture, binary format and 25 ABI export checks. The macOS arm64 wheel passed 84 tests in a fresh environment with 4 optional tests skipped. The other seven were cross-built and inspected only |

## Mini-GPT CPU timings

These are median wall times over 11 interleaved rounds after two warmups. The run used the same native binary as the 0.9.0 source build, with FP32 weights, 26,784 parameters and a 24-byte context.

| Workload | Blood reference | Apple Accelerate | Eager PyTorch 2.16.0 |
|---|---:|---:|---:|
| 20 AdamW updates | 38.81 ms | 24.09 ms | 57.38 ms |
| 32 greedy bytes | 5.73 ms | 1.32 ms | 11.04 ms |
| 7,032 validation targets | 40.37 ms | 19.37 ms | 22.57 ms |

PyTorch ran fastest with one intra-op thread in these tests. The generation comparison uses its final-query optimization. Hemera used its normal backend settings. The prompt filled the context, so the window slid at every step. Both frameworks generated identical bytes. PyTorch was faster in the separate matrix multiplication and 128-token attention tests. These timings apply to the measured workloads and machine. See the [benchmark protocol](../benchmarks/) to reproduce the comparisons.

## Historical results for 0.8.0

Tested on macOS arm64 with Blood 0.0.22 and Python 3.15.3. The installed wheel was verified in a fresh virtual environment outside the source tree.

| Check | Result |
|---|---|
| Blood source | Type and ownership checks passed. Zero lint findings |
| Native tests | 28 passed in release mode with Metal available |
| Python tests | 77 passed from source with Metal and wgpu 0.33.0. On CPU without the optional package or GPU, 69 passed and 8 device tests skipped |
| Pyright | No diagnostics for the library, typed example and language model trainer |
| PyTorch 2.1.2 | 325 comparisons per backend. Maximum absolute difference 1.43e-6 on the reference backend and 9.54e-7 on Accelerate, Metal and WebGPU over Metal |
| Native consumer | A separate Blood workspace loaded the same Python weights. All 11 parameter tensors matched exactly after one masked, clipped AdamW step |
| Local workers | Two unequal batches matched one larger clipped SGD update. Three workers reduced 65,537 elements across a chunk boundary |
| Resume | Two workers on the reference backend with FP16 inputs. One epoch and a two-epoch resume produced a byte-identical checkpoint to a continuous three-epoch run |
| Byte model | Mean token loss on the repeating sample over three epochs fell from 3.14231 to 0.20905 on reference CPU, 3.12376 to 0.11702 with two FP16 Metal workers, and 3.14221 to 0.19953 with one FP16 WebGPU worker |
| [Mini-GPT](../mini_gpt/) | A new 15-epoch CPU run reproduced the training checkpoint byte for byte. Mean validation loss fell from 5.58295 to 2.94367 nats per byte on 7,032 targets. Scoring after every epoch left the training state unchanged |
| Resident buffers | Blood Metal, Python Metal and Python WebGPU fit linear maps within 0.00054 of target weights after 30 GPU updates |
| Device check | Installed WebGPU wheel on M1 Pro. Maximum absolute decoder step error against CPU was 2.49e-6 for FP32 inputs and 5.10e-7 for FP16 inputs |
| NVIDIA selection | NVIDIA-only mode rejected the Apple adapter. Vendor and API filter tests passed. No physical NVIDIA or Vulkan runtime test |
| Build automation | `make release` passed on Apple Silicon with Blood 0.0.22, Zig 0.17.1 and LLVM 22.1.8. Three build tests passed |
| Wheel checks | Eight wheels for macOS, glibc Linux, musl Linux and Windows on x86-64 and ARM64. Verified each wheel's metadata, RECORD, binary format, CPU architecture and all 23 ABI exports |
| Intel Mac | Loaded the library extracted from the Intel wheel under Rosetta. A Zig client checked ABI version 3, a dot product and both input gradients |
| Linux and Windows | Cross-built and inspected. Linux runtime dependencies matched the requested libc. No execution tests on Linux or Windows |
| Native decoder | A four-token example predicted the expected next token with probability 0.99877 after 60 updates and a model-only checkpoint round trip |

The numerical comparison uses deterministic small inputs and tolerances of 2e-5 absolute and relative. The decoder comparison uses separate PyTorch projections, explicit repetition of K/V heads, and the same initial weights to compare logits, masked token loss, parameter gradients and updated weights. It includes the tied embedding. Tests demonstrate agreement on the covered cases. The examples do not establish model quality or a speedup from GPU execution.

### Attention memory in 0.8.0

On the reference CPU, the following isolated processes measured 41,549,824 bytes of peak resident memory for streaming and 225,869,824 bytes for dense attention. The loss differed by about 1.5e-8. This is process memory for this input on one Mac, including the Python interpreter. The suite also checks forward and backward at 4,097 tokens, where a dense square score tensor exceeds the element limit.

```sh
for method in streaming dense; do
/usr/bin/time -l python3 -B -c "import hemera as h; h.manual_seed(0); x=h.randn(2048,8,requires_grad=True); print('$method',h.nn.scaled_dot_product_attention(x,x,x,is_causal=True,implementation='$method').square().mean().backward_and_item(), x.grad.sum().item())" 2>&1 | head -5
done
```

## Reproduce

See the [build guide](build.md) for `make test-wheel`, `make release` and individual platform targets.

From the repository root with Blood on PATH and Python 3.15+, run the following commands.

```sh
blood check
blood lint
blood test --release
blood run
blood run hemera.language.main
python3 build_backend.py --inplace
python3 -m unittest discover -s tests -v
python3 -m examples.train_lm
python3 -m mini_gpt.evaluate
python3 -m pip wheel --no-deps --no-index --wheel-dir dist .
```

See [execution](execution.md) for optional dependency installation and NVIDIA device checks. The same WGSL shader was also translated to a SPIR-V binary with Naga 29.0.0 using `naga hemera/matmul.wgsl matmul.spv`. This verifies shader translation only.

Run `python3 -m examples.train_lm --backend metal` on a supported Mac. The native Metal test checks availability and runs its matrix assertions when a device is present. To run optional static checks, use `pyright --pythonversion 3.15 hemera mini_gpt examples/typed.py examples/train_lm.py examples/resident.py`.

Run `python3 -m tests.torch_parity` for the independent [PyTorch comparison](../tests/torch_parity.py). Set `TORCH_PYTHON` to a Python executable with PyTorch if it lives in a separate environment. Hemera requires Python 3.15 or newer.

The [language model tests](../tests/test_language.py) cover sampling, mode restoration, checkpoint resume with dropout, shifted labels, causal masking, gradient checking and global clipping. [Native tests](../tests/native/language_tests.blood) exercise the corresponding Blood operations. [Shape tests](../tests/test_shapes.py) cover runtime dimension checks. Other operating systems and large models have not been verified for this release.
