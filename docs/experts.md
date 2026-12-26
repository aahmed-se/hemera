# Hemera 0.35 · Local expert parallelism

A single Blood CPU tape routes each token to its top-k experts. Each routed expert has one worker and one local device stream. During training, the stream computes the expert output, input gradient and all three weight gradients. The host keeps the original FP32 parameters, optimizer, attention, shared experts, gate probabilities and auxiliary losses.

This development build targets one computer. It uses host memory for transfers and needs no CUDA or NCCL. For the small bundled model, ordinary grouped CPU execution is faster. Use expert parallelism to check placement, transfers and numerical agreement on your hardware.

Enable [kernel fusion](compiler.md) with `--compile` to reduce expert stream submissions during forward and backward. The measurements below use ordinary execution.

## Try it

Use Python 3.15 or newer with the matching wheel. In a source checkout, rebuild the Blood library with `make inplace` for ABI 10. The portable example uses two CPU streams and the bundled text.

```sh
python3.15 -m mini_gpt.pretrain --preset moe --expert-devices cpu cpu --pack --steps 6 --out runs/experts --profile profiles/experts --profile-warmup 1 --profile-steps 3
python3.15 -m mini_gpt.pretrain --resume --expert-devices cpu cpu --steps 2 --out runs/experts
python3.15 -m mini_gpt.score_stream runs/experts
python3.15 -m mini_gpt.compare_experts --repeats 11 --out experts.json
```

On Apple Silicon, use `--expert-devices cpu metal`. For NVIDIA, install the optional WebGPU dependency and a working Vulkan driver. Confirm that both hardware adapters appear before running the two-GPU command.

```sh
python3.15 -m pip install 'wgpu>=0.33,<0.34'
python3.15 -c "import hemera as hm; print(hm.webgpu.adapters('nvidia'))"
python3.15 -m mini_gpt.pretrain --preset moe --expert-devices nvidia:0 nvidia:1 --plan-only
python3.15 -m mini_gpt.compare_experts --expert-devices nvidia:0 nvidia:1
python3.15 -m mini_gpt.pretrain --preset moe --expert-devices nvidia:0 nvidia:1 --accumulate 2 --steps 10 --out runs/pair
```

The offline plan lists expert ownership and maximum resident weight bytes per worker across all layers. It skips hardware discovery. The ordinary host memory estimate excludes extra worker buffers, activation staging, stream pools and cached weights. It cannot guarantee that a placement fits.

Use the default reference backend, `--backend parallel` or, on macOS, `--backend accelerate` for the coordinator. The expert selector belongs to each invocation. Omit it on resume to return to grouped execution. Keep the same placement, software and machine for bitwise comparisons. Checkpoints retain model names, optimizer state, RNG, token position and schedule. The trainer accepts AdamW, hybrid Muon, gradient accumulation and FP32, FP16 or BF16 projection policies.

## Python

```python
import hemera as hm

hm.manual_seed(7)
layer = hm.nn.MoE(32, 64, hm.nn.MoEConfig(experts=4, top_k=2, shared_experts=1))
x = hm.randn(2, 24, 32, requires_grad=True)
opt = hm.optim.AdamW(layer.parameters(), lr=0.001)
with hm.ExpertParallel(layer, ("cpu", "cpu"), placement=(0, 1, 1, 0)) as group:
    opt.zero_grad()
    y, routes = layer.forward_with_routing(x)
    loss = y.square().mean() + routes.auxiliary_loss
    print(loss.backward_and_item())
    opt.step()
for stats in group.stats:
    print(stats.worker, stats.experts, stats.rows, stats.activation_bytes)
```

Pass the whole `hm.nn.CausalLM` to cover every MoE layer. Enter the context before building the loss and evaluate any lazy expressions inside it. Each placement context is single-use. Exiting drains streams, releases the cache and restores ordinary grouped execution. A graph captured in an expired placement will raise an error.

By default expert `e` runs on worker `e % len(devices)`. The optional placement supplies one worker index per expert and applies to each layer. Every worker must own at least one expert in each layer. A worker with no rows in a batch runs no projections. Duplicate GPU adapters are rejected after selector resolution. Use indexed WebGPU selectors throughout a multi-GPU placement to avoid selecting one GPU through both Metal and WebGPU.

## Dispatch and return

1. Blood performs a stable counting sort of assignments. It saves the inverse permutation and packs exactly `tokens × top_k` rows. Validity masks affect router diagnostics and auxiliary loss. Dispatch still includes padded positions, matching the ordinary MoE.
2. Independent workers submit their assigned rows to device streams. Each active expert caches its gate, up and down weights until the parameter version changes. The stream keeps intermediates for backward. The host restores choice order, applies the gates and sums expert outputs.
3. Blood packs output gradients in the same order. Workers return input gradients and parameter gradients. Repeated token contributions add together. Idle experts receive zero gradients, so optimizer momentum and weight decay retain their usual semantics.
4. Host gradients are updated after the tape succeeds. Worker exceptions are propagated to the caller. The host optimizer updates master weights. Changed weights transfer on their next use.

The native Blood API exposes `Tape.dispatch_experts(x, ids, n, job)` and `Tape.backward_experts(output, seed)`. Supply a `Compute` layer and an `ExpertExchange` provider. Its `run(job, reverse, counts, input)` receives packed FP32 rows and returns an equal-length buffer. Use a distinct job ID per invocation to retain state. On reverse, counts are empty and the input holds packed output gradients. The provider owns expert weights, saved activations and weight gradients. The Python implementation supplies local streams through this interface. Native callers provide their own executor.

## Measure

Open `profiles/experts/report.html` or load the trace in Perfetto. The expert forward and backward spans identify the layer, worker, resolved device, routed rows and activation bytes. Overlapping spans can sum to more than wall time. Counters in `group.stats` are cumulative per layer and worker. Activation bytes include input and output for each direction, eight bytes per FP32 feature per assignment per direction. Weight bytes count cache uploads. Gradient bytes count returned parameter gradients. These are logical payloads, including CPU copies. They exclude protocol overhead and internal allocations.

The following measurements used a single M1 Pro GPU, Python 3.15.3 and the reference CPU coordinator. Metal and WebGPU reached the same physical GPU in separate runs. The benchmark used 39,328 fixed parameters, a byte-level vocabulary of 256 tokens, two layers, top-2 of four experts, 48 token positions and no dropout. Each median covers 11 alternating timed forward and backward runs after one warmup. It excludes optimizer updates and compares every parameter gradient after every pass.

| Workers | Grouped CPU | Expert parallel | Maximum absolute gradient error |
|---|---:|---:|---:|
| CPU + CPU | 2.41 ms | 14.64 ms | 1.04e-7 |
| CPU + Metal | 2.52 ms | 349.30 ms | 8.94e-8 |
| CPU + WebGPU | 3.34 ms | 144.69 ms | 9.69e-8 |

All paths reported the same loss of 5.577396. Dispatch and many small synchronized device operations dominate this example. The separate training trace uses learned BPE tokens, 41,376 parameters, AdamW and CPU + Metal. That run resumed on CPU + WebGPU after six updates and returned to grouped CPU after eight. Another two-CPU BF16 hybrid Muon run produced byte-identical checkpoints when split and resumed.

Two physical GPUs and NVIDIA hardware were unavailable for testing. The hardware test runs when two WebGPU adapters are visible. This mode has no peer-to-peer GPU transfers, multi-host expert exchange or sharded optimizer. Keep `--expert-devices` separate from the data-parallel flags `--devices`, `--world-size`, `--shard-optimizer` and network transports.
