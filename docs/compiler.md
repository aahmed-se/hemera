# Hemera 0.56 · Graph compilation and kernel fusion

Use `hm.compile` to specialize a tensor function or `--compile` to enable the same optimizer during mini-GPT training. Python runs on each invocation, including its branches and random draws. The compiler caches the Blood instructions for each compatible tensor graph. Compilation is optional. The ordinary path remains the default.

This development build requires Python 3.15+ and native ABI 19. In a source checkout, run `make inplace` once. With the extracted starter, install a local wheel as shown in its README.

## Try it

```python
import hemera as hm

@hm.compile
def loss(gate, up, gain):
    h = hm.nn.swiglu(gate, up)
    return hm.nn.rms_norm(h, gain).square().mean()

gain = hm.nn.Parameter(hm.ones(64))
optimizer = hm.optim.AdamW([gain], lr=0.001)
for step in range(4):
    optimizer.zero_grad()
    value = loss(hm.randn(32, 64), hm.randn(32, 64), gain)
    print(step, value.backward_and_item())
    optimizer.step()
print(loss.stats)
```

The first evaluation builds a plan. The remaining three reuse it with fresh activations and updated weights. A lazy expression compiles when it is evaluated, including when a later reduction calls `backward()`. Under `hm.no_grad()`, return a single tensor from the wrapped function. A host result is materialized before returning.

Use `compiled = hm.compile(model.loss, max_plans=4)` for a bound method. By default a compiler retains up to eight plans and evicts the least recently used entry. Call `compiled.compiler.clear()` to release the plans and keep the cumulative counters. To cover a training loop with several functions, use a shared compiler.

```python
compiler = hm.GraphCompiler(max_plans=4)
with compiler.activate():
    losses = trainer.train(10)
print(compiler.stats)
```

## Mini-GPT

```sh
python3.15 -m mini_gpt.compare_compile --repeats 15 --out timings.json
python3.15 -m mini_gpt.pretrain --preset moe --compile --pack --steps 6 --out runs/fused --profile profiles/fused --profile-warmup 1 --profile-steps 3
python3.15 -m mini_gpt.pretrain --resume --compile --out runs/fused --steps 2
python3.15 -m mini_gpt.score_stream runs/fused
```

With multiple worker streams, add `--expert-devices cpu cpu` to both training commands. On Apple Silicon use `cpu metal`. Use `nvidia:0 nvidia:1` with two NVIDIA Vulkan adapters and the optional WebGPU package. The compiler flag and worker placement apply to the current invocation. You may resume with the ordinary path. Plans and device handles stay out of checkpoints.

Open `profiles/fused/report.html` to see operation counts and durations. The Perfetto trace includes compiler spans with cache outcomes, node counts, instruction counts and fusion counts. The command prints cumulative plan hits, misses, fallbacks and fused evaluations. An existing dense decoder instruction can already contain optimized operations and need no additional rewrites.

## What changes

| Expression | Execution |
|---|---|
| `gate.silu() * up` with equal shapes on the host tape | One Blood SwiGLU instruction plus its derivative |
| `hm.nn.rms_norm(x, gain)` with a vector gain and the default constant epsilon | One weighted RMSNorm instruction plus its derivative |
| `x.square().sum()` or `x.square().mean()` | Direct reduction without storing the square. Native Blood exposes `Tape.square_reduce(x, mean)` |
| `hm.nn.swiglu(gate, up)` on streams, including routed experts | One forward submission and up to two adjoint submissions using Blood CPU, Metal or WebGPU |

The compiler preserves intermediates with multiple consumers. Nonmatching shapes, custom RMSNorm epsilon, differentiable epsilon and partial reductions retain ordinary instructions. The cache checks connectivity and repeated operands, shapes, dtypes, tracking flags, backend and operation metadata. Each evaluation rebinds inputs, parameter versions, decoder dropout seeds, expert workers and GPU weights. Backward still checks for stale parameters and changed borrowed buffers. Packed quantized projections embed model data in the current bytecode format, so these graphs bypass caching.

This is a graph optimizer for Hemera's lazy tape. It selects existing native instructions and specialized stream kernels. Python function calls and graph construction still run. There is no arbitrary Python-to-machine-code compiler. The expert path continues to use host staging. Small dynamic graphs can cost more to inspect than they save. Measure your own workload before enabling it by default.

## Measurements

These local results used Python 3.15.3 on an Apple M1 Pro. Each row compares the same workload with compilation disabled and enabled. The benchmark alternates order for 15 timed repetitions after a single warmup per path. It times graph construction, forward and backward with fixed inputs and weights. It checks losses and all tracked gradients outside the timers. Optimizer updates are excluded.

| Workload | Ordinary median | Compiled median | Speedup |
|---|---:|---:|---:|
| SwiGLU, weighted RMSNorm and mean square on 256 × 256 CPU inputs | 2.602 ms | 0.821 ms | 3.17× |
| Mini-MoE, grouped CPU | 2.251 ms | 1.971 ms | 1.14× |
| Mini-MoE, CPU + CPU experts | 15.776 ms | 10.934 ms | 1.44× |
| Mini-MoE, CPU + Metal experts | 356.719 ms | 171.852 ms | 2.08× |
| Mini-MoE, CPU + WebGPU experts | 155.713 ms | 115.921 ms | 1.34× |

The fixed mini-MoE uses 39,328 parameters, 48 token positions, two layers and top-2 of four experts. Maximum absolute gradient error was 8.20e-8 across all five workloads. Grouped CPU had the lowest end-to-end time for this mini-MoE. Metal and WebGPU used the same physical Apple GPU in separate tests. No NVIDIA or two-GPU performance was measured.

The separate training profile uses CPU + Metal, the learned vocabulary, 41,376 parameters, dropout and AdamW. Six updates reused one plan five times, with 30 fused weighted normalizations and 48 stream SwiGLU calls. Three measured updates recorded 15 weighted normalizations and 24 stream gates without dropped events.
