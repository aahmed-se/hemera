# Plan a decoder training step

Use the 0.58 development checkout and rebuild with `make inplace`. You can inspect a configuration before allocating weights or use the model and optimizer you intend to train. [Indexed device selectors](devices.md) such as `nvidia:1` work in plans and hardware profiles. Offline validation skips adapter discovery.

## Mini-GPT

```sh
python3 -m mini_gpt.pretrain --plan-only --preset 10m --backend parallel
python3 -m mini_gpt.pretrain --plan-only --preset 10m --backend parallel --checkpoint-blocks --memory-mib 1024 --reserve-mib 256
```

New runs learn the BPE vocabulary in memory to determine the actual embedding size and layer count. A dry run stops there, before creating an output directory, token cache, model or checkpoint. Use `--resume --plan-only --out runs/first` to inspect saved settings. Remove `--plan-only` to train with the same checks. An oversized estimate exits with the byte shortfall before writing run files. The budget applies to this invocation and can change on resume.

## Python

```python
import hemera as hm

cfg = hm.nn.DecoderConfig(vocab_size=8192, context_length=512, width=320,
                          hidden=832, layers=7, heads=8, kv_heads=4)
cpu = hm.Hardware("parallel", host_bytes=1024 << 20, host_reserve_bytes=256 << 20)
estimate = hm.plan(cfg, optimizer="adamw", device=cpu, batch_size=1,
                   sequence_length=512, accumulation_steps=2, checkpoint_blocks=True)
print(estimate.memory_report())
estimate.validate()
```

This configuration has 10,367,680 parameters. Its FP32 weights, gradients and two AdamW moment arrays total 158.2 MiB. One FP32 logits tensor occupies another 16 MiB. Checkpointing reduces saved block activations and budgets one block for replay. Accumulation keeps all input batches in the group but runs a single tape at a time.

A [mixture of experts](moe.md) plan includes all experts in parameter, gradient and optimizer storage. `active_parameter_count` excludes the unselected routed experts per token. Routing activations and temporary packed products have separate allowances. GPU transfer estimates are conservative because assignment counts vary between batches.

Use `optimizer="muon"` for the [hybrid decoder split](muon.md). Hidden matrices use one velocity buffer each. AdamW parameters keep two moment buffers. The scratch estimate includes temporary matrix products for the largest Muon update. Pass a live optimizer instance to plan a custom grouping.

The live API reads parameter metadata, including weight tying and optimizer membership. It does not execute a forward pass, consume training data, initialize moments or advance the RNG.

```python
model = hm.nn.CausalLM(cfg)
optimizer = hm.optim.AdamW(model.parameters())
with hm.backend("parallel"):
    estimate = hm.plan(model, optimizer=optimizer, batch_size=1)
    estimate.validate()
```

An existing `hm.Trainer` provides `trainer.memory_plan()`. This uses the dataset shape, accumulation count, model and optimizer. The trainer uses its configured precision. Direct calls to `hm.plan` default to the active backend and autocast policy. Explicit overrides let you compare scenarios without changing execution. Use matching settings when training. Supported optimizer names are `"adamw"` (default), `"adam"` and `"sgd"`. Pass a live SGD instance to include momentum or a live optimizer to account for a subset of parameters.

Use [distributed planning](distributed.md) for per-rank optimizer slots and communication buffers. The CLI accepts `--devices cpu cpu --shard-optimizer --plan-only`.

## Hardware descriptions

Declare usable budgets in integer bytes. For example, save this as `worker.json` to model a discrete NVIDIA GPU using Vulkan through WebGPU.

```json
{
  "device": "nvidia",
  "host_bytes": 8589934592,
  "host_reserve_bytes": 1073741824,
  "device_bytes": 4294967296,
  "max_buffer_bytes": 134217728,
  "unified": false
}
```

```python
worker = hm.Hardware.from_json("worker.json")
remote = hm.plan(cfg, device=worker, precision=hm.float16)
print(remote.memory_report())
remote.validate(require_available=False)
```

Planning and offline validation make no GPU calls. On the training host, `validate()` also checks local backend availability. It raises `MemoryError` for a budget violation and `ValueError` for an unavailable backend. Invalid dimensions and unsupported execution combinations fail when building the plan. A profile does not install a driver, select an adapter or allocate buffers.

- `reference`, `parallel` and `accelerate` use only the host budget.
- `metal` defaults to unified memory. Device allocations count towards the host budget in addition to an optional GPU-specific cap. Set `unified=False` for discrete memory.
- `webgpu`, `vulkan` and `nvidia` default to separate memory pools. Set `unified=True` for an integrated GPU sharing system memory.
- Unspecified limits remain unchecked. The planner does not query available RAM or VRAM. When supplied, `max_buffer_bytes` applies to the largest individual GPU tensor buffer. `host_reserve_bytes` leaves part of the host budget for other allocations.

## How to interpret the numbers

This estimates tensor storage for one worker running a full update on the built-in causal decoder, without a padding mask. The estimate combines buffers that may peak at different times. It excludes Python object overhead, allocator retention, backend-private allocations, mapped files, loader prefetch and checkpoint serialization. Peak process memory can exceed the estimate. Measure a representative training run and leave headroom. The limits are preflight checks, with no operating-system memory enforcement.

- Host storage includes FP32 parameters, gradient arrays, optimizer slots, inputs, masks, packed tape inputs and gradients, Blood leaf values and adjoints, retained activations, replay, logits and temporary work buffers. `tape_input_bytes` is per microbatch and can be compared with `hm.profile_storage()` around one `backward_and_item()` call.
- The CPU fast path supports tied dense decoders with FP32, FP16 or BF16 projection inputs and FP32 master weights. Only this path supports block checkpointing. It combines batch and sequence dimensions for the weight gradient. The planner accounts separately for the expanded graph used by other paths. All tensors still obey the 16,777,216-element limit, including any batched gradients on the expanded path.
- `attention_score_bytes` is part of scratch. The [online algorithm](precision.md) bounds two score buffers at 16 KiB for ordinary decoder head sizes. This estimate excludes the rest of attention workspace.
- GPU backends execute matrix products. The host retains the rest of the training step. Device storage includes cached projection weights and the largest synchronous matrix operation. FP16 rounds inputs, while adjoints and results remain FP32. BF16 uses explicit rounding on the FP32 tape.
- Upload and readback totals count logical tensor payloads per update, starting with a cold weight cache and reusing it across microbatches. These figures exclude command metadata and driver staging. On unified memory they describe buffer operations. Physical bus traffic may differ.

## Native Blood

```blood
let cfg = hemera.DecoderConfig {
    vocab_size: 8192, context_length: 512, width: 320, layers: 7,
    heads: 8, kv_heads: 4, hidden: 832
}
let opt = hemera.Optimizer.adamw()?
let memory = cfg.memory_plan(1, 512, true)?
let required = memory.training_bytes(opt)
```

The native estimate covers the tied FP32 decoder. Use the same checkpoint flag in `BoundLM.forward`. The native tape retains public adjoints for inspection and uses no Python packing buffers, so its total differs from Python. See the [working example](../examples/native/language.blood).
