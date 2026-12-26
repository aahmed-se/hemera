# Mixed precision and online attention in Hemera 0.38

Start with FP32 for the fastest training on the tested reference CPU. Choose BF16 or FP16 to test the effect of lower precision on matrix inputs. Choose online attention to bound score memory as the sequence grows. These settings are independent.

Use Python 3.15+ and the matching 0.38 development wheel. From a source checkout, run `make inplace` to rebuild native ABI 12 before using the examples.

## Train and resume

Run these commands from the starter folder or repository root. They use the bundled corpus and a tied dense CPU decoder.

```sh
python3.15 -m mini_gpt.pretrain --out runs/mixed --steps 20 --pack --precision float16 --attention online --checkpoint-blocks
python3.15 -m mini_gpt.pretrain --out runs/mixed --resume --steps 10
python3.15 -m mini_gpt.score_stream runs/mixed
python3.15 -m mini_gpt.pretrain --plan-only --preset 10m --precision bfloat16 --attention online --checkpoint-blocks
```

Allowed precisions are `float32` (default), `bfloat16` and `float16`. Resume reads the original precision and attention mode from the run. Older plans default to FP32 and automatic attention. Block replay recomputes each block using its original precision and dropout seeds. It requires a tied dense CPU decoder without a key padding mask. The MoE preset accepts mixed precision with replay disabled. Its router uses FP32.

## Python training

Pass an existing decoder, optimizer and indexed or streaming dataset to the trainer.

```python
import hemera as hm

def train(model, optimizer, data):
    trainer = hm.Trainer(model, optimizer, data, precision=hm.float16,
                         accumulation_steps=2, max_grad_norm=1.0)
    print(trainer.memory_plan().attention_score_bytes)
    losses = trainer.train(10)
    trainer.save("trainer.safetensors")
    return losses
```

The host trainer keeps FP32 parameters, gradients and optimizer state. Lower precision applies to eligible matrix inputs. Outputs, normalization, attention softmax and loss use FP32. The reference path rounds operands and computes in FP32. It can require extra temporary space. Selecting BF16 or FP16 does not halve training memory or guarantee a hardware speedup.

With FP16, the trainer scales the backward seed, checks all gradients, unscales once per accumulated update and clips before stepping. On overflow, it halves the scale and retries the same data and dropout masks. The optimizer, cursor and learning-rate schedule advance only on success. The scale starts at 65,536 and doubles after 2,000 consecutive successful steps up to 2²⁴. Trainer snapshots include the scale and counters. A nonfinite forward loss or persistent overflow at unit scale raises an error. BF16 and FP32 skip scaling.

For a custom host loop, create one scaler outside the loop. A false return from `step` means the update was skipped. Custom loops control their own retry and random state.

```python
import hemera as hm

scaler = hm.GradScaler()

def attempt(model, optimizer, ids, targets):
    optimizer.zero_grad()
    with hm.autocast(hm.float16):
        loss = model.loss(ids, targets)
    value = scaler.backward(loss)
    applied = scaler.step(optimizer, max_grad_norm=1.0)
    return value, applied
```

## Choose attention

```python
import hemera as hm

q, k, v = [hm.randn(2, 4, 257, 32, requires_grad=True) for _ in range(3)]
out = hm.nn.scaled_dot_product_attention(q, k, v, is_causal=True,
                                          implementation="online")
print(out.square().mean().backward_and_item())
```

Set `DecoderConfig(attention=...)` or use `--attention` when creating a run.

| Mode | Host behavior |
|---|---|
| `auto` | Tiled CPU execution uses online attention from 256 eligible keys and 16 query rows. Smaller inputs normally stream. |
| `streaming` | Processes one row or a query tile against the visible keys. Often faster at moderate lengths. |
| `online` | Uses up to 32 queries by 64 keys, updating the running maximum and softmax denominator. Backward recomputes probabilities. |
| `dense` | Available only on the Python attention function for small reference comparisons. Materializes the full score matrix. |

Online attention supports causal and rectangular inputs, grouped heads, broadcast batches and key padding masks. A true mask entry excludes a key. Fully masked rows return zeros. Nonfinite operands or excessive feature widths can trigger a fallback. The amount of computation still grows quadratically for full attention. The two FP32 score tiles use at most 16 KiB on the online path. Inputs, outputs, adjoints and projection buffers need additional memory. The usual 16,777,216-element limit applies to each tensor.

On a resident stream, use `auto` or `streaming` with rank-two FP32 matrices and no padding mask. Resident attention splits only the query axis into at most 32 rows per tile. It generates the causal mask on device and replays each tile during backward. The score workspace therefore grows with key length. Stream autocast rounds matrix inputs while keeping differentiable storage and updates in FP32. Dynamic loss scaling is a host trainer feature.

```sh
python3.15 -m mini_gpt.resident --device cpu --precision bfloat16 --length 64 --steps 12
```

For native Blood, create a tiled tape and call `t.set_precision(hemera.Precision.BFloat16)` before building the graph. The attention mode is the final argument to `t.attention(q, k, v, true, .None, hemera.AttentionMode.Online)`. Run `blood run hemera.precision_demo.main --release` in the source checkout.

## Local measurements

Run `python3.15 -m mini_gpt.compare_precision --json` to repeat the experiment. These figures come from one macOS arm64 machine with Python 3.15.3, the Blood reference CPU backend and Hemera 0.26.0.dev0.

The byte-level starter ran 100 AdamW updates per seed with four 24-byte windows per step. Seeds 7, 13 and 23 used identical starting weights and batches within each comparison. The precision order rotated. Timings exclude validation. Each run was evaluated in FP32 across 7,042 held-out targets.

| Projection inputs | Median training tokens/s | Median validation loss in nats/byte |
|---|---:|---:|
| FP32 | 52,727 | 3.389992 |
| FP16 | 43,616 | 3.389996 |
| BF16 | 43,023 | 3.390009 |

The attention test used one causal head of width 32 at 2,048 tokens. Each method ran in a fresh process, with one warmup and three timed forward and backward evaluations. The score column estimates two FP32 score-sized buffers. Peak memory is measured for the entire process, including the Python runtime.

| Method | Score buffers | Peak process memory | Median time |
|---|---:|---:|---:|
| Dense | 32 MiB | 155.9 MiB | 196.6 ms |
| Streaming | 512 KiB | 44.3 MiB | 101.8 ms |
| Online | 16 KiB | 42.8 MiB | 136.2 ms |

Online attention reduced the score buffer estimate by 32× relative to streaming. Process memory fell by about 1.5 MiB and runtime increased by about 34%. The small training benchmark measures precision separately from this longer attention test. Neither experiment establishes performance at large model sizes.

For independent numerical checks in the source tree, point `TORCH_PYTHON` at an interpreter with PyTorch and run `python3.15 -m tests.precision_parity`. The test compares forward values and gradients against PyTorch for mixed products and masked attention. The largest absolute difference measured locally was 1.43e-6 across reference, parallel, Accelerate, Metal and WebGPU on Apple Silicon. NVIDIA hardware was unavailable for these tests.
