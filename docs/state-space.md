# State-space and hybrid training in Hemera 0.56

Use Python 3.15+ with the matching wheel or run `make inplace PYTHON=python3.15` in the checkout. The Blood CPU tape implements selective scan and its reverse pass. This release requires native ABI 19. The example needs no external packages, downloads or CUDA runtime.

## Try both models

Run these commands in a fresh directory containing the starter or from the checkout. The default model uses one state-space mixer followed by one attention mixer. Each block also has RMS normalization, residuals and a SwiGLU feed-forward network.

```sh
python3.15 -m mini_gpt.train_hybrid --steps 40 --checkpoint runs/hybrid.json
python3.15 -m mini_gpt.train_hybrid --steps 60 --checkpoint runs/hybrid.json --resume
python3.15 -m mini_gpt.train_hybrid --layout ssm,ssm --steps 100 --checkpoint runs/ssm.json
```

Each update uses two 24-byte windows from the bundled training split. The default chunks have lengths 7, 7, 7 and 3. The code weights each chunk by its length, retains gradients across the boundaries and performs one AdamW update after the whole batch. Use `--text` and `--validation` for separate byte files. The checkpoint binds the architecture, file contents, chunk size and sampling settings. The saved step selects the next training windows. A resume adds the requested number of steps.

## Use Hemera directly

```python
import hemera as hm

hm.manual_seed(56)
cfg = hm.nn.HybridConfig(layout=("ssm", "attention"), width=32, hidden=64,
                         state_size=8, context_length=24)
model = hm.nn.HybridLM(cfg)
opt = hm.optim.AdamW(model.parameters(), lr=0.003)
ids = hm.tensor([[72, 101, 108, 108, 111]], dtype=hm.int32)
opt.zero_grad()
loss = model.loss(ids[:, :-1], ids[:, 1:])
print(loss.backward_and_item())
hm.nn.clip_grad_norm_(model.parameters(), 1.0)
opt.step()

model.eval()
with hm.no_grad():
    prefix, state = model.forward_chunk(ids[:, :3])
    suffix, state = model.forward_chunk(ids[:, 3:], state)
    print(suffix.shape, state.position, state.nbytes)
print(model.generate([72, 101], 6))
```

Use `model(ids)` for full sequences. With `forward_chunk`, pass the returned state to the next call in the same row order and start each independent sequence with `None`. Do not reuse a state after changing the weights. A state keeps its gradient history unless you call `state.detach()` or run inside `hm.no_grad()`. Set `eval()` to disable dropout when comparing chunk boundaries. Use both `eval()` and `no_grad()` during manual decoding.

`model.eval().batcher(max_sequences=4, max_batch_tokens=8)` returns a continuous batcher with per-request state. Use it as a context manager and call `submit`, `step` and `cancel` as in the [inference guide](inference.md). The reference path processes active slots serially. Completing or cancelling a request releases its state.

Pure SSM layouts can consume arbitrarily many chunks of up to `context_length` tokens. A hybrid layout retains attention keys and values, so the combined prefix and new inputs must fit in the context. Generation checks the requested worst case before admission. The last sampled token needs no additional forward pass.

## Scan and mixer

`hm.nn.selective_scan(x, delta, a, b, c, d, initial=None)` returns the output sequence and final recurrent state. Its dimension annotations are checked at runtime. All inputs are floating-point host tensors.

| Input | Shape | Meaning |
|---|---|---|
| x, delta | [batch, time, channels] | Input and discretization step per channel |
| a | [channels, state] | Signed diagonal rates |
| b, c | [batch, time, state] | Input and readout coefficients shared across channels |
| d | [channels] | Direct skip gain |
| initial | [batch, channels, state] | Recurrent state, zero by default |

For each example, token and channel, the update is

```text
h = exp(delta * a) * h + delta * x * b
y = sum(c * h) + d * x
```

Supply signed rates and steps directly to the scan. `hm.nn.Mamba(width, state_size, expand=2, kernel_size=4)` learns negative rates via `-exp(a_log)`, positive steps via softplus, token-dependent write and readout coefficients, and a SiLU gate. It applies a causal depthwise convolution before the scan. Its `forward_chunk` accepts and returns a `MambaState` containing the recurrence and the most recent pre-convolution inputs. The default forward returns a tensor of the same shape as the input.

Native callers use `let (y, state) = tape.selective_scan(x, delta, a, b, c, d, initial)?` inside a Blood compute provider. Both results can contribute to the same loss. The reverse pass recomputes one scalar trajectory at a time with scratch proportional to the chunk length. It never divides by a decay factor. Full backpropagation still retains the graph across chunks.

From the source checkout, compile and run the native example. Its loss depends only on the second chunk. The printed gradients show how the first chunk influenced it.

```sh
.tools/blood/blood build hemera.scan.main --release -o build/scan
./build/scan
```

## CPU verification

Both examples used the same 384 validation targets from eight fixed batches and 100 AdamW updates. The validation batches are sampled windows and can overlap. The one-token probe checks all 256 logits at each of 24 positions on the first validation example.

| Layout | Parameters | Initial loss | Final loss | State at token 1 | State at token 24 |
|---|---:|---:|---:|---:|---:|
| ssm,ssm | 37,408 | 5.5503 | 3.2071 | 5,632 B | 5,632 B |
| ssm,attention | 32,096 | 5.5598 | 3.2881 | 2,944 B | 5,888 B |

Both runs matched the full-sequence logits exactly on this probe. Restarting at step 40 and training 60 further updates reproduced the uninterrupted step-100 checkpoint byte for byte. These are small correctness checks with different parameter counts. They do not establish comparative language quality or throughput.

For a longer recurrence check, the trained pure SSM processed the first 1,024 validation bytes in 61 chunks of up to 17 tokens. Its state remained 5,632 bytes at every chunk boundary. A full pass with the same weights and an expanded context limit reproduced all 262,144 logits exactly on the CPU reference backend. This verifies that changing chunk boundaries preserves the computation.

State bytes count logical FP32 recurrent, convolution and KV tensors for one sequence. Weights, allocator overhead and transient training buffers are excluded. Each SSM layer uses `4 * width * expand * (state_size + kernel_size - 1)` bytes per sequence. Each attention layer adds `8 * kv_heads * (width / heads)` bytes per token. Multi-token chunks with an attention prefix use a dense rectangular score matrix.

The implementation targets host tensors and the existing CPU trainer. There is no resident GPU scan, pretrained Mamba checkpoint importer, padding-state mask or distributed hybrid planner. Ignoring a target with `-100` excludes it from the loss while its input still advances the recurrence. Keep independent sequences separate.
