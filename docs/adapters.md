# Fine-tune mini-GPT with LoRA and QLoRA

For Metal, WebGPU or a CPU stream, see [resident adapter training](resident-adapters.md). The examples here use the ordinary host trainer.

Hemera 0.50 uses Python 3.15+ and native ABI 18. From a source checkout, run `make inplace` once. With the extracted starter, install the matching wheel using the command in its README. CPU execution uses Python and Blood. The weights and byte-level training data are local.

## Run a comparison

```sh
python3.15 -m mini_gpt.finetune --format nf4 --steps 40 --merge --out runs/nf4
python3.15 -m mini_gpt.score_adapter runs/nf4 --prompt "The model "
python3.15 -m mini_gpt.finetune --format float32 --steps 40 --out runs/lora
python3.15 -m mini_gpt.finetune --resume --steps 10 --out runs/nf4
```

The first command freezes the bundled 26,784-parameter decoder, packs all seven projections in each block and trains 896 FP32 parameters on the query and value branches. The scoring command evaluates every next byte in the validation set and generates a short sample. This tiny model is useful for testing training mechanics. Expect fragmented text.

A new run needs an empty output directory. For your own UTF-8 corpus, supply `--text train.txt --validation heldout.txt`. Use a separate validation file and pass it again for resumed training. To score that file, use `mini_gpt.score_adapter runs/nf4 --text heldout.txt`. For a different checkpoint of the same architecture, pass `--base` with a Hemera JSON checkpoint, a dense SafeTensors file or a packed decoder. Custom FP32 LoRA runs need the original base at resume and scoring time.

Use `--targets q k v out gate up down` to tune every block projection. Choose any nonempty subset. Each update adds `(dropout(x) @ A.T @ B.T) * (alpha / rank)` to the frozen projection. A starts random and B starts at zero. The default rank is 4, alpha is 8 and adapter dropout is zero. Rank must fit the smallest selected projection. The base decoder keeps its own training dropout.

## Files in a run

| File | Purpose |
| --- | --- |
| `base.safetensors` | Standalone frozen decoder for INT8, INT4 or NF4. Includes FP32 norms and tied embedding. |
| `adapter.safetensors` | A and B matrices, target names, scaling, dropout, layout and frozen-base fingerprint. |
| `recipe.json`, `tokens.bin`, `trainer.safetensors` | Training settings, token cache, adapter weights, optimizer state, random state and data cursor for exact continuation. |
| `metrics.json` | Latest invocation’s validation losses, throughput, update count, cumulative steps and storage. |
| `merged.safetensors` | Optional standalone FP32 weights. Reload into a stock decoder with the same configuration. |

Use `--resume` with the existing directory and an **additional** step count. Saved training options are reused. The adapter file alone is sufficient to apply an update to a matching base. The trainer snapshot is needed to continue with the same optimizer and dropout state. A mismatch in the base tensor payload, model configuration, adapter recipe or training cache stops restoration.

## Python API

```python
from pathlib import Path
import hemera as hm

run = Path("runs/nf4")
base = hm.nn.QuantizedLM.load(run / "base.safetensors")
model = hm.nn.AdapterLM.load_adapter(base, run / "adapter.safetensors").eval()
print(model.storage_report())
ids = hm.ByteTokenizer.encode("The model ")
print(hm.ByteTokenizer.decode(model.generate(ids, 24, temperature=0.8, seed=7)))
```

A new adapter can start from a standard `CausalLM` or an already packed decoder. The latter path avoids materializing dense projection weights.

```python
import hemera as hm
from mini_gpt.finetune import read_base
from mini_gpt.model import DEMO

base = read_base(DEMO)
model = hm.nn.AdapterLM(base, format="nf4", rank=4, alpha=8, targets=("q", "v"))
opt = hm.optim.AdamW(model.parameters(), lr=0.003)
x = hm.tensor([[65, 66, 67]], dtype=hm.int32)
y = hm.tensor([[66, 67, 68]], dtype=hm.int32)
opt.zero_grad()
print(model.loss(x, y).backward_and_item())
opt.step()
model.save_adapter("example.safetensors")
dense = model.eval().merge()
```

For ordinary LoRA omit `format`. When starting from a dense base, the model takes an independent snapshot. Release the original model if it is no longer needed. The trainable parameter iterator and adapter state dictionary contain only A and B. Use `save_adapter` to keep the base identity and recipe alongside them. The trainer also records these in its snapshot. Merging folds the update into the **dequantized** weights at evaluation time and returns a new dense decoder. It does not recover lost quantization precision.

## Packed weights and individual layers

```python
import hemera as hm

layer = hm.nn.Linear(65, 8)
w = hm.quantize(layer.weight, "int4", block_size=32)
print(w.shape, w.nbytes, len(w.codes), len(w.scales))
w.save("projection.safetensors")
packed = hm.nn.QuantizedLinear(hm.QuantizedWeight.load("projection.safetensors"), layer.bias)
tuned = hm.nn.LoRALinear(packed, rank=2, alpha=4)
x = hm.randn(2, 3, 65, requires_grad=True)
tuned(x).square().mean().backward()
print(x.grad.shape)
```

Use `w.linear(x)` for a bias-free projection, `w.dequantize()` for a dense copy or `hm.nn.QuantizedLM(base, "nf4").save(path)` for an entire frozen decoder. The input’s final axis must equal the weight’s input width. Leading dimensions are preserved. Training the adapter propagates through the packed base into earlier layers. The projection decodes one row of scratch at a time in both directions.

The native example runs with `.tools/blood/blood run hemera.adapter_demo.main --release` from a configured source checkout. It uses `hemera.quantize`, `Tape.quantized_linear`, `Tape.lora`, backward and SGD, then folds a rank-one update into a copy. A separate optional test, `TORCH_PYTHON=/path/to/torch/python python3.15 -m tests.adapter_parity`, checks weight reconstruction, outputs and three gradients. PyTorch is only used as an independent test oracle.

## Measured mini-GPT results

Reference CPU, Apple Silicon, Python 3.15.3. Each format used seeds 7, 17 and 27, AdamW at 0.003, 40 updates of four 24-byte windows and the same validation set of 7,042 target bytes. Loss is mean negative log likelihood in nats per byte, lower is better. Final loss is the mean of the three runs.

| Frozen projections | Base bytes | Base + adapters | Initial loss | Final loss |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 107,136 | 110,720 | 2.9431 | 2.9304 |
| INT8 | 53,888 | 57,472 | 2.9430 | 2.9304 |
| INT4 | 44,672 | 48,256 | 2.9491 | 2.9321 |
| NF4 | 44,672 | 48,256 | 2.9433 | 2.9313 |

The four-bit models used 56.4% fewer model payload bytes than FP32 LoRA. The NF4 adapter was 4,552 bytes on disk including headers. Two 20-step runs with a resume produced the same base, adapter, optimizer snapshot and merged weights byte for byte as 40 uninterrupted updates with seed 7. The results describe this small test and do not establish a general accuracy or speed advantage.

## Format and limits

* Each row starts a new block sequence. A final short block is valid. Each block stores an FP32 absolute maximum. All-zero blocks decode to zero. INT8 and INT4 use symmetric ranges of −127 to 127 and −7 to 7, stored with offsets of 127 and 7. NF4 chooses the nearest of the 16 [normalized levels](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/functional.py). Hemera uses its own SafeTensors schema.
* Four-bit weights pack the even logical index in the low nibble, across row boundaries. Only the last byte can have an unused high nibble. A matrix with R rows, C columns and block size B uses R × ceil(C/B) scales plus R × C bytes for INT8 or ceil(R × C / 2) bytes for INT4 and NF4.
* These are weight-only CPU projections. The packed kernel uses FP32 arithmetic, without double quantization or paged optimizers. Select reference, parallel or Apple Accelerate for the surrounding graph. MoE, untied heads and block replay are outside this decoder path.
* Storage reports include codes, scales, frozen FP32 tensors and trainable parameters. They exclude gradients, optimizer slots, activations, headers, transient packed graph copies and native scratch. The full-model memory planner is for stock decoders. The existing limit of 16,777,216 elements per dense tensor or logical weight applies.
