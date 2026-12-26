# Resident LoRA and QLoRA in Hemera 0.57

Fine-tune the bundled Mini-GPT on a single CPU, WebGPU or Metal stream. The base is frozen. For each selected projection, Hemera adds a low-rank update scaled by `alpha / rank` and trains only the two matrices A and B. The activations, their gradients and the AdamW moments stay on the stream.

Use Python 3.15+ and the matching Blood ABI 20 wheel. In a source checkout, run `make inplace` first. CPU needs no extra package. Native Metal uses the system frameworks on a compatible Mac. For WebGPU install `wgpu>=0.33,<0.34` and a supported driver. No CUDA runtime is required.

## Train, resume and export

From the checkout or extracted starter, run the following commands. You can change `cpu` to `webgpu` or `metal`.

```sh
python3.15 -m mini_gpt.train_resident --device cpu --adapter nf4 --steps 4 \
  --checkpoint runs/tune.json --profile runs/tune-profile
python3.15 -m mini_gpt.train_resident --device cpu --adapter nf4 --steps 4 \
  --checkpoint runs/tune.json --resume --export runs/adapter.safetensors
```

The default base is the bundled trained byte decoder. Use `--base` for a compatible JSON checkpoint, dense SafeTensors weights or a Hemera packed decoder. The starter expects the bundled architecture. You can shorten windows with `--length`. Supply your own UTF-8 corpus with `--text train.txt --validation heldout.txt`.

- Choose `--adapter float32` for ordinary LoRA or `nf4`, `int4` or `int8` for weight-only quantization. The default block size is 64 on dense input. An existing packed base supplies its own layout and must match the requested format.
- By default `--targets q v --rank 4 --alpha 8` selects query and value projections in both layers. Choose any nonempty subset of `q k v out gate up down`. Use `--accumulation` for multiple microbatches per update.
- Repeat the recipe and supply the same base to resume. Each invocation adds `--steps` optimizer updates. JSON stores the adapter weights, optimizer state, RNG state, step and recipe. Hemera checks the base fingerprint, model configuration, input digests and training settings before resuming.
- The SafeTensors export contains A and B plus metadata. Keep the exact base separately. The export alone cannot restart AdamW. The profile in `runs/tune-profile/report.html` shows model payloads and transfers during updates. Profiling introduces a synchronization at each step.

## Load for evaluation

```python
import hemera as hm
from mini_gpt.model import DEMO, read_base

model = hm.nn.AdapterLM.load_adapter(read_base(DEMO), "runs/adapter.safetensors").eval()
ids = hm.tensor([[65, 66, 67]], dtype=hm.int32)
with hm.no_grad():
    logits = model(ids)
    merged = model.merge()
    print(logits.shape, merged(ids).shape)
```

Merging creates a new dense FP32 model from the decoded weights plus the learned update. It preserves the underlying quantization error. For a custom base, replace `DEMO` with the corresponding `pathlib.Path`.

## Use the stream API

```python
import hemera as hm
from mini_gpt.model import DEMO, read_base

source = hm.nn.AdapterLM(read_base(DEMO), format="nf4", rank=4, alpha=8, targets=("q", "v"))
with hm.Stream("cpu", webgpu_batch_size=16) as stream:
    net = hm.ResidentLM(source.eval(), stream)
    del source
    opt = hm.optim.AdamW(net.parameters(), lr=0.003)
    x = stream.tokens(hm.tensor([[65, 66, 67]], dtype=hm.int32))
    y = stream.tokens(hm.tensor([[66, 67, 68]], dtype=hm.int32))
    opt.zero_grad()
    loss = net.loss(x, y)
    loss.backward()
    opt.step()
    print(net.storage_report(), loss.cpu().item())
    net.save_adapter("example.safetensors")
```

Calling `eval()` disables dropout and leaves gradients enabled. The resident model takes an independent snapshot. The first forward pass for a batch shape initializes attention maps. The starter does that during its initial validation pass. Changing the shape rebuilds those maps. With a fixed shape, each new batch uploads two INT32 arrays. Reading a loss, exporting and saving checkpoints cause explicit downloads.

For a single projection use `w = stream.packed(hm.quantize(matrix, "nf4"))` and `w.linear(x)`. A matrix shaped `[out, in]` accepts a stream FP32 activation shaped `[..., in]`. Its backward pass computes the activation gradient only. The output preserves the leading dimensions. The frozen codes and block scales stay on that stream.

## Measurements on one Apple M1 Pro

Each WebGPU run used the same bundled checkpoint, two 24-byte windows per step, seed 7, FP32 arithmetic and eight AdamW steps. The loss columns refer to one fixed 48-token probe. These small changes do not establish a quality ranking.

| Frozen projections | Frozen base bytes | Adapter bytes | Initial loss | Final loss |
|---|---:|---:|---:|---:|
| FP32 | 107,136 | 3,584 | 3.18969 | 3.18853 |
| INT8 | 53,888 | 3,584 | 3.18896 | 3.18799 |
| INT4 | 44,672 | 3,584 | 3.17674 | 3.17519 |
| NF4 | 44,672 | 3,584 | 3.19393 | 3.19521 |

NF4 reduced the persistent frozen payload by 58.3%. This includes 33,408 bytes of FP32 embeddings and normalization gains and 11,264 bytes of packed projections with scales. The 896 trainable parameters need 3,584 bytes. Their FP32 gradients and two AdamW moment buffers add 10,752 bytes. The storage report covers model buffers including code alignment. Peak GPU memory also depends on activations, scratch space, pooled buffers and driver allocations.

The eight NF4 updates uploaded 3,072 bytes and downloaded zero tensor bytes. Reading two validation losses downloaded 8 bytes. Saving both the training checkpoint and the adapter downloaded 14,336 bytes. Two four-step runs with a checkpoint restart produced a byte-identical adapter on the same WebGPU setup. Transfer counters measure logical stream payloads and exclude dispatch metadata.

## Limits

Use a standard tied decoder with tiled attention, dropout disabled and no MoE. Both [activation checkpointing and chunked loss](activation-checkpointing.md) are available on the resident model. The starter uses AdamW for adapters. Packed products decode into FP32 even under autocast. WebGPU decodes 16 × 16 tiles on demand. The Blood CPU path decodes a row at a time. Native Metal keeps packed buffers and can allocate temporary decoded matrices inside MPSGraph. Each logical weight or tensor is limited to 16,777,216 elements. Use [layer-wise sharding](sharded-training.md) to place frozen projections and their adapters together across local devices. Hemera uses its own adapter format. Double quantization and paged optimizers remain unsupported.
