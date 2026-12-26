# Muon in Hemera 0.22

Use hybrid Muon to reduce optimizer state when training a decoder. AdamW remains the default and ran faster in the mini-GPT comparison below.

## Try the starter

Use the matching Python 3.15+ wheel or run `make inplace` in the source checkout. Use a fresh output directory for each new training run.

```sh
python3.15 -m mini_gpt.pretrain --optimizer muon --plan-only --preset 10m
python3.15 -m mini_gpt.pretrain --optimizer muon --muon-lr 0.02 --steps 20 --out runs/muon --pack
python3.15 -m mini_gpt.pretrain --resume --steps 10 --out runs/muon
python3.15 -m mini_gpt.resident --optimizer muon --device cpu --steps 12
```

The indexed trainer saves the optimizer choice, both groups’ tensors and their learning-rate ratio. Resume restores those values, the data cursor, random state and schedule. Omit optimizer flags on resume. Older plans without an optimizer field use AdamW.

The resident example fits a single text window and keeps its weights and optimizer state on one stream. Try `--device metal` on macOS or `--device webgpu` with the WebGPU extra. Only the two final loss readings leave the stream. The indexed trainer runs on the host and supports checkpointing.

## Choose the groups

```python
import hemera as hm
from mini_gpt.model import CONFIG, TRAIN, new_model

model = new_model()
opt = hm.optim.MuonWithAdamW.for_decoder(model, lr=0.003, muon_lr=0.02)
data = hm.ByteCorpus(TRAIN, context_length=CONFIG.context_length, batch_size=4)
schedule = hm.LRSchedule(0.003, total_steps=100, warmup_steps=5, minimum=0.0003)
for step in range(100):
    opt.lr = schedule(step)
    opt.zero_grad()
    x, y = data.batch(step)
    loss = model.loss(x, y).backward_and_item()
    hm.optim.clip_grad_norm_(opt.params, 1.0)
    opt.step()
print(loss, hm.plan(model, optimizer=opt).optimizer_bytes)
```

Each decoder block sends seven matrices to Muon. These are the query, key, value and output projections plus the gate, up and down projections. AdamW handles the input embedding, all normalization gains and the output head. Tied weights appear once. The shared `opt.lr` controls AdamW and scales Muon proportionally. Both groups see the same global gradient clipping step.

For a custom network, pass two nonempty, disjoint groups to `hm.optim.MuonWithAdamW(matrices, other, lr=0.003, muon_lr=0.02)`. Both groups must be on the host or on the same stream. Choose `hm.optim.Muon(matrices, lr=0.02)` for matrix updates alone. Muon accepts FP32 gradient-tracked leaf matrices. A missing gradient skips the update, including weight decay. A zero gradient still updates momentum and applies decay.

## What runs

The [Muon algorithm](https://github.com/KellerJordan/Muon) transforms a momentum update with a short Newton–Schulz iteration. Hemera uses momentum 0.95, Nesterov lookahead, a Frobenius norm floor of 1e-7, five iterations and decoupled weight decay of 0.01. The Gram matrix uses the smaller dimension. For a matrix of shape `(m, n)`, `adjust_lr_fn="original"` multiplies the update rate by `sqrt(max(1, m/n))`. Setting `adjust_lr_fn="match_rms_adamw"` uses `0.2 * sqrt(max(m, n))`. Decay uses the unadjusted rate. Hybrid AdamW uses betas of 0.9 and 0.95.

On the host, the Blood kernel uses the selected reference, parallel or Accelerate matrix products. On a stream, Metal builds an MPSGraph for the iteration. CPU and WebGPU streams use their existing matrix products. WebGPU currently uses one workgroup per matrix to normalize the direction, which can limit large-matrix performance.

For native Blood on CPU, allocate one zero-filled velocity buffer per matrix and call `hemera.muon(mut weight, grad, mut velocity, rows, cols, lr)` inside a `provide { hemera.Reference }` block. Pass `hemera.MuonConfig` as the final argument to customize the update. On Metal, initialize `hemera.MetalMuon.init(weight)` once and call `opt.step(mut weight, grad, lr)` each update. Run `blood run hemera.muon_demo.main --release` on a compatible Mac for a complete example.

## Paired CPU comparison

Run `python3.15 -m mini_gpt.compare_optimizers --json` to collect all six runs. Omit `--json` for the medians. These results used the reference Blood CPU backend on Apple Silicon, Python 3.15.3 and the bundled 26,784-parameter byte decoder.

| Optimizer | Held-out loss in nats/byte ↓ | Training tokens/s ↑ | FP32 optimizer buffers |
|---|---:|---:|---:|
| AdamW | 3.3900 | 42,873 | 214,272 bytes |
| Muon with AdamW | 3.3800 | 30,962 | 140,544 bytes |

Medians cover seeds 7, 13 and 23. Each pair used the same initialization, dropout seed and training batches. Each arm ran 100 updates of four 24-byte windows, for 9,600 targets. Both arms used five warmup steps, cosine decay to 10% of peak and a global gradient norm limit of 1. Peak rates were 0.003 for AdamW and 0.02 for Muon. The timed loop includes forward, backward, clipping and optimizer updates. It excludes batch preparation and validation. Each run scored all 7,042 next-byte targets in the held-out file exactly once, resetting context every 24 positions.

Hybrid Muon reduced persistent optimizer tensor storage by 34.4%. It also needs temporary matrix products, so peak memory savings depend on the shapes. The small validation advantage appeared in all three pairs. This short run cannot establish which optimizer will converge faster at larger scales. Throughput varied across runs.

## Numerical checks

In the checkout, set `TORCH_PYTHON` to a Python interpreter with PyTorch and run `python3.15 -m tests.muon_parity`. PyTorch is only a test dependency. For each execution path the test performs 48 updates on tall, wide and square matrices, with both learning-rate rules and both Nesterov settings.

The maximum absolute weight difference from an independent FP32 PyTorch calculation was 1.19e-7 across reference, parallel, Accelerate, CPU stream, Metal and WebGPU. Hemera keeps the iteration in FP32. The [PyTorch implementation](https://github.com/pytorch/pytorch/blob/main/torch/optim/_muon.py) converts the direction to BF16. The maximum absolute difference against the built-in `torch.optim.Muon` in PyTorch 2.16.0 was 0.00146 on the same cases. These measurements used macOS on Apple Silicon. NVIDIA hardware has yet to be tested.
