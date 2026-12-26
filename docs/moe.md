# Mixture of Experts in Hemera 0.60

The mini-MoE decoder routes each token to two of four SwiGLU experts in each block. Its total weight count is 47% larger than the dense mini-GPT while its active weight count per token is within 1%. Dense mini-GPT still trains faster on the reference CPU in this experiment.

## Train and resume

Use the matching Python 3.15+ wheel or run `make inplace` in the source checkout. Version 0.60 uses native ABI 22.

```sh
python3.15 -m mini_gpt.pretrain --preset moe --plan-only --optimizer muon
python3.15 -m mini_gpt.pretrain --preset moe --optimizer muon --steps 20 --pack --out runs/moe
python3.15 -m mini_gpt.pretrain --resume --steps 10 --out runs/moe
python3.15 -m mini_gpt.score_stream runs/moe
```

The preset uses four routed experts, top-2 selection, hidden width 32 per expert and no shared experts. Override these on a new run with `--experts`, `--top-k`, `--expert-hidden` and `--shared-experts`. Use `--balance-loss` and `--router-z-loss` for the auxiliary weights. AdamW is the default. With `--optimizer muon`, expert and attention matrices use Muon. Routers, normalization gains, embeddings and the output projection use AdamW.

The training command prints assignment counts for the first batch using the final weights. The tokenizer, indexed data, model, optimizer groups, RNG, schedule and cursor support update-boundary resume. Dense checkpoints keep their existing format. Block activation replay via `--checkpoint-blocks` remains dense-only.

## Use the decoder

```python
import hemera as hm

cfg = hm.nn.DecoderConfig(
    width=32, hidden=32, layers=2, heads=4, kv_heads=2,
    context_length=24,
    moe=hm.nn.MoEConfig(experts=4, top_k=2, shared_experts=1,
                        balance_loss=0.01, router_z_loss=0.001),
)
hm.manual_seed(7)
model = hm.nn.CausalLM(cfg)
opt = hm.optim.MuonWithAdamW.for_decoder(model)
ids = hm.tensor([[1, 2, 3, 4]], dtype=hm.int32)
targets = hm.tensor([[2, 3, 4, -100]], dtype=hm.int32)
opt.zero_grad()
loss = model.loss(ids, targets).backward_and_item()
hm.optim.clip_grad_norm_(opt.params, 1.0)
opt.step()

model.eval()
with hm.no_grad():
    logits, layers = model.forward_with_routing(ids, targets=targets)
    for layer in layers:
        print(layer.counts.tolist(), layer.utilization())
    print(model.loss(ids, targets).item())
```

Each block sends every token to its selected experts. The router uses lower expert IDs to break ties. With multiple selections, gates are a softmax over selected logits. Top-1 keeps the selected probability from the full softmax so the main loss can train the router. Each shared expert runs on every token and adds its output directly. There is no capacity cutoff. An empty group runs no product and gets a zero weight gradient. An optimizer can still apply decay or existing momentum to that weight.

`forward_with_routing` returns a tuple of layer diagnostics. The `indices` and `weights` tensors have shape `[batch * time, top_k]`. Counts include only valid positions, and utilization is the fraction of valid assignments per expert. The discrete indices and counts have no derivative. The selected probabilities, router projection, shared and routed weights and inputs all participate in backpropagation.

In training mode, `model.loss` adds the mean auxiliary loss across layers to cross entropy. The load balance term is the number of experts times the dot product of their assignment fractions and their mean full-softmax probabilities. The z-loss is the mean squared log-sum-exp of router logits. The two coefficients default to 0.01 and 0.001. Padding mask entries of one and ignored targets of -100 are excluded from diagnostics and router losses. Use -100 to exclude targets from cross entropy. Evaluation reports cross entropy alone.

For standalone layers, call `output, route = layer.forward_with_routing(x)` on `hm.nn.MoE(width, hidden, config)`. Add `route.auxiliary_loss` to the training objective explicitly. The layer also accepts `valid=` with ones for included tokens and zeros for excluded tokens.

## Grouped products

```python
import hemera as hm

x = hm.randn(6, 8, requires_grad=True)
weights = [hm.randn(8, 4, requires_grad=True) for _ in range(3)]
y = hm.nn.grouped_matmul(x, weights, [2, 0, 4])
y.square().mean().backward()
```

The six input rows stay in order. The first two use matrix 0 and the last four use matrix 2. Supply `transpose_right=True` for linear-layer weights stored as `[out, in]`. Row counts must cover the input exactly. The backward pass accumulates repeated weight references.

The Blood kernel packs rows once per routing decision, performs the three grouped projections and restores token order. CPU evaluation uses exact row spans. Metal and WebGPU batch groups of similar sizes, padding within powers-of-two ranges and trimming the results. The batched operands stay below Hemera’s tensor element limit. With [mixed precision](precision.md), expert projections round their inputs to FP16 or BF16. The router, output buffers and gradients use FP32. The GPU paths use the host-managed tape with transfers for matrix products. For [expert parallelism](experts.md), use a CPU router and assign each routed expert to one local device. Fully device-resident routing remains future work.

In Blood, use `Tape.grouped_linear` with consecutive row counts, or `Tape.moe` for a complete layer. Supply `[tokens, width]` activations, `[experts, width]` router weights and a gate, up and down weight triple per expert. `MoEResult` contains the output, IDs, gates, counts, balance, z-loss and weighted auxiliary loss. Run `blood run hemera.moe_demo.main --release` in the checkout. Native `Tape.tiled()` selects the CPU path.

## Measurements

On Apple Silicon with Python 3.15.3, the following medians came from three runs per architecture using seeds 7, 13 and 23. Each run trained on the same 100 batches of 4 × 24 byte targets per seed, with AdamW, clipping at 1, five warmup updates and cosine learning-rate decay from 0.003 to 0.0003. The model initializations differ because the architectures differ. Validation scored all 7,042 held-out next bytes. Training throughput excludes data preparation and validation.

| Reference CPU | Total weights | Active per token | Tokens/s | Validation nats/byte |
|---|---:|---:|---:|---:|
| Dense | 26,784 | 26,784 | 57,035 | 3.3902 |
| Top-2 of 4 | 39,328 | 27,040 | 25,451 | 3.3861 |

The loss difference is small and one seed favored the dense decoder. The sparse decoder uses a general tape, while the dense decoder has a fused CPU path. These short runs do not establish a quality advantage.

The separate product benchmark compares a single grouped projection with eight ordinary projections using pre-split inputs. Each timing covers a forward pass, reduction and backward pass. Both paths reuse their Python graph. The test uses 186 total rows, 32 input features and 64 output features. It alternates order, warms up twice and takes the median of 25 repetitions.

| Backend | Separate, ms | Grouped, ms | Speedup |
|---|---:|---:|---:|
| Blood reference | 0.322 | 0.295 | 1.09× |
| Blood parallel | 0.312 | 0.292 | 1.07× |
| Accelerate | 0.186 | 0.164 | 1.13× |
| Metal | 26.464 | 3.914 | 6.76× |
| WebGPU | 45.162 | 6.372 | 7.09× |

These ratios apply to the measured grouped operations. The GPU measurements include host transfers. No NVIDIA device was tested.

```sh
python3.15 -m mini_gpt.compare_moe --json
python3.15 -m mini_gpt.compare_moe --products --backend reference
python3.15 -m mini_gpt.compare_moe --products --backend metal
```

In the source checkout, `python3.15 -m unittest tests.test_moe` checks dense equivalence, finite differences, edge cases and exact resume. Set `TORCH_PYTHON` to an interpreter with PyTorch and run `python3.15 -m tests.moe_parity` for an independent dense comparison. The largest absolute difference across five backends and 345 comparisons was 5.22e-7 using PyTorch 2.16.0.
