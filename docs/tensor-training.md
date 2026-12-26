# Tensor-parallel training in Hemera 0.60

See [combined parallel training](parallel-training.md) for global token weighting, pipeline stages with tensor shards and multi-process restart in the indexed trainer.

Use `TensorParallelLM` when a vocabulary table or projection cannot fit as a single tensor. Every stream owns a slice of each matrix, its gradients and its optimizer slots. Each replica uses local streams and stages communication through host memory. It needs Python 3.15+ with the ABI 22 wheel, or a source build from `make inplace PYTHON=python3.15`.

## Quick start

Train on the included byte corpus using two CPU streams. Each stream simulates a rank. Replace the second `cpu` with `metal` or `webgpu` to pair the CPU with a supported GPU.

```sh
python3.15 -m mini_gpt.train_resident --devices cpu cpu --tensor-parallel --plan-only
python3.15 -m mini_gpt.train_resident --devices cpu cpu --tensor-parallel --steps 2 --checkpoint-dir runs/tp
python3.15 -m mini_gpt.train_resident --devices cpu cpu --tensor-parallel --steps 1 --checkpoint-dir runs/tp --resume
```

Use the indexed trainer to learn a BPE vocabulary, save the sample cursor and export a standard dense SafeTensors model.

```sh
python3.15 -m mini_gpt.train_indexed --out runs/indexed-tp --devices cpu cpu --tensor-parallel --attention online --activation-dtype bfloat16 --steps 3 --export
python3.15 -m mini_gpt.train_indexed --out runs/indexed-tp --devices cpu cpu --resume --steps 1 --export
python3.15 -m mini_gpt.verify_indexed runs/indexed-tp
```

Indexed resume remembers the split. Supply the same number of tensor ranks per stage. The CPU verifier reconstructs the same partition from the exported dense weights to match the reduction order. Under `--export`, every logical weight must fit the ordinary tensor limit. For larger weights use the sharded checkpoint directory.

## Python API

```python
import hemera as hm

cfg = hm.nn.DecoderConfig(vocab_size=257, width=32, heads=4, kv_heads=2,
                          hidden=65, context_length=8, layers=1, attention="online")
plan = hm.plan_tensor_parallel(cfg, 2, sequence_length=4, loss_chunk_size=2)
print(plan["max_rank_bytes"])

with hm.Stream("cpu") as a, hm.Stream("cpu") as b:
    net = hm.TensorParallelLM(cfg, [a, b], loss_chunk_size=2)
    opt = hm.optim.AdamW(net.parameters(), lr=0.001)
    x = net.input_stream.tokens(hm.tensor([[0, 1, 128, 256]], dtype=hm.int32))
    y = net.output_stream.tokens(hm.tensor([[1, 128, 256, -100]], dtype=hm.int32))
    opt.zero_grad()
    loss = net.loss(x, y)
    loss.backward()
    hm.optim.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    print(loss.cpu().item(), net.shard_report(opt))
    hm.save_sharded_checkpoint("runs/tp-python", net, opt, epoch=1)
```

- Pass a `DecoderConfig` to initialize the shards directly in the same random order as a dense decoder. Pass an existing stock `CausalLM` to split its weights. Both routes require zero dropout and a dense feed-forward network.
- Each rank owns at least one whole KV group, one feed-forward channel and one vocabulary row. Their counts may be uneven. The rank count ranges from 2 to the smallest of 64, the KV head count, hidden width and vocabulary size. A single KV head currently cannot span multiple ranks.
- Use `net.loss(ids, targets)` for training. Use `net.logits_shards(ids)` for the separate ranks' vocabulary intervals, or `net(ids)` for a differentiable full-logit gather when it fits. Full logits use explicit host staging.
- `net.state_dict()` preserves shard names and shapes. `net.dense_state_dict()` and `net.dense_state_dict(gradients=True)` explicitly gather small models for comparison. Sharded checkpoints preserve each owner's optimizer slots. Load with `hm.load_sharded_checkpoint` and the same number of ranks.
- AdamW and SGD operate independently on parameter slices. Muon needs a whole matrix for its orthogonalization. The decoder helper rejects this split. Pass `layer_counts` to group consecutive streams into pipeline stages with equal tensor degrees. The planner below describes one tensor group. Changing the tensor degree of an existing optimizer remains future work.

## What crosses streams

| Operation | Placement and reduction |
|---|---|
| Vocabulary input | Split rows by token ID. Each rank masks out nonlocal IDs, gathers its local rows and returns partial activations. |
| Attention | Split Q, K and V by KV group. Each group keeps all its query heads. The matching input columns of the output projection produce contributions to the residual stream. |
| Feed-forward | Split gate and up projections by output rows and down projection by matching input columns. SwiGLU runs locally. |
| Normalization | Rank zero owns RMSNorm weights and the residual. Each branch broadcasts the normalized input and sums output contributions in rank order. Reverse mode sends gradients along the corresponding edges. |
| Output | Split vocabulary rows. Tied output shards reference the original embedding parameters, so both uses accumulate into one gradient and one pair of AdamW moments. |

For each token, each rank returns its maximum score, exponential sum relative to that maximum and the target score if it owns the target. The host rescales each sum by the exponential of the local maximum minus the global maximum. Adding these values gives the global denominator. Backward recomputes each local logit tile with the saved maximum and inverse denominator. Only the owner subtracts one at the target ID. Label `-100` contributes zero, including in a wholly ignored chunk. The final mean counts valid targets over the entire microbatch.

The planner counts FP32 model bytes, gradients and two AdamW moment buffers per parameter. Its transfer estimate covers one forward and backward microbatch with ID uploads, routing, host statistics, activation transfers and optional block replay. Measurements exclude checkpoint writes, validation and explicit gathers. Peak live stream payload also includes scratch and queued leases. Reusable pools, Python objects, driver allocations and native workspace can increase physical memory usage.

## Reproduce the checks

```sh
python3.15 -m mini_gpt.benchmark_tensor_parallel --devices cpu cpu --oversized
python3.15 -m mini_gpt.benchmark_tensor_parallel --devices cpu cpu cpu
python3.15 -m mini_gpt.benchmark_tensor_parallel --devices cpu webgpu
python3.15 -m mini_gpt.benchmark_tensor_parallel --devices cpu metal
```

The comparisons used the same two-layer FP32 decoder, width 24, six query heads, three KV heads, hidden width 47 and vocabulary 37. Each run used grouped online attention, activation replay in the partitioned model, ignored labels and three-token loss chunks. The reference was a dense CPU resident decoder. Each number is the largest absolute difference over the tied and untied cases on an Apple M1 Pro.

| Ranks | Logits | Loss | Gradient | Weights after AdamW |
|---|---:|---:|---:|---:|
| Two CPU | 1.08e-6 | 4.77e-7 | 4.89e-6 | 1.06e-6 |
| Three CPU | 1.02e-6 | 4.77e-7 | 5.25e-6 | 1.79e-6 |
| CPU + WebGPU | 2.51e-6 | 0 | 7.72e-6 | 3.45e-6 |
| CPU + Metal | 1.56e-6 | 4.77e-7 | 5.49e-6 | 2.82e-6 |

The oversized check initialized a 17,171,456-parameter decoder directly on two CPU ranks. Its tied 65,537 × 256 table contained 16,777,472 values. The physical limit is 16,777,216. The largest stream slot held 8,388,864 values. The planned and measured persistent payloads agreed at 137,375,744 and 137,367,552 bytes. After one AdamW update the loss on the same eight targets changed from 11.0971 to 9.7527.

A separate 28,832-parameter indexed run trained for 20 steps on 960 targets with BF16 block storage. A restart at step 10 matched every recorded loss, gradient norm and sample-order digest. Both checkpoint shards and the dense export were byte-identical. These short checks establish numerical behavior and capacity. They cannot establish convergence or a speed advantage. Metal and WebGPU used the same physical Mac GPU in separate runs. Multi-GPU and NVIDIA execution remain unverified.
