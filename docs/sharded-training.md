# Sharded training in Hemera 0.60

See [tensor-parallel training](tensor-training.md) to split individual weights within a layer on local streams.

Split a dense decoder or a LoRA or QLoRA model across local devices. Each stage owns a consecutive group of decoder blocks. Its trainable weights, gradients and optimizer slots live on the same stream. Each weight has a single owner. This can help when an entire model no longer fits on one GPU.

By default the stages run sequentially in one Python process. With two or more microbatches per update, enable [pipeline training](pipeline.md) to overlap work across stages. At each boundary Hemera copies the hidden state through host memory using [FP32, FP16 or BF16 storage](activation-storage.md). During backward it sends the matching gradient in the opposite direction. Neither schedule uses peer-to-peer GPU copies, NCCL, RDMA or CUDA. The data-parallel trainer in `mini_gpt.pretrain` still replicates model weights on each worker.

## Plan before allocating devices

Use Python 3.15+ and the matching development wheel or run `make inplace` in the checkout. This command computes a layout without opening the listed GPUs or allocating a dense model.

```sh
python3.15 -m mini_gpt.train_resident --devices nvidia:0 nvidia:1 --plan-only \
  --layers 12 --width 768 --hidden 2048 --length 512
```

The default byte vocabulary has 256 entries. With the default batch size of two, this plan assigns six layers to each stage. The estimates are 626,159,616 and 623,001,600 bytes for model buffers, gradients and AdamW moments. One microbatch moves 12,582,912 bytes across boundaries, counting each payload once. These are shape-based estimates. The planner cannot confirm that a GPU is present or that a model will fit. Allow extra space for activations, temporary optimizer buffers, pooled allocations and driver workspace. Adapter planning loads the base on the host.

Each rank receives at least one block. The planner assigns remaining blocks to the stage with the smallest estimated training payload. The embedding lives on rank 0. Tied decoders send the final hidden state back to rank 0 for normalization and output projection. An untied head and its norm live on the last rank. Use `--layer-counts 2 4` to override placement for a six-layer model. Counts must be positive, cover every layer and match the number of ranks.

## Train and change the layout

```sh
python3.15 -m mini_gpt.train_resident --devices cpu cpu --layers 4 --steps 2 \
  --checkpoint-blocks --loss-chunk-size 16 --checkpoint-dir runs/shards --profile runs/shard-profile

python3.15 -m mini_gpt.train_resident --devices cpu cpu cpu --layers 4 --steps 2 \
  --checkpoint-blocks --loss-chunk-size 16 --checkpoint-dir runs/shards --resume

python3.15 -m mini_gpt.train_resident --device cpu --layers 4 --steps 1 \
  --checkpoint-blocks --loss-chunk-size 16 --checkpoint-dir runs/shards --resume \
  --export runs/dense.safetensors
```

The first command starts two CPU simulation ranks. The next two resume the same model on three streams and then one. Use `--devices cpu webgpu` or `--devices cpu metal` for a mixed setup. For two physical GPUs try `--devices webgpu:0 webgpu:1` or `--devices nvidia:0 nvidia:1` on a supported Vulkan system. WebGPU requires `wgpu>=0.33,<0.34` and compatible drivers. Duplicate GPU selectors and aliases are rejected at runtime. CPU ranks may repeat.

For the bundled pretrained model, use the adapter command below. Only the low-rank matrices and their optimizer slots are saved. Resume with the same frozen base, target projections and quantization settings.

```sh
python3.15 -m mini_gpt.train_resident --devices cpu cpu --adapter nf4 --steps 2 \
  --checkpoint-blocks --loss-chunk-size 16 --checkpoint-dir runs/tune-shards \
  --export runs/adapter.safetensors
```

## Python API

```python
import hemera as hm

hm.manual_seed(51)
cfg = hm.nn.DecoderConfig(width=32, hidden=64, heads=4, kv_heads=2,
                          layers=4, context_length=24, dropout=0.0)
print(hm.plan_shards(cfg, 2, batch_size=1, sequence_length=4))
with hm.Stream("cpu") as a, hm.Stream("cpu") as b:
    model = hm.ShardedLM(cfg, [a, b], checkpoint_blocks=True, loss_chunk_size=2)
    opt = hm.optim.AdamW(model.parameters(), lr=0.003)
    ids = model.input_stream.tokens(hm.tensor([[1, 2, 3, 4]], dtype=hm.int32))
    labels = model.output_stream.tokens(hm.tensor([[2, 3, 4, 5]], dtype=hm.int32))
    opt.zero_grad()
    loss = model.loss(ids, labels)
    loss.backward()
    opt.step()
    model.synchronize()
    print(loss.cpu().item(), model.shard_report(opt))
    hm.save_sharded_checkpoint("runs/api-shards", model, opt, epoch=1)

with hm.Stream("cpu") as stream:
    model_one = hm.ResidentLM(hm.nn.CausalLM(cfg), stream)
    opt_one = hm.optim.AdamW(model_one.parameters())
    assert hm.load_sharded_checkpoint("runs/api-shards", model_one, opt_one) == 1
```

Passing a config constructs the dense decoder one module at a time in initialization order. Passing an existing `CausalLM` or `AdapterLM` snapshots its weights to the owning streams. Release the source when it is no longer needed. Use `eval()` to disable dropout on the adapter. AdamW works on both paths. Dense models can also use `hm.optim.MuonWithAdamW.for_decoder(model)`. Streams are caller-owned. Upload IDs on `input_stream` and labels on `output_stream`, including for untied models.

## Checkpoints and profiling

- `--checkpoint-dir` writes one SafeTensors file per owning stream and an `index.json` manifest. Saving copies one stage at a time to host memory. Two alternating banks keep the previous snapshot usable if a write fails. Reserve disk space for both. Copy the whole directory when moving a run.
- Restores verify the mapped shard checksums, names, shapes, metadata, adapter identity and optimizer layout before replacing live state. Parameters and slots follow the new owners by name. Allow temporary capacity for replacement buffers on restore. Keep the training recipe and corpus fixed. The stage counts and device choices can change.
- Existing JSON checkpoints work through `--checkpoint`. A monolithic JSON checkpoint or a complete dense `--export` can materialize the entire model on the host. The directory format is independent of the process-based data-parallel trainer's snapshots.
- Open `runs/shard-profile/report.html` for stage ranges, live high-water marks and transfers. The layer ranges use an exclusive end. The top-level peak is the largest per-stream peak. Training downloads include activation and gradient staging. Uploads include the same payloads plus input IDs and labels. Setup, validation and checkpoint I/O have separate counters.

## Local measurements

One Apple M1 Pro, six layers, width 64, hidden width 160, four query heads, two KV heads, batch size two, 96 tokens per sequence, block replay and 48-token loss chunks. Each run used the same initialization, data and three AdamW updates. Values are logical stream bytes, excluding pooled buffers and driver workspace.

| Placement | Largest stage with weights, gradients and moments | Largest stream peak | Stage payload over three updates |
|---|---:|---:|---:|
| One WebGPU stream | 4,404,224 B | 8,516,880 B | 0 B |
| CPU then WebGPU | 2,333,696 B | 6,528,272 B | 589,824 B |
| WebGPU then CPU | 2,333,696 B | 6,429,968 B | 589,824 B |
| Three CPU streams | 1,643,520 B | 5,788,944 B | 884,736 B |

The CPU–WebGPU split reduced the largest stage's persistent training payload by 47.0% versus one stream. The mixed run and single WebGPU run both ended at 5.013148 loss on the same validation batch. The mixed configuration tested one physical GPU and the CPU. Two-GPU throughput and scaling remain unverified.

This layer-wise API partitions whole layers, with 2 to 64 ranks and at least one block per rank. Individual tensors still have a 16,777,216-element limit. Large embeddings or a single oversized block may still exceed a device's memory. Use chunked loss for large logits. Sparse experts, active dropout and multi-host execution are outside this path.
