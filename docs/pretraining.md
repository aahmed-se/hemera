# Indexed language model training

Use the 0.35 development checkout and rebuild with `make inplace`. The CPU workflow uses Python 3.15+ and Blood 0.0.22. A new run writes its plan, learned tokenizer, token cache, trainer snapshot and model weights under the selected directory.

Add `--compile` to enable [graph compilation and kernel fusion](compiler.md) on this invocation. A resumed job can use either execution path.

Use [training profiles](fabric.md) to inspect per-rank timelines and communication. The network launcher supports TCP and Linux rdma-core with explicit ranks.

Start two [distributed workers](distributed.md) with `--world-size 2 --shard-optimizer`. Each worker reads its own part of the cache. Distributed snapshots live under `trainer/`. Single-worker runs write `trainer.safetensors`.

Choose [mixed precision and online attention](precision.md) with `--precision bfloat16 --attention online`. FP16 training uses automatic loss scaling. Resume restores these settings from the run.

Try `--preset moe` for a [sparse decoder with two of four experts per token](moe.md). Add `--expert-devices cpu cpu` to run [expert parallelism](experts.md) with two local streams. The MoE preset supports training snapshots and resume. Activation replay with `--checkpoint-blocks` requires a dense decoder.

For [hybrid Muon](muon.md), add `--optimizer muon` to a new run. Set the hidden matrix peak with `--muon-lr` and the AdamW peak with `--lr`. The trainer scales both together. Resume reads the optimizer and rates from the saved run. The default is AdamW.

Run with `--plan-only` for a [memory report](planning.md) before creating a run. Supply `--memory-mib 1024 --reserve-mib 256` to reject estimates above 768 MiB on a dry run, new run or resume. Adjust both numbers for your machine.

```sh
python3 -m mini_gpt.pretrain --out runs/first --steps 20 --accumulate 2 --pack --workers 2 --backend parallel
python3 -m mini_gpt.pretrain --out runs/first --resume --steps 10 --backend parallel
python3 -m mini_gpt.score_stream runs/first --backend parallel
```

For a larger decoder, add `--preset 10m --checkpoint-blocks` to a new run. The preset uses context 512, width 320, hidden width 832, eight query heads and four key/value heads. It selects enough layers for at least 10 million parameters using the learned vocabulary. `--vocab-size` is an upper bound from 256 to 8192. The starter learns from up to 64 KiB of training text. Learning thousands of BPE merges with the small reference trainer can take time.

Use `--text corpus.txt` or `--arrow data.arrow --column text` for another corpus. Source files are read on the first run. Resume reuses the token cache and checksums. `--steps` counts additional optimizer updates, `--save-every` sets the update interval for durable snapshots and `--total-steps` controls the learning-rate schedule. You can change loader worker count on resume. Keep the backend and machine the same for bitwise reproduction.

## Build and read a token cache

```python
import hemera as hm

tokenizer = hm.BPETokenizer.train(["calm waves\n", "strong waves\n"], vocab_size=260)
hm.prepare_tokens("waves.hmt", ["calm waves\n", "strong waves\n"], tokenizer=tokenizer, workers=2)
data = hm.TokenDataset("waves.hmt", context_length=8, batch_size=2,
                       workers=2, shuffle=True, seed=13)
```

The cache stores little-endian int32 IDs and a uint64 end offset per document. A header identifies the format, vocabulary size, token and document counts, and a SHA-256 digest of the payload. Opening verifies the digest by default. For trusted, immutable files, `verify=False` skips the payload scan. A digest detects changes and corruption. Keep mapped files unchanged until their last tensor view is released.

- The default isolates documents, skips those shorter than two IDs, and pads targets with `-100`. Every valid pair is used once per epoch before any requested tail drop.
- `pack=True` concatenates documents, including transitions between them. Attention spans these boundaries. Optionally append an in-vocabulary `eos_id` during preparation. Complete sequential packed batches borrow overlapping read-only views. Shuffled or padded batches gather the requested rows.
- `workers=0` runs inline. Positive counts bound outstanding jobs to twice the worker count. Workers process documents or batches concurrently and deliver them in order. Preparation holds the document index and a bounded set of documents in memory.
- `iter_from(epoch, batch)` skips directly to a local batch. A seeded affine permutation shuffles window positions in constant space. This produces a reproducible stride through the corpus, with less randomness than a full array shuffle. Set `rank`, `world_size` and `drop_last=True` for equal update counts across shards. The trainer itself runs on one worker and does not synchronize gradients.

## Train and resume

```python
cfg = hm.nn.DecoderConfig(vocab_size=tokenizer.vocab_size, context_length=8)
model = hm.nn.CausalLM(cfg, checkpoint_blocks=True)
optimizer = hm.optim.AdamW(model.parameters(), lr=0.001)
plan = hm.LRSchedule(peak=0.001, total_steps=500, warmup_steps=10, minimum=0.0001)
trainer = hm.Trainer(model, optimizer, data, schedule=plan, accumulation_steps=2)
with hm.backend("parallel"):
    losses = trainer.train(3)
    trainer.save("trainer.safetensors")
    trainer.load("trainer.safetensors")
    more = trainer.train(2)
```

Each update weights microbatch losses by their valid target counts. A partial group is flushed at the epoch boundary. Gradients are clipped once per update, with a default norm limit of 1. Set `max_grad_norm=None` to disable clipping. The warmup starts at peak divided by warmup steps. After warmup choose `decay="cosine"`, `"linear"` or `"constant"`. Decay stops at the minimum. With no warmup the first update uses the peak.

Trainer snapshots use Safetensors with binary optimizer slots and JSON metadata for the cursor, optimizer configuration, schedule, data identity and Hemera RNG state. Construct a trainer with matching options and call `load`. The standalone `model.safetensors` contains only weights. The earlier JSON checkpoint API still works for epoch-based training. For a raw `StreamingDataset`, resume replays the source to the saved batch. Supply a stable `source_id` for custom document factories and return the same documents in the same order on each pass.

## CPU and memory controls

Use `hm.backend("parallel")` to distribute large matrix products across Blood's OS thread pool. The parallel path targets a two-dimensional right operand, at least 16 rows, columns divisible by eight and at least 1,048,576 multiply-accumulate operations per matrix. Smaller or irregular products keep the reference path. In Blood, use `provide { std.tasks.PoolTasks, hemera.Parallel }`.

`checkpoint_blocks=True` discards internal activations after each decoder block, then replays that block with its original dropout seeds during backward. This requires the built-in tied dense CPU decoder without a key padding mask. FP32, FP16 and BF16 projection inputs are supported. Right-padded ignored targets work normally. Native callers can pass `checkpoint_blocks` to `BoundLM.forward`. Recomputing activations costs time and may have little effect on peak process memory when other allocations dominate.

A per-thread pool retains at most one idle packed gradient array of up to 64 MiB. Inspect `workspace_allocated_bytes` and `workspace_reused_bytes` in `hm.profile_storage()`. Release the current thread's idle buffer with `hm.clear_workspace()`. Leaf gradients and returned tensors are independent of this scratch space.
