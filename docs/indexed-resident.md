# Indexed resident training in Hemera 0.60

See [combined parallel training](parallel-training.md) for global token weighting, pipeline stages with tensor shards and multi-process restart in the indexed trainer.

See [tensor-parallel training](tensor-training.md) to split individual weights within a layer on local streams.

Use Python 3.15+ with the development wheel or run `make inplace` in the repository. The starter includes the train and validation splits. The examples run offline with the Blood CPU engine.

[Compact activation storage](activation-storage.md) enables FP16 or BF16 checkpoint buffers and transfers independently of matrix input precision.

## Train, resume and verify

```sh
python3.15 -m mini_gpt.train_indexed --out runs/indexed --steps 4 --accumulation 3 --warmup 2 --total-steps 20
python3.15 -m mini_gpt.train_indexed --out runs/indexed --resume --steps 2 --devices cpu cpu --pipeline --window-size 2 --export
python3.15 -m mini_gpt.verify_indexed runs/indexed
```

Each step is one AdamW update. The run directory contains the recipe, BPE tokenizer, two indexed token caches, per-update metrics and an atomic checkpoint directory with two alternating banks. The export contains FP32 model weights. The verifier reloads them on a single CPU stream and hashes the first validation batch's logits. Exact probe verification applies to CPU exports.

Use `--text` and `--validation` with separate UTF-8 files to train on your own text. Each line is one document. The BPE tokenizer learns from the first 65,536 training bytes. The default packed layout can cross document boundaries. Use `--no-pack` to keep documents separate. Padding labels are ignored and the loss weights each microbatch by its valid targets. The effective batch is at most batch size times accumulation times sequence length.

Resume uses the saved training settings. Supply the original input files if you used custom paths. Hemera checks the corpus, token caches, tokenizer fingerprint, decoder, schedule and cursor. Change the stage count, device layout or pipeline schedule at a saved update. Keep the same optimizer recipe, accumulation, precision, corpus and seed. Copy the complete run directory when moving machines. The next invocation truncates any log rows newer than the latest committed checkpoint and replays their data. The token-order hash covers inputs and labels, including padding.

## Choose a schedule

```sh
python3.15 -m mini_gpt.tune_resident --devices cpu cpu --indexed-run runs/indexed --live-budget-bytes 8388608
```

The tuner reads a configuration and samples from the caches. It creates fresh models, never opens the optimizer checkpoint, leaves the data cursor untouched and restores the caller's Hemera RNG. It currently tests FP32 AdamW with a fixed learning rate. For a standalone byte workload omit `--indexed-run` and set `--layers`, `--length`, `--batch-size` and `--accumulation`.

The tuner measures sequential and bounded pipeline schedules with equal inputs. By default it considers moving one layer across each boundary. Use `--split 1 3 --split 3 1` to supply alternatives for four layers. For three microbatches, compare `--windows 2 3`. Set `--repeats` to five or more. Each trial warms up once. Order alternates between repetitions. The tuner discards schedules that exceed the live buffer budget or change a parameter or AdamW moment byte. Moving a layer between unlike devices can lead to small rounding differences and rejection.

A different schedule must win at least 80% of paired trials with a median speedup of at least 1.05×, then repeat both checks on held-out inputs. Read `chosen` and `reason` in the JSON. Apply the recommended layer counts with `--layer-counts` and, if selected, `--pipeline --window-size N`. A null choice means no valid sequential reference was available. Tuning is opt-in. Background load, model dimensions and device drivers affect the outcome.

The live byte limit applies independently to each stream. It excludes driver allocations, pooled buffers and host staging. Leave extra capacity for them. Stage timing fields separate command submission, queue backpressure, computation, transfers, explicit device synchronization, waiting for a neighbor and waiting for a payload. These host intervals can overlap. The timed profile in `mini_gpt.train_resident --profile` shows them for the last update. Use device tools to establish actual kernel concurrency.

## Reproduce the 10M baseline

```sh
python3.15 -m mini_gpt.train_indexed --out runs/10m --preset 10m --length 16 --eval-batches 24 --save-every 200 --eval-every 100 --steps 400
python3.15 -m mini_gpt.train_indexed --out runs/10m --resume --save-every 200 --eval-every 100 --steps 600 --export
python3.15 -m mini_gpt.verify_indexed runs/10m
```

This recipe uses nine Transformer blocks, width 320, hidden width 832, eight query heads, four KV heads, tied embeddings and a 320-entry vocabulary. With the bundled data it has 10,061,760 trainable parameters. The resident path disables dropout. It uses one sequence per update, seed 55, FP32, AdamW with betas 0.9 and 0.95, 40 warmup updates, a cosine schedule from 0.00035 to 0.000035 and a global gradient norm limit of 1.0.

The corpus comes from Hemera's own Apache-2.0 documentation in `mini_gpt/train.txt` and `mini_gpt/validation.txt`. The run plan records both SHA-256 fingerprints. Validation always measures the same first 24 batches, 384 targets. The short context and small sample make this a training and recovery check. They cannot establish language quality or long-context performance.

## Native Python training loop

```python
from pathlib import Path
import hemera as hm
from mini_gpt.train_indexed import read

root = Path("runs/indexed")
plan = read(root / "plan.json")
cfg = hm.nn.DecoderConfig(**plan["config"])
s = plan["settings"]
data = hm.TokenDataset(root / "train.hmt", context_length=cfg.context_length,
                       batch_size=s["batch_size"], shuffle=True, pack=s["pack"], seed=s["seed"])
with hm.Stream("cpu") as a, hm.Stream("cpu") as b:
    model = hm.ShardedLM(cfg, [a, b])
    opt = hm.optim.AdamW(model.parameters(), lr=s["lr"], betas=(0.9, 0.95))
    trainer = hm.ResidentTrainer(model, opt, data, schedule=hm.LRSchedule(**plan["schedule"]),
                                 tokenizer_sha256=plan["tokenizer_sha256"], recipe=plan,
                                 accumulation_steps=s["accumulation"], pipeline=True, window_size=2)
    trainer.load(root / "checkpoint")
    print(trainer.update())
    trainer.save(root / "api-checkpoint")
```

The trainer checks for nonfinite loss and gradients across all stages before updating. An invalid attempt clears gradients and preserves the weights, optimizer state, random state and cursor. By default it raises `FloatingPointError`. Use `--retries 1` or `update(max_retries=1)` for one retry on the same input. A reproducible overflow still requires changing the training setup. The CPU path uses Blood's fused AdamW update. Accelerator norm checks download scalar reductions. The trainer requires a dense or adapter resident decoder with AdamW, and it operates in one process.
