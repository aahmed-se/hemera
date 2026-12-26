# Combined parallel training in Hemera 0.60

A data replica is one process with a complete copy of the decoder and AdamW state. Each replica can divide its layers between local pipeline stages. Each stage can divide its attention heads, feed-forward projections and vocabulary rows between tensor ranks. This lets a replica train a decoder that cannot fit on one stream.

Use Python 3.15+ with the 0.60 development wheel, or run `make inplace PYTHON=python3.15` in the source checkout. The example uses the bundled train and validation files.

## One machine

Start two CPU processes. Each process owns four streams, with two tensor ranks on each of two stages. The first two streams own block zero, the next two own block one. The tied vocabulary table lives on the first stage. The window caps the number of saved microbatches per stage at two.

```sh
python3.15 -m mini_gpt.train_indexed --out runs/combined --replicas 2 \
  --devices cpu cpu cpu cpu --tensor-parallel --pipeline --layer-counts 1 1 \
  --window-size 2 --accumulation 5 --attention online --activation-dtype bfloat16 \
  --length 24 --no-pack --loss-chunk-size 11 --eval-batches 4 --total-steps 30 \
  --warmup 4 --steps 5 --save-every 5 --eval-every 5 --export
python3.15 -m mini_gpt.verify_indexed runs/combined
```

For the next five updates, keep the same placement and compare saved weights with an uninterrupted run.

```sh
python3.15 -m mini_gpt.train_indexed --out runs/combined --resume --replicas 2 \
  --devices cpu cpu cpu cpu --pipeline --layer-counts 1 1 --window-size 2 \
  --loss-chunk-size 11 --steps 5 --eval-every 5 --save-every 5 --export
python3.15 -m mini_gpt.verify_indexed runs/combined
```

To resume on a smaller machine, use the following command instead of the second training command. The saved plan remembers the two tensor ranks. Both layers now belong to a single stage in a single process.

```sh
python3.15 -m mini_gpt.train_indexed --out runs/combined --resume --devices cpu cpu \
  --steps 5 --loss-chunk-size 11 --export
```

| Option | Meaning |
|---|---|
| `--replicas` | Number of processes contributing to each update. Local launch with multiple replicas uses CPU streams. |
| `--devices` | Ordered streams for one replica. With tensor splitting and two stages, four devices give two tensor ranks per stage. |
| `--tensor-parallel` | Split each matrix among local ranks. Each rank needs at least one KV group, hidden channel and vocabulary row. |
| `--layer-counts` | Number of complete decoder blocks per stage. Counts must be positive and cover all layers. Omit for a single tensor group. |
| `--pipeline` | Overlap forward and backward passes across stages. Supply layer counts when also using tensor parallelism. |
| `--accumulation` | Global number of microbatches per optimizer update. Use at least one per replica, or two per replica with the pipeline. New multi-process runs default to this minimum. |
| `--retries` | Retry a rejected numerical attempt on the same samples. Compact activation storage and lower matrix precision fall back to FP32. |

## How an update works

1. Each process opens the same unpartitioned indexed data. All processes read the global window for an identical sample-order digest. Only the owning replica uploads and trains each microbatch. Assignment is round-robin, starting at replica zero for each update.
2. Each replica forms a local mean over its valid next-token targets. Padding with label `-100` has zero weight. A five-microbatch window on two replicas assigns batches 0, 2 and 4 to the first process and 1 and 3 to the second.
3. Workers agree on the step, order digest, retry number and finite status. If any worker overflows, all discard their gradients and retry together or raise. Counts and losses are exchanged before reducing gradients.
4. The coordinator combines corresponding gradient shards using the number of valid targets on each replica. For 72 and 13 targets the weights are 72/85 and 13/85. The Blood CPU reducer accumulates in FP64 and returns FP32 values. Every replica clips the synchronized gradient across its local shards, then takes one AdamW step. Progress advances after all replicas finish.
5. Replica zero runs validation, writes the log and exports the model. During collective saves, all replicas compare the model and AdamW checksums. The coordinator writes each stream's weights and moments to the inactive checkpoint bank and atomically replaces the manifest. Keep the full directory, including the plan, token caches, tokenizer and metrics.

Gradient payload per update is twice the FP32 model bytes times the number of non-coordinator processes. This counts gradient data sent in both directions. Handshakes, metadata, local stage transfers and the initial broadcast are additional. Hemera groups small tensors and transfers up to 65,536 FP32 values per wire chunk. A larger parameter is staged individually in host memory. Every replica retains all optimizer slots for its local model. The coordinator's bandwidth can limit throughput.

## Python API

Call this worker with `hm.distributed.run` from a guarded main entry point. Pass a matching dense `DecoderConfig`, a prepared token file and the tokenizer's SHA-256 digest. Use the same arguments on every process.

```python
from contextlib import ExitStack
import hemera as hm

def worker(group, cfg, path, tokenizer_sha256, directory):
    with ExitStack() as stack:
        streams = [stack.enter_context(hm.Stream("cpu")) for _ in range(4)]
        model = hm.TensorParallelLM(cfg, streams, layer_counts=[1, 1])
        data = hm.TokenDataset(path, batch_size=1, context_length=cfg.context_length)
        trainer = hm.ResidentTrainer(
            model, hm.optim.AdamW(model.parameters()), data, group=group,
            schedule=hm.LRSchedule(0.001, 30, 4), accumulation_steps=5,
            pipeline=True, window_size=2, tokenizer_sha256=tokenizer_sha256,
        )
        row = trainer.update(max_retries=1)
        trainer.save(directory)
        return row
```

The group broadcasts the coordinator's initial weights. Supply identical model, optimizer, dataset and schedule settings. Corresponding parameters must use matching backend types. A replica can also use `ResidentLM` on one stream or `ShardedLM` for whole-layer placement. This trainer supports dense decoders with zero dropout and AdamW. The caller owns the streams and group. All replicas must enter update, save and load in the same order.

## TCP and recovery

For two independently launched processes, start the following command in two terminals with `RANK=0` in the first and `RANK=1` in the second. The loopback address keeps this example on one computer.

```sh
python3.15 -m mini_gpt.train_indexed --out runs/tcp --replicas 2 --rank "$RANK" \
  --transport tcp --master-addr 127.0.0.1 --master-port 29660 --job-id 600 \
  --timeout 120 --devices cpu cpu cpu cpu --pipeline --layer-counts 1 1 \
  --tensor-parallel --accumulation 5 --steps 3 --export
```

For separate machines, use a reachable numeric IPv4 address for the coordinator, a shared run directory with atomic replacement and identical corpus files. Select the local devices on each worker. Use distinct physical accelerators when measuring scaling. Connections require a trusted network. The job ID detects accidental mismatches. Authentication and encryption are external. The optional Linux `--transport rdma` path uses system verbs libraries supporting rsockets. There is no automatic transport fallback, NCCL or direct GPU networking.

Set the timeout above the longest expected pause, including initial cache preparation, validation and checkpoint I/O. A timeout, disconnect or mismatched collective ends the job. Discard every process's in-memory state and restart all processes with `--resume` from the last published manifest. The trainer trims any log rows beyond that step. A changed replica count must still fit the saved accumulation window. Keep the tensor rank count per stage fixed. The new layout can change floating-point reduction order and BF16 boundary rounding, so compare sample digests and numerical error when repartitioning.

## Reference checks

On an Apple M1 Pro, the two-process run used two stages with two CPU tensor ranks each, 28,832 parameters, BF16 activation storage and five microbatches per update. After ten updates, the model had trained on 1,046 valid targets. Validation loss on 91 held-out targets moved from 5.786227 to 5.771571. This short run checks execution and replay.

| Placement after step 5 | Sample order through step 10 | Largest absolute weight difference from uninterrupted TCP |
|---|---|---:|
| Two local processes, two stages, two ranks per stage | Exact | 0 |
| One process, one stage, two ranks | Exact | 0.00002812 or less |
| Three TCP processes, one stage, two ranks each | Exact | 0.00002812 or less |

The same-layout restart reproduced all ten losses and gradient norms, four checkpoint shards and the dense export exactly. The two-process gradient payload was 230,656 bytes per update. Three processes exchanged 461,312 bytes. Separate checks ran two processes sharing one physical Apple GPU using Metal and then WebGPU. The TCP jobs used loopback. Physical multi-GPU scaling, separate hosts, NVIDIA and hardware RDMA still need validation.

## Check gradient traffic

Run `python3.15 -m mini_gpt.benchmark_parallel_training` from the checkout or extracted starter. The benchmark uses three local CPU processes and an untied 796,336-parameter decoder. The widest parameter shard contains 65,552 FP32 values, crossing the 65,536-value transfer boundary. Seven microbatches contribute 4, 7 and 12 targets across the replicas. The program compares the result to one process using the same stages and tensor splits.

The profiler recorded 12,741,474 bytes sent and the same number received during gradient exchange. This includes 98 bytes of control messages, leaving 12,741,376 bytes of gradient data. Compared with the single-process update, the maximum absolute error was below 0.00000004 for clipped gradients, updated weights and each AdamW moment.

A separate TCP failure check terminated one worker after update 6 was logged. The last published checkpoint still indicated step 5. A fresh group reproduced update 6 and completed all ten updates. The final export and all four checkpoint shards matched uninterrupted training byte for byte.
