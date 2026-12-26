# Pipeline training in Hemera 0.60

See [combined parallel training](parallel-training.md) for global token weighting, pipeline stages with tensor shards and multi-process restart in the indexed trainer.

Use one local stream per stage and several microbatches per optimizer update. The caller chooses the schedule. Start with sequential sharding, measure both schedules at the same effective batch size and check the memory cost before switching.

## Try the starter

Use Python 3.15+ with the matching development wheel or run `make inplace` in the checkout. The following commands need only the CPU. Repeat a CPU selector to simulate separate ranks. For mixed hardware try `--devices cpu webgpu` with the optional WebGPU backend. To plan two NVIDIA devices offline, replace the two CPU selectors in the first command with `nvidia:0 nvidia:1`.

```sh
python3.15 -m mini_gpt.train_resident --devices cpu cpu --layers 4 --accumulation 4 --pipeline --plan-only

python3.15 -m mini_gpt.train_resident --devices cpu cpu --layers 4 --accumulation 4 --pipeline \
  --steps 2 --checkpoint-blocks --loss-chunk-size 16 --checkpoint-dir runs/window --profile runs/timeline

python3.15 -m mini_gpt.train_resident --devices cpu cpu cpu --layers 4 --accumulation 4 \
  --steps 1 --checkpoint-blocks --loss-chunk-size 16 --checkpoint-dir runs/window --resume
```

The second command runs two pipelined updates. The third resumes on three sequential stages. Preserve the accumulation count, seed, corpus and training recipe. The schedule and stage count can change at an optimizer boundary. Training checkpoints contain the completed update and optimizer state. A partially processed window must be replayed.

## Python API

```python
import hemera as hm

hm.manual_seed(52)
cfg = hm.nn.DecoderConfig(width=32, hidden=64, heads=4, kv_heads=2,
                          layers=4, context_length=16, dropout=0.0)
plan = hm.plan_shards(cfg, 2, batch_size=1, sequence_length=4, pipeline_microbatches=4)
print(plan["pipeline"])

with hm.Stream("cpu") as a, hm.Stream("cpu") as b:
    model = hm.ShardedLM(cfg, [a, b], checkpoint_blocks=True, loss_chunk_size=2)
    opt = hm.optim.AdamW(model.parameters(), lr=0.003)
    batches = []
    for i in range(4):
        x = hm.tensor([[1, 2, 3, 4 + i]], dtype=hm.int32)
        y = hm.tensor([[2, 3, 4 + i, -100 if i == 0 else 5]], dtype=hm.int32)
        batches.append((model.input_stream.tokens(x), model.output_stream.tokens(y)))
    opt.zero_grad()
    window = model.pipeline_backward(batches)
    opt.step()
    print(window.loss.cpu().item(), window.summary())
```

`pipeline_backward` accepts pairs of stream tokens with matching `[batch, time]` shapes. Microbatches may have different shapes. Each needs at least one unmasked label. The objective weights each microbatch by its valid token count divided by the total valid count. The result contains a detached scalar on the output stream. Gradients have already accumulated. Call the optimizer once per window.

Use the model and its streams exclusively during the call. One worker per physical stage runs in the caller's precision and profiler context. Each keeps private gradients until all workers finish. A failure wakes waiting workers and leaves previous gradients in place. Recreate a stream after a backend failure. Supply a resident-compatible dense model, a config or a tied LoRA or QLoRA adapter. The CLI requires at least two microbatches with `--pipeline`. A single-microbatch API call is valid for testing.

## How overlap works

After warmup, the schedule alternates one forward and one backward (1F1B) per stage. Later stages start the backward pass earlier. Each worker submits asynchronous downloads into host memory. The receiver waits for its own activation or gradient and uploads it to its stream. The tied output projection and its gradient run on stage zero. This returns the projection gradient to the last block and combines both uses of the shared embedding exactly once.

For M microbatches and P stages, stage r retains at most `min(M, P - r + tied)` forward graphs, using zero-based ranks and `tied = 1` for a shared embedding. All token pairs stay live for the window. A larger accumulation count does not increase that graph bound once the stages are full. The planner estimates boundary traffic and persistent storage. Live memory also depends on activations, replay, queues and temporary buffers. Individual layers must still fit on one stage.

Open `runs/timeline/report.html` to see each stage on its own row. Hover for microbatch IDs. Overlap is the share of window time with at least two host workers inside a stage operation. It includes command submission and backpressure and excludes waiting for incoming payloads. It cannot establish GPU kernel concurrency. This implementation runs in one process on one host with [configurable boundary storage](activation-storage.md) and FP32 copies by default. It has no direct GPU peer transports or dependency on CUDA or NCCL.

## Paired comparison

```sh
python3.15 -m mini_gpt.benchmark_pipeline --devices cpu cpu --repeats 3
```

The benchmark alternates the order of sequential and pipelined runs. Each starts from the same seed, warms up for one update and times two updates of four microbatches. Validation and weight hashing happen after timing. Use `--untied` to give the last stage a separate output projection. Compare schedules within the same model.

Local measurements used one Apple M1 Pro, four layers, width 48, hidden width 128 and 64 tokens per sequence. Each timed run processed 1,024 tokens. Rates and overlap are medians of three trials. The peak is the largest logical stream payload, excluding pool and driver allocations.

| Stages and head | Sequential tokens/s | Pipeline tokens/s | Median ratio | Host overlap | Peak MB, sequential → pipeline |
|---|---:|---:|---:|---:|---:|
| Two CPU streams, tied | 779 | 395 | 0.51× | 28.0% | 4.32 → 6.27 |
| CPU then WebGPU, tied | 289 | 243 | 0.84× | 24.7% | 4.32 → 6.27 |
| CPU then WebGPU, untied | 554 | 735 | 1.33× | 47.2% | 4.18 → 5.16 |

Within each configuration the final parameter hashes matched across all six runs. These short trials had high timing variance. The untied result alone does not establish a reliable speedup. The two-GPU and NVIDIA paths need hardware validation. Keep sequential training as the default until a paired run on your workload shows a repeatable gain.
