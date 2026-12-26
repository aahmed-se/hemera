# Distributed training with Hemera 0.60

See [combined parallel training](parallel-training.md) for global token weighting, pipeline stages with tensor shards and multi-process restart in the indexed trainer.

Run the indexed mini-GPT trainer with a process per device. Each worker, also called a rank, keeps a copy of the model and computes gradients on a different subset of tokens. The optional sharded optimizer assigns each parameter's state to one rank. It works with the regular host trainer, including its CPU, Metal and WebGPU matrix backends.

To split routed experts across local devices in one process, see [expert parallelism](experts.md). The two modes use different checkpoint layouts.

For single-host [layer-wise model parallelism](sharded-training.md), use `mini_gpt.train_resident --devices`. It splits the weights, gradients and optimizer state across streams. The data-parallel trainer here retains a model replica on each worker. Each trainer has its own checkpoint format.

## Run the starter

Use Python 3.15+ and the matching development wheel. From a source checkout, run `make inplace` first. These commands use the bundled text.

```sh
python3.15 -m mini_gpt.pretrain --devices cpu cpu --shard-optimizer --precision float16 --pack --steps 20 --out runs/pair
python3.15 -m mini_gpt.pretrain --resume --out runs/pair --steps 10
python3.15 -m mini_gpt.score_stream runs/pair
python3.15 -m mini_gpt.compare_distributed
```

- `--world-size 2` starts two local reference CPU workers by default. With `--backend nvidia:0`, it selects consecutive NVIDIA Vulkan adapters. Explicit selectors such as `--devices cpu metal` or `--devices nvidia:0 nvidia:1` set each rank separately. Ensure GPU selectors represent distinct physical devices when measuring scaling.
- `--batch-size` and `--workers` apply per rank. With two ranks, batch size two and accumulation three, one full update covers twelve sequences. A short final batch still trains on every available target.
- `--shard-optimizer` partitions FP32 optimizer state. The default replicates it. The CLI supports AdamW and hybrid Muon with AdamW. `--checkpoint-blocks` requires every rank to use the tied dense CPU path.
- `--timeout` sets the socket timeout in seconds. Each worker must enter collectives in the same order. Keep training settings and rank count fixed across restarts.
- CPU support is built in. The WebGPU path needs the optional `wgpu` package and a compatible driver. Native Metal uses the default Apple GPU.

Estimate memory on other hardware without using those devices or writing a run directory.

```sh
python3.15 -m mini_gpt.pretrain --plan-only --preset 10m --devices nvidia:0 nvidia:1 --shard-optimizer --optimizer muon
```

The report includes per-rank optimizer slots and a communication workspace allowance. Host budgets are per worker. On a shared machine, account for the sum of concurrent processes plus the runtime and checkpoint overhead. The actual training command checks local availability.

## Python API

Save this example as a Python module beside the `mini_gpt` directory. The launcher uses spawned processes, so keep the worker at module scope and guard the main entry point.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import hemera as hm

def worker(group, root, devices):
    with hm.backend(devices[group.rank]):
        hm.manual_seed(7 + group.rank)
        cfg = hm.nn.DecoderConfig(context_length=24, width=32, hidden=64,
                                  heads=4, kv_heads=2, layers=2)
        model = hm.nn.CausalLM(cfg)
        data = hm.TokenDataset(root / "train.hmt", batch_size=2, context_length=24,
                               rank=group.rank, world_size=group.world_size,
                               pack=True, shuffle=True, seed=13)
        optimizer = hm.optim.AdamW(model.parameters(), lr=0.001)
        trainer = hm.Trainer(model, optimizer, data, group=group, shard_optimizer=True,
                             accumulation_steps=2, precision=hm.bfloat16)
        losses = trainer.train(3)
        trainer.save(root / "state")
        trainer.load(root / "state")
        return group.transport, trainer.tokens, losses, trainer.shards.state_bytes_by_rank

if __name__ == "__main__":
    devices = ["cpu", "cpu"]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        hm.prepare_tokens(root / "train.hmt", [Path("mini_gpt/train.txt").read_text(encoding="utf-8")])
        print(hm.distributed.run(worker, root, devices, world_size=len(devices)))
```

The trainer broadcasts rank zero's starting weights. Use distinct per-rank model seeds for independent dropout and a shared dataset seed for disjoint windows. Both `TokenDataset` and replayable `StreamingDataset` accept `rank` and `world_size`. The dataset topology must agree with the process group. Use `hm.distributed.plan(config, devices=["cpu", "cpu"], shard_optimizer=True)` to estimate each rank before constructing a model.

## What crosses the wire

1. Each rank accumulates local mean gradients weighted by valid next-token targets. Padding contributes zero weight.
2. Ranks exchange counts and finite checks. If any scaled FP16 gradient overflows, every rank reduces its scale, restores its own dropout state and retries the same microbatches. No optimizer or data cursor advances on that failed attempt.
3. Rank zero combines FP32 gradient buckets of up to 65,536 values per rank using FP64 arithmetic in Blood. It sends the global mean gradients back. A missing gradient on one rank contributes zero if another rank used the parameter. Globally unused parameters retain no gradient.
4. All ranks unscale when needed and clip the same global gradient. In sharded mode only the owner updates each parameter. Rank zero relays the updated weights to the other copies. Each owner keeps its local optimizer slots. Parameters and gradients remain replicated.

For custom host loops, first call `group.broadcast_parameters(model)`. Construct `hm.distributed.ShardedOptimizer(model, optimizer, group)` once around a fresh SGD, Adam, AdamW, Muon or hybrid optimizer. After backward call `group.average_gradients(model, weight=valid_targets, allow_unused=True)`, clip the synchronized gradients and call the wrapper's `step()`. Use the trainer for coordinated loss scaling and resume. Whole-parameter assignments preserve Muon matrices, so one very large embedding can cause an uneven partition. Sharding saves state memory and adds a weight exchange.

## Transport and hardware

The included launcher uses local socket pairs. On this Mac the transport was Unix domain sockets. `group.transport` reports the kind of socket. The trainer stages gradients in host memory even when GPU backends execute the matrix operations.

For processes already running on separate machines, construct `hm.distributed.ProcessGroup(rank, world_size, streams, timeout=120)` from trusted, connected byte streams. Rank zero takes a list of connections ordered by peer rank. Each peer supplies one connection to rank zero. The group owns and closes these streams. Configure authentication, encryption and rendezvous outside Hemera. Workers must use the same byte order. A shared checkpoint directory is required for collective saves and loads.

Externally launched processes can also use [the network launcher](fabric.md) with `--transport tcp` or `--transport rdma`. RDMA uses optional system rdma-core libraries over a compatible InfiniBand or RoCE route. The Linux arm64 test used software RoCE. Run with `--profile profiles/pair` to inspect transport bytes, collective timings and step duration by rank.

A direct GPU-to-NIC path would also require gradients in device memory, exportable allocations, memory registration and synchronization. [Vulkan external memory](https://docs.vulkan.org/guide/latest/extensions/external.html) and [DMA-BUF registration in libibverbs](https://manpages.ubuntu.com/manpages/noble/man3/ibv_reg_mr.3.html) are interfaces to investigate on the target machine. The current WebGPU path does not expose that integration. Hardware support must be verified end to end.

[NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html) use CUDA streams. An optional NCCL backend would require a CUDA-compatible execution path, compatible GPU buffers and communicator management. For [GPUDirect RDMA](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html), verify GPU and NIC support, PCIe topology, drivers and DMA-BUF or `nvidia-peermem` registration. An NCCL backend alone would not establish that the hardware uses direct transfers. No NCCL or CUDA library ships in these wheels.

## Checkpoint layout

Distributed `trainer.save(directory)` and `trainer.load(directory)` are collective. The CLI uses `trainer/` under the output directory. Each rank saves local optimizer slots, RNG, precision, loss scale and cursor in Safetensors. Rank zero also stores the model. A small `index.json` records checksums and selects one of two alternating sets of files. The new index is published atomically after all writes complete. Every rank verifies its own part and waits for the others before installing state. Resume requires the original topology, dataset, optimizer partition and schedule.

The standalone `model.safetensors` remains available for scoring. Single-process trainer snapshots keep their existing file format. A socket or worker failure ends the job. Restart the group from the last published checkpoint.

## Reference CPU measurements

The local benchmark used macOS arm64, Python 3.15.3 and 26,784 parameters. It timed three rounds of 50 AdamW updates after three warmups. Every update covered four 24-byte sequences in total. The experiment disabled dropout and excluded process startup, cache preparation and checkpoints. The optimizer column counts actual FP32 moment arrays.

| Mode | AdamW bytes per rank | Total AdamW bytes | Median tokens/s |
|---|---:|---:|---:|
| One worker | 214,272 | 214,272 | 54,932 |
| Two replicas | 214,272 each | 428,544 | 43,379 |
| Two workers with sharding | 107,264 and 107,008 | 214,272 | 37,605 |

The two distributed runs produced byte-identical weights and the same mean training loss of 3.574089. Sharding halved aggregate optimizer storage compared with two replicas. Communication dominated at this model size. The benchmark measures local processes, with no claim about multi-node or multi-GPU speed. Additional local tests paired CPU and Metal, CPU and WebGPU, and Metal and WebGPU. The latter two APIs accessed the same physical Apple GPU. TCP was tested on loopback. NVIDIA, physical RDMA and multi-host execution were unavailable for verification.
