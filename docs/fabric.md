# Hemera 0.36 · Training profiles and Linux RDMA

Use Python 3.15+ and the 0.36 development build. In a checkout, run `make inplace` first. The default launcher uses local socket pairs. TCP and RDMA are explicit choices for separately launched processes. All three paths keep FP32 gradient exchange in host memory. No CUDA, NCCL, new C/C++ source or mandatory Python network dependency is needed.

## Profile a local run

Run this from the checkout or extracted starter folder. Use a fresh run and profile directory.

```sh
python3.15 -m mini_gpt.pretrain --devices cpu cpu --shard-optimizer --pack \
  --out runs/pair --steps 20 --profile profiles/pair \
  --profile-warmup 2 --profile-steps 10 --profile-shapes
```

Open `profiles/pair/report.html` locally. The page needs no server, scripts or external assets. Hover over any interval for its duration. Expand a rank to compare p50 and p95 timings and the largest individual call. The capture starts after two optimizer updates and covers updates 3 through 12. Profiling never changes the schedule or number of training steps.

| Output | Use |
|---|---|
| `report.html` | Inspect worker balance, peak resident memory, transfer totals and a timeline preview |
| `summary.json` | Compare update duration, loss, tokens, learning rate, optional loss scale, operation counts, communication and cross-rank duration spread |
| `trace.json` | Open the merged Chrome trace in Perfetto to zoom into individual spans and storage counters |
| `rank-N.trace.json` and `rank-N.summary.json` | Inspect a single worker or merge offline with `hm.profiler.merge(directory, world_size)` |

### Interpret the measurements

- **Timing.** Durations use host monotonic clocks. Native evaluation includes forward and backward together when the lazy tape evaluates both in one call. Graph operation counts describe submitted nodes. A fused decoder is one node. Per-kernel GPU timestamps are unavailable.
- **Streams.** Each worker records host execution, queue delay, dependency time, device and transfer sizes. These measurements add no synchronization. Drain or close streams before ending a manual capture.
- **Communication.** Sent and received bytes count Hemera protocol data, including collective control messages. They exclude hardware headers and retransmissions. Receive duration includes waiting for peers and copying data. It cannot isolate network latency. The group connection handshake happens before capture.
- **Ranks.** Each process uses its own time origin after a common barrier. The timeline is approximate across hosts. Step spread compares durations for matching optimizer updates, independent of clock offset. Global targets are repeated on every rank. Count them once.
- **Memory.** Peak RSS is the process high-water mark on supported systems. Per-update storage counters measure logical allocations, packed tape inputs and gradient workspace reuse. Optimizer bytes count local FP32 slots in sharded mode. None of these is peak GPU memory.
- **Limits.** Nested scopes overlap. Summing their inclusive durations double-counts time. Each process retains up to `--profile-max-events` events, default 100,000. Later events are dropped and counted. Choose a shorter window for large models. Merging requires space on rank zero for the retained traces. With zero warmup the trace can also include setup. A bounded window closes at the last selected update.

### Instrument Python code

```python
import hemera as hm

with hm.profiler.profile(warmup=1, active=3, shapes=True) as capture:
    for step in range(4):
        with hm.profiler.record_function("projection", category="user"):
            x = hm.ones(32, 16, requires_grad=True)
            (x @ x.T).mean().backward()
        capture.counter("examples", count=32)
        capture.step()

print(capture.table())
capture.save("profiles/manual")
hm.profiler.merge("profiles/manual", 1)
```

`Trainer.train` advances the capture after each successful update. Skip the manual `capture.step()` when using it. Use `capture.export_chrome_trace(path)` to save only the trace. Shapes are opt-in. Automatic tracing records scalar training metrics, dimensions when enabled and operation metadata. It does not serialize parameter values or input data. Keep custom annotations JSON-safe and free of sensitive information.

## Enable RDMA on Linux

Install the system's [rdma-core](https://github.com/linux-rdma/rdma-core) runtime, the provider for the adapter, `libibverbs.so.1`, `librdmacm.so.1` with rsockets, and the appropriate kernel drivers. These libraries stay outside the Hemera wheel. The training user needs access to the RDMA CM and verbs devices in `/dev/infiniband`, plus sufficient locked-memory allowance for the provider.

Use an active InfiniBand port with an IPoIB address or a RoCE-capable Ethernet interface with an IP address. Check the route from each host to rank zero. The optional `--local-addr` on a peer binds its source IPv4 address. The Linux RDMA connection manager selects the path. Device enumeration alone cannot establish end-to-end connectivity.

```sh
rdma link show
python3.15 -c 'import hemera as hm; print(hm.rdma.devices()); print(hm.rdma.ports())'
```

Hemera enumerates adapters directly through libibverbs. The data path uses the [rdma-core rsocket API](https://github.com/linux-rdma/rdma-core/blob/master/librdmacm/rsocket.h). The [upstream implementation](https://github.com/linux-rdma/rdma-core/blob/master/librdmacm/rsocket.c) manages queue pairs, registered buffers and completion handling. Hemera uses reliable streams, nonblocking calls, polling, deadlines and partial transfer handling. Requesting RDMA fails explicitly when a required library, adapter or route is unavailable. It never retries the job on TCP.

### Two externally launched processes

Use a trusted private training network. These listeners provide neither authentication nor encryption. The numeric job ID helps detect a mismatched run. It is not a credential. Bind a specific unicast IPv4 address. Wildcard addresses are rejected. Use access controls appropriate to the cluster. For preauthenticated streams the existing `ProcessGroup` constructor is still available.

Choose a shared output directory and a shared profile directory visible at the same path to both processes. The starter uses one cache prepared by rank zero. Replace the example address with rank zero's RDMA interface address and choose an available port. Set `RANK=0` on the first host and `RANK=1` on the second.

```sh
python3.15 -m mini_gpt.pretrain --transport rdma --master-addr 192.0.2.1 \
  --master-port 29400 --job-id 42 --rank "$RANK" --world-size 2 \
  --shard-optimizer --precision float16 --pack --steps 20 \
  --out /shared/runs/rdma --profile /shared/profiles/rdma \
  --profile-warmup 2 --profile-steps 10
```

To resume, run the following on both hosts. The saved plan supplies the device list, worker count, precision and partition settings. Keep the original transport. Use a new port or job label if needed.

```sh
python3.15 -m mini_gpt.pretrain --transport rdma --master-addr 192.0.2.1 \
  --master-port 29401 --job-id 43 --rank "$RANK" --resume \
  --out /shared/runs/rdma --steps 10
```

On a fresh job, select `--transport tcp` for conventional sockets. For an external launch, `--backend nvidia:0` selects the first NVIDIA Vulkan adapter on each host. For a local launch, `--world-size 2 --backend nvidia:0` selects consecutive adapters. Supply `--devices` for an explicit global list. A larger `--timeout` can be useful while rank zero builds a large token cache. A failed group should restart from the last published checkpoint.

### Connect from Python

```python
import hemera as hm

def worker(rank):
    with hm.distributed.connect(rank, 2, transport="rdma", master_addr="192.0.2.1",
                                master_port=29400, job_id=42, timeout=60) as group:
        print(group.transport, group.mean(float(rank)))  # 0.5 on both ranks
```

Call `worker(0)` and `worker(1)` in separate processes. Use the resulting group with `hm.Trainer(..., group=group, shard_optimizer=True)` and matching per-rank datasets. The same group handles parameter broadcast, gradient averaging, owner updates, loss-scale coordination and checkpoint validation.

## Verification and limits

The Linux arm64 integration test used an isolated Debian guest with RXE software RoCE on virtual Ethernet interfaces. Two training processes exchanged gradients and owner updates through the real rdma-core libraries. A resumed FP16 hybrid Muon run reproduced local socket training weights and checkpoint shards byte for byte. The test exercises protocol correctness. It does not measure physical NIC throughput or establish compatibility with every InfiniBand or RoCE adapter.

With an RDMA endpoint that supports local connections, run the optional live test from a source checkout. The address must belong to the test machine. Choose an unused port.

```sh
HEMERA_TEST_RDMA_ADDR=192.0.2.1 HEMERA_TEST_RDMA_PORT=34567 \
  python3.15 -m unittest tests.test_fabric.FabricTests.test_linux_verbs
```

Rank zero still coordinates the reductions. Accelerator gradients move through host buffers. Hardware InfiniBand, physical RoCE, multi-host throughput and direct GPU-to-NIC transfers remain unverified. GPUDirect RDMA is not implemented.
