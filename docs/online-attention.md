# Online attention for resident training in Hemera 0.60

Use `--attention online` when score storage limits your context length. It caps the number of keys in each score tile at 128. It also adds dispatches, so choose the default when the query-tiled implementation already fits and runs faster. Both compute full causal attention over each visible prefix.

## Run it

Use Python 3.15+ and the ABI 22 wheel, or run `make inplace PYTHON=python3.15` in the source checkout. CPU execution needs no extra package. WebGPU uses the optional `wgpu` package. Native Metal uses macOS system frameworks.

```sh
python3.15 -m mini_gpt.benchmark_attention --lengths 256 512
python3.15 -m mini_gpt.train_indexed --out runs/online --length 256 --attention online --steps 2 --export
python3.15 -m mini_gpt.verify_indexed runs/online
python3.15 -m mini_gpt.train_indexed --out runs/online --resume --steps 1 --export
```

Indexed runs retain the attention choice on resume. The tuner reads it from the indexed plan. The byte trainer's adapter mode inherits the base checkpoint's choice. Resident dense models, sharded models and adapters all use the same grouped attention plan. The existing `auto` and `streaming` settings preserve query-only tiling. Host tensor defaults are described in the [precision guide](precision.md).

For a single training update on the bundled byte corpus at 4,096 tokens, try the following small decoder.

```sh
python3.15 -m mini_gpt.train_resident --device cpu --attention online --length 4096 --batch-size 1 --layers 1 --width 16 --hidden 32 --heads 2 --kv-heads 1 --loss-chunk-size 256 --steps 1 --live-budget-bytes 16777216
```

## Python API

```python
import hemera as hm

cfg = hm.nn.DecoderConfig(context_length=257, width=16, heads=2, kv_heads=1,
                          hidden=32, layers=1, attention="online")
with hm.Stream("cpu") as stream:
    model = hm.ResidentLM(hm.nn.CausalLM(cfg), stream, tile_rows=32,
                          checkpoint_blocks=True, loss_chunk_size=64)
    ids = stream.tokens(hm.tensor([[i % 256 for i in range(257)]], dtype=hm.int32))
    targets = stream.tokens(hm.tensor([[(i + 1) % 256 for i in range(257)]], dtype=hm.int32))
    loss = model.loss(ids, targets)
    loss.backward()
    print(loss.cpu().item())

    q = stream.parameter(hm.randn(37, 8))
    k = stream.parameter(hm.randn(257, 8))
    v = stream.parameter(hm.randn(257, 12))
    out = hm.nn.scaled_dot_product_attention(q, k, v, implementation="online")
    out.square().mean().backward()
    print(out.shape, q.grad.shape, k.grad.shape, v.grad.shape)
```

The low-level API accepts FP32 matrices with optional causal masking. In rectangular causal attention, query zero sees key zero and query `i` sees keys through `i`. Extra keys beyond the final query have zero gradient. Resident padding masks remain unsupported.

## Memory and arithmetic

- The default query tile has up to 32 rows. Online attention caps it at 64 for large `tile_rows` settings. Key tiles have up to 128 columns. Causal tiles align their boundaries so that every processed row has at least one visible key. Future tiles are skipped and the diagonal mask is generated locally.
- One score tensor holds at most `batch × query_heads × min(tile_rows, 64) × 128` FP32 elements. With two heads, one batch and the default 32 rows this is 32 KiB. More than one tile buffer can be live concurrently.
- Each query accumulates a running maximum, softmax mass and weighted value. When the maximum increases, both accumulators are multiplied by the exponential of the old maximum minus the new one. All three use FP32. The output and two FP32 scalars per query row suffice to replay probabilities from Q and K. Checkpointed blocks recreate these statistics during replay.
- The reverse pass computes the softmax correction as the dot product of the output and its incoming gradient. Query heads sharing a KV head contribute to the same K and V gradients. No full score or probability matrix is saved. Packed inputs, gradients, position maps and row statistics grow linearly with sequence length. Full attention still requires quadratic arithmetic.
- The stream has a 16,777,216-element limit per tensor. To reduce other memory costs, combine [chunked loss and replay](activation-checkpointing.md) with [compact block boundaries](activation-storage.md).

## Local measurements

Run `python3.15 -m mini_gpt.benchmark_attention` for the CPU sweep. Append `--device webgpu` for the WebGPU run or `--device metal --lengths 256 512` for the native Metal sample. Each row compares one paired forward and backward pass through the resident attention block with fixed random inputs and seed gradient. The shape is one sequence, two query heads, one shared KV head, eight features per head, 32 query rows and FP32 arithmetic. The machine was an Apple M1 Pro. Timings include synchronization and possible kernel setup, and vary with system load.

| Device | Tokens | Query-only peak MiB | Online peak MiB | Reduction | Query-only s | Online s | Max absolute error |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 256 | 1.63 | 0.96 | 40.8% | 0.11 | 0.09 | 7.15e-07 |
| CPU | 512 | 3.24 | 1.28 | 60.5% | 0.26 | 0.28 | 1.19e-06 |
| CPU | 1,024 | 6.48 | 1.68 | 74.0% | 0.86 | 1.21 | 1.67e-06 |
| CPU | 2,048 | 12.95 | 2.49 | 80.8% | 3.23 | 4.14 | 1.07e-06 |
| CPU | 4,096 | 25.89 | 4.98 | 80.8% | 12.57 | 23.61 | 1.88e-06 |
| WebGPU | 256 | 1.50 | 0.93 | 38.0% | 0.42 | 0.16 | 7.15e-07 |
| WebGPU | 512 | 3.00 | 1.23 | 58.9% | 0.56 | 6.53 | 5.07e-07 |
| WebGPU | 1,024 | 5.98 | 1.67 | 72.1% | 2.62 | 4.48 | 1.37e-06 |
| WebGPU | 2,048 | 11.95 | 2.58 | 78.4% | 6.18 | 31.64 | 1.43e-06 |
| WebGPU | 4,096 | 23.89 | 4.92 | 79.4% | 14.44 | 48.67 | 1.22e-06 |
| Metal | 256 | 1.63 | 0.96 | 40.8% | 15.42 | 21.53 | 8.34e-07 |
| Metal | 512 | 3.24 | 1.28 | 60.5% | 13.92 | 31.35 | 7.15e-07 |

The benchmark rejects every requested stream slot large enough to hold even one full head of FP32 scores. At 4,096 tokens that cutoff is 64 MiB. Two full heads would take 128 MiB. The largest observed score product was 1 MiB for query-only tiling and 32 KiB for online attention. Both methods avoided full matrices. The benchmark compares all output, dQ, dK and dV entries, rejects nonfinite results and enforces a maximum absolute error of 0.00005. Neither path uploaded or downloaded tensor values between setup and the result check.

Peak live bytes include slots leased by queued operations, saved tensors, inputs, outputs and index maps. Reusable pools, Python objects, native scratch and driver allocations are outside these counters. This benchmark measures one attention block. It cannot establish total model memory, process RSS, physical GPU memory or training throughput. WebGPU used the same Mac GPU as Metal. NVIDIA Vulkan remains unverified.
