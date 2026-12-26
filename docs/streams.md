# Asynchronous execution in Hemera 0.48

Use a stream when you can prepare the next input or process a previous result while a matrix product runs. This example reads two versions of the same output. Each read sees the value at its position in the queue.

```python
import hemera as hm

with hm.Stream("cpu", max_pending=8) as stream:
    x = stream.upload(hm.tensor([[1.0, 2.0]]))
    w = stream.upload(hm.tensor([[3.0], [4.0]]))
    y = x @ w
    first = y.cpu_async()
    x.copy_(hm.tensor([[5.0, 6.0]]))
    y.addmm_(x, w, beta=0.0)
    second = y.cpu_async()
    y.close()
    assert first.wait().item() == 11.0
    assert second.wait().item() == 39.0
    print(stream.stats)
```

The first product must finish reading `x` before the upload can overwrite it. The second product must wait for the first download before it writes to `y`. Hemera keeps both allocations alive through their last use, even after you close the handles.

## Run a pipeline

Use Python 3.15 or newer with the matching development wheel. In a source checkout, run `make inplace` first. The [pipeline example](../examples/pipeline.py) keeps a weight matrix on the selected device and alternates between two input and output pairs. Choose one of the following commands.

```sh
python3.15 -m examples.pipeline --device cpu
python3.15 -m examples.pipeline --device metal
python3.15 -m examples.pipeline --device webgpu
python3.15 -m examples.pipeline --device nvidia:0
```

Eight batches should finish with a final sum of 32768. CPU uses the Blood reference backend. Metal requires a compatible Mac. WebGPU needs the optional `wgpu>=0.33,<0.34` package and a suitable driver. The `nvidia:0` selector requires an NVIDIA adapter exposed through Vulkan. No CUDA toolkit is needed.

## Submit work

- `stream.upload(host, dtype=hm.float16)` returns a `StreamTensor`. It takes an immediate snapshot of the logical CPU values, including strided views. You can change the source once the call returns. Evaluating a deferred host expression and taking this snapshot can block.
- `stream.tokens(ids)` creates a read-only int32 token buffer. Uploads of int32, int64 or uint8 tensors also use this path by default. Only embedding lookup and token loss accept integer operands.
- `x.copy_(host)` queues a replacement of the same shape using the existing storage dtype. Inputs must be untracked floating-point tensors. Use `.detach()` to leave a training graph explicitly.
- `a @ b` takes matching FP16 or FP32 matrices and returns FP32. Leading batch dimensions broadcast. Use `a.matmul(b, transpose_right=True)` for a transposed right operand.
- [Autocast](precision.md) rounds FP32 matrix inputs on the stream. The product and gradients use FP32.
- `out.addmm_(a, b, alpha=1.0, beta=1.0)` computes `alpha * (a @ b) + beta * out`. Use a separate FP32 output and set `beta=0.0` to overwrite it.
- `out.cpu_async()` returns an event for an independent host copy, FP32 for floating-point data or int32 for token IDs. Use `event.wait(timeout=5)` in synchronous code or `await event` in an asyncio coroutine. The shortcut `out.cpu()` blocks until the copy is complete.

Use a single stream per group of operands. To cross streams, call `other_stream.upload(x.cpu())`. This also applies when both streams use the same physical device. For [resident training](resident-training.md), create a tracked leaf with `stream.parameter(host)`. Ordinary uploads remain untracked by default. The general mini-GPT trainer uses the synchronous host tape.

## Completion and memory

`x.event` captures the most recent write to `x` at the time of access. `x.wait()` waits for that write and returns the handle. `event.done()` checks completion without blocking. A timeout or cancelled await leaves the operation running. You can wait on the same event again.

The stream schedules uploads, products and downloads on three host workers. Each worker processes submissions in order. Reads wait for the last write. Writes wait for the last write and all earlier readers. Independent transfers can proceed while compute runs. Metal waits for its command buffer and WebGPU uses a queue completion fence. A driver may serialize work on the device. Measure throughput on the target hardware before assuming a speedup.

The default `max_pending=32` limits unfinished operations. Submitting more waits for a free slot. The default `pool_bytes=64 << 20` caches up to 64 MiB of idle buffers per stream, matched by shape and dtype. Set `pool_bytes=0` to disable caching. This budget excludes live tensors, snapshots and driver overhead. Check `stream.stats` for submitted and completed counts, peak pending work, allocation reuses and pooled bytes.

`x.close()` immediately prevents new work on the handle. Recycling waits for the final operation using its storage. `stream.synchronize()` drains the queue. Leaving the context closes the stream, drains all work and releases the pool. Completed host results remain valid. A failed operation prevents dependent work from running and invalidates the stream for new submissions. Waiting on its event, draining or closing the stream reports the failure. Use a new stream after handling the error.

## Native Blood on Metal

In a Hemera source checkout, run `blood run hemera.overlap.main --release`. The [native example](../examples/native/overlap.blood) submits a matrix product, writes an unrelated buffer, then reads the result. The expected sum is 56.

`MetalTensor.matmul_async(move x, move w)?` moves both inputs into a linear `PendingMetal` value. Call `PendingMetal.wait(move job)?` once to release the inputs and obtain the output. Release the output with `defer MetalTensor.release(move result)`. Large batches may wait between groups of 128 matrix products to bound temporary storage. Use the ordinary borrowing `matmul` method if you need to retain both inputs.

## Group WebGPU compute passes

For [resident training](resident-training.md), `hm.Stream("webgpu", webgpu_batch_size=16)` can record up to 16 consecutive compute operations into one command buffer. The compute worker starts as soon as it can, so a group may contain fewer passes. The default is one. This option has no effect on CPU or Metal.

An upload or download seals the current group. Earlier external dependencies complete before the group is encoded. Passes inside it execute in order and share one completion fence. A failed group signals its waiting events and fails the stream. `stream.stats.webgpu_submissions` counts scheduled compute groups. `upload_bytes` and `download_bytes` count logical stream-buffer transfers, excluding driver traffic and command metadata.
