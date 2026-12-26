# Hemera training roadmap after v0.52

**Proposed direction.** Make a complete, resumable training run the measure of progress. Start with a 10M-parameter decoder on a single host. Use it to establish a reproducible baseline before attempting a 100M-parameter run across devices. These are engineering milestones. A short run cannot establish model quality.

Keep the core in Blood and Python 3.15+. Keep the CPU reference path runnable without accelerator packages. Validate Metal and WebGPU independently, including NVIDIA through Vulkan when hardware is available. Keep CUDA and NCCL out of the dependency tree. Linux RDMA remains an optional system transport.

## First three phases

### v0.53 · Choose a schedule that fits the machine

The current planner balances persistent bytes. The pipeline can hold more live activations, and a stage with the tied head does extra work. A high overlap percentage alone cannot predict throughput.

1. Add separate measurements for time waiting on another stage, submitting commands, waiting on a device and copying data through host memory. Record the slowest stage and the largest per-stage live allocation.
2. Compare sequential execution, different layer splits and bounded microbatch windows at the same effective batch size. Use the existing paired benchmark and add memory budgets to the search.
3. Offer an opt-in tuning command. It should print the chosen recipe, the measurements and the reason for the choice. Run trials on disposable state so the user's checkpoint, RNG and data cursor remain unchanged.

**Completion test.** On two CPU streams and a CPU plus one GPU, run at least five alternating pairs after warmup. Reject candidates that exceed the budget or change the training update. Keep sequential execution when the median gain is below 5% or the measurements are inconclusive. Validate a candidate on held-out batches before recommending it.

### v0.54 · Train from indexed text and resume exactly

Bring the existing indexed dataset, BPE tokenizer, packed documents, deterministic sampling and learning-rate schedule into the resident trainer. Save the tokenizer fingerprint, dataset fingerprint, next sample, optimizer, scheduler and random state together. Keep the byte starter small enough for a quick smoke test.

**Completion test.** Compare a continuous 100-update run with 40 updates followed by a restart for 60 more. Change stage count and schedule on restart. Require identical CPU token order, weights, optimizer slots and learning rates. Check held-out loss and token counts on mixed devices. Reject a mismatched vocabulary or corpus before modifying the model.

### v0.55 · Establish a 10M-parameter training baseline

Use the 10M preset, a fixed validation split and a redistributable corpus with provenance. Add global gradient clipping, finite-gradient checks and coordinated skip or retry across stages. Record the training recipe, tokens seen, loss curve, peak memory, update latency and tokens per second.

**Completion test.** Run at least 1,000 updates with a forced interruption and recovery. Verify finite loss, a lower final held-out loss than at initialization and no lost or duplicated batches. Inject an overflow on a single stage and check that all parameters and optimizer slots stay unchanged for that attempt. Export weights and reproduce the validation logits in a fresh process.

## Scaling after the baseline

| Version | Deliverable | Evidence needed to close the phase |
|---|---|---|
| v0.56 | Reduced-precision storage for activations and stage transfers, with FP32 accumulation | Measure actual byte reductions and loss drift for FP16 and BF16 on supported backends. Keep an explicit FP32 fallback. Check overflow recovery after resume. |
| v0.57 | Memory-efficient attention on resident training streams | Compare forward values and gradients with the existing tiled path. Sweep context lengths through 4,096 tokens, report peak buffers and verify that the full attention matrix is never allocated. |
| v0.58 | Tensor-parallel training inside a layer | Shard vocabulary, attention and feed-forward projections. Compare gradients and updates with a dense reference, including tied embeddings. Train a case where an individual unsharded weight exceeds the current tensor limit. |
| v0.59 | Combine data parallelism with local pipeline and tensor stages | Validate two physical accelerators, then two hosts over TCP. Verify global token weighting, timeouts, worker failure and restart with a different partition. Measure Linux verbs separately on an RDMA pair. |
| v0.60 | Reproducible 100M-parameter training demonstration | Run the same evaluation and restart checks as the 10M baseline. Report the actual hardware, data license, token budget, validation curve, cost per million tokens and single-device comparison where the model fits. |

Start physical two-GPU validation as soon as hardware is available. Keep its results separate from CPU simulation. A Vulkan device plan alone cannot establish NVIDIA performance. Report host-staged transfers explicitly and reserve claims about direct GPU networking for a measured device-to-NIC path.

## Architecture work after the dense baseline

- **Resident mixture of experts.** Extend the existing expert router to pipelined training. Measure routing balance, dropped tokens, traffic and active parameters against a dense model at comparable compute.
- **State-space and hybrid decoders.** Start with a reference recurrent update and its gradient check. Compare chunked training and cached decoding against full-sequence results before optimizing the scan.
- **Multimodal models.** Start with an image encoder, a trainable projector and a frozen decoder. Verify padding masks, image-dependent predictions and checkpoint portability on a small licensed dataset.

Choose one architecture experiment at a time. Keep the same training, checkpointing and evaluation interfaces so improvements can be compared against the dense baseline.
