# Hemera training roadmap after v0.57

Use the 10M-parameter decoder baseline to prepare for a 100M-parameter run across devices. These are engineering milestones. A short run cannot establish model quality.

Keep the core in Blood and Python 3.15+. Keep the CPU reference path runnable without accelerator packages. Validate Metal and WebGPU independently, including NVIDIA through Vulkan when hardware is available. Keep CUDA and NCCL out of the dependency tree. Linux RDMA remains an optional system transport.

## Implemented in the development checkout

The [indexed training guide](indexed-resident.md) covers v0.53 schedule tuning, v0.54 indexed BPE data and resumable training, and the v0.55 10M-parameter recipe. See the [verification record](CHECKS.md) for measured results and remaining hardware checks.

[State-space and hybrid decoders](state-space.md) moved forward to v0.56. The host tape supports full and chunked differentiation, fixed-size recurrence and hybrid KV caching. Resident kernels and pretrained checkpoint conversion remain future work.

## Scaling after the baseline

| Version | Deliverable | Evidence needed to close the phase |
|---|---|---|
| v0.57 | Reduced-precision storage for activations and stage transfers, with FP32 accumulation | Measure actual byte reductions and loss drift for FP16 and BF16 on supported backends. Keep an explicit FP32 fallback. Check overflow recovery after resume. |
| v0.58 | Memory-efficient attention on resident training streams | Compare forward values and gradients with the existing tiled path. Sweep context lengths through 4,096 tokens, report peak buffers and verify that the full attention matrix is never allocated. |
| v0.59 | Tensor-parallel training inside a layer | Shard vocabulary, attention and feed-forward projections. Compare gradients and updates with a dense reference, including tied embeddings. Train a case where an individual unsharded weight exceeds the current tensor limit. |
| v0.60 | Combine data parallelism with local pipeline and tensor stages | Validate two physical accelerators, then two hosts over TCP. Verify global token weighting, timeouts, worker failure and restart with a different partition. Measure Linux verbs separately on an RDMA pair. |
| v0.61 | Reproducible 100M-parameter training demonstration | Run the same evaluation and restart checks as the 10M baseline. Report the actual hardware, data license, token budget, validation curve, cost per million tokens and single-device comparison where the model fits. |

Start physical two-GPU validation as soon as hardware is available. Keep its results separate from CPU simulation. A Vulkan device plan alone cannot establish NVIDIA performance. Report host-staged transfers explicitly and reserve claims about direct GPU networking for a measured device-to-NIC path.

## Architecture work after the dense baseline

- **v0.62 · Resident mixture of experts.** Extend the existing expert router to pipelined training. Measure routing balance, dropped tokens, traffic and active parameters against a dense model at comparable compute.
- **v0.63 · Multimodal models.** Start with an image encoder, a trainable projector and a frozen decoder. Verify padding masks, image-dependent predictions and checkpoint portability on a small licensed dataset.

- **v0.64 · Distributed recovery.** Exercise elastic restart and fault recovery under sustained multi-node training, including interrupted saves and load imbalance.

Choose one architecture experiment at a time. Keep the same training, checkpointing and evaluation interfaces so improvements can be compared against the dense baseline.
