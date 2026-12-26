# Hemera training roadmap after v0.60 development

Use the 10M-parameter decoder baseline to prepare for a 100M-parameter run across devices. These are engineering milestones. A short run cannot establish model quality.

Keep the core in Blood and Python 3.15+. Keep the CPU reference path runnable without accelerator packages. Validate Metal and WebGPU independently, including NVIDIA through Vulkan when hardware is available. Keep CUDA and NCCL out of the dependency tree. Linux RDMA remains an optional system transport.

## Implemented in the development checkout

The [indexed training guide](indexed-resident.md) covers v0.53 schedule tuning, v0.54 indexed BPE data and resumable training, and the v0.55 10M-parameter recipe. See the [verification record](CHECKS.md) for measured results and remaining hardware checks.

[State-space and hybrid decoders](state-space.md) moved forward to v0.56. The host tape supports full and chunked differentiation, fixed-size recurrence and hybrid KV caching. Resident kernels and pretrained checkpoint conversion remain future work.

[Compact activation storage](activation-storage.md) in v0.57 stores checkpoint boundaries and transfers both activations and gradient seeds in FP16 or BF16. The indexed trainer can retry overflow in FP32. This is separate from matmul autocast.

[Online resident attention](online-attention.md) in v0.58 bounds both score axes during training. The benchmark compares forward values, all three input gradients and live stream storage against the query-tiled path through 4,096 tokens.

[Tensor-parallel training](tensor-training.md) in v0.59 partitions decoder projections and vocabulary rows within each layer. Two CPU ranks trained a 16,777,472-element tied table. Dense parity checks also covered three CPU ranks and CPU paired with Metal or WebGPU. The current reductions use host staging.

[Combined parallel training](parallel-training.md) in v0.60 connects data replicas to pipeline stages with tensor-sliced blocks. Local processes and loopback TCP passed uneven-batch, replay and partition changes. Two processes also shared one Apple GPU. Physical scaling tests remain open.

## Scaling after the baseline

| Version | Deliverable | Evidence needed to close the phase |
|---|---|---|
| v0.60 | Hardware validation for combined training | Use two physical accelerators, then two hosts over TCP. Repeat restart and worker failure tests on those systems. Measure Linux verbs separately on an RDMA pair. |
| v0.61 | Reproducible 100M-parameter training demonstration | Run the same evaluation and restart checks as the 10M baseline. Report the actual hardware, data license, token budget, validation curve, cost per million tokens and single-device comparison where the model fits. |

Start physical two-GPU validation as soon as hardware is available. Keep its results separate from CPU simulation. A Vulkan device plan alone cannot establish NVIDIA performance. Report host-staged transfers explicitly and reserve claims about direct GPU networking for a measured device-to-NIC path.

## Architecture work after the dense baseline

- **v0.62 · Resident mixture of experts.** Extend the existing expert router to pipelined training. Measure routing balance, dropped tokens, traffic and active parameters against a dense model at comparable compute.
- **v0.63 · Multimodal models.** Start with an image encoder, a trainable projector and a frozen decoder. Verify padding masks, image-dependent predictions and checkpoint portability on a small licensed dataset.

- **v0.64 · Distributed recovery.** Exercise elastic restart and fault recovery under sustained multi-node training, including interrupted saves and load imbalance.

Choose one architecture experiment at a time. Keep the same training, checkpointing and evaluation interfaces so improvements can be compared against the dense baseline.
