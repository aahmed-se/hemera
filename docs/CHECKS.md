# Hemera 0.8.0 verification

Tested on macOS arm64 with Blood 0.0.22 and Python 3.15.3. The installed wheel was verified in a fresh virtual environment outside the source tree.

| Check | Result |
|---|---|
| Blood source | Type and ownership checks passed. Zero lint findings |
| Native tests | 28 passed in release mode with Metal available |
| Python tests | 77 passed from source with Metal and wgpu 0.33.0. On CPU without the optional package or GPU, 69 passed and 8 device tests skipped |
| Pyright | No diagnostics for the library, typed example and language model trainer |
| PyTorch 2.1.2 | 325 comparisons per backend. Maximum absolute difference 1.43e-6 on the reference backend and 9.54e-7 on Accelerate, Metal and WebGPU over Metal |
| Native consumer | A separate Blood workspace loaded the same Python weights. All 11 parameter tensors matched exactly after one masked, clipped AdamW step |
| Local workers | Two unequal batches matched one larger clipped SGD update. Three workers reduced 65,537 elements across a chunk boundary |
| Resume | Two workers on the reference backend with FP16 inputs. One epoch and a two-epoch resume produced a byte-identical checkpoint to a continuous three-epoch run |
| Byte model | Mean token loss on the repeating sample over three epochs fell from 3.14231 to 0.20905 on reference CPU, 3.12376 to 0.11702 with two FP16 Metal workers, and 3.14221 to 0.19953 with one FP16 WebGPU worker |
| [Mini-GPT](../mini_gpt/) | A new 15-epoch CPU run reproduced the training checkpoint byte for byte. Mean validation loss fell from 5.58295 to 2.94367 nats per byte on 7,032 targets. Scoring after every epoch left the training state unchanged |
| Resident buffers | Blood Metal, Python Metal and Python WebGPU fit linear maps within 0.00054 of target weights after 30 GPU updates |
| Device check | Installed WebGPU wheel on M1 Pro. Maximum absolute decoder step error against CPU was 2.49e-6 for FP32 inputs and 5.10e-7 for FP16 inputs |
| NVIDIA selection | NVIDIA-only mode rejected the Apple adapter. Vendor and API filter tests passed. No physical NVIDIA or Vulkan runtime test |
| Build automation | `make release` passed on Apple Silicon with Blood 0.0.22, Zig 0.17.1 and LLVM 22.1.8. Three build tests passed |
| Wheel checks | Eight wheels for macOS, glibc Linux, musl Linux and Windows on x86-64 and ARM64. Verified each wheel's metadata, RECORD, binary format, CPU architecture and all 23 ABI exports |
| Intel Mac | Loaded the library extracted from the Intel wheel under Rosetta. A Zig client checked ABI version 3, a dot product and both input gradients |
| Linux and Windows | Cross-built and inspected. Linux runtime dependencies matched the requested libc. No execution tests on Linux or Windows |
| Native decoder | A four-token example predicted the expected next token with probability 0.99877 after 60 updates and a model-only checkpoint round trip |

The numerical comparison uses deterministic small inputs and tolerances of 2e-5 absolute and relative. The decoder comparison uses separate PyTorch projections, explicit repetition of K/V heads, and the same initial weights to compare logits, masked token loss, parameter gradients and updated weights. It includes the tied embedding. Tests demonstrate agreement on the covered cases. The examples do not establish model quality or a speedup from GPU execution.

## Attention memory

On the reference CPU, the following isolated processes measured 41,549,824 bytes of peak resident memory for streaming and 225,869,824 bytes for dense attention. The loss differed by about 1.5e-8. This is process memory for this input on one Mac, including the Python interpreter. The suite also checks forward and backward at 4,097 tokens, where a dense square score tensor exceeds the element limit.

```sh
for method in streaming dense; do
/usr/bin/time -l python3 -B -c "import hemera as h; h.manual_seed(0); x=h.randn(2048,8,requires_grad=True); print('$method',h.nn.scaled_dot_product_attention(x,x,x,is_causal=True,implementation='$method').square().mean().backward_and_item(), x.grad.sum().item())" 2>&1 | head -5
done
```

## Reproduce

See the [build guide](build.md) for `make test-wheel`, `make release` and individual platform targets.

From the repository root with Blood on PATH and Python 3.15+, run the following commands.

```sh
blood check
blood lint
blood test --release
blood run
blood run hemera.language.main
python3 build_backend.py --inplace
python3 -m unittest discover -s tests -v
python3 -m examples.train_lm
python3 -m mini_gpt.evaluate
python3 -m pip wheel --no-deps --no-index --wheel-dir dist .
```

See [execution](execution.md) for optional dependency installation and NVIDIA device checks. The same WGSL shader was also translated to a SPIR-V binary with Naga 29.0.0 using `naga hemera/matmul.wgsl matmul.spv`. This verifies shader translation only.

Run `python3 -m examples.train_lm --backend metal` on a supported Mac. The native Metal test checks availability and runs its matrix assertions when a device is present. To run optional static checks, use `pyright --pythonversion 3.15 hemera mini_gpt examples/typed.py examples/train_lm.py examples/resident.py`.

Run `python3 -m tests.torch_parity` for the independent [PyTorch comparison](../tests/torch_parity.py). Set `TORCH_PYTHON` to a Python executable with PyTorch if it lives in a separate environment. Only the standalone oracle ran on Python 3.11 during verification. Hemera requires Python 3.15 or newer.

The [language model tests](../tests/test_language.py) cover sampling, mode restoration, checkpoint resume with dropout, shifted labels, causal masking, gradient checking and global clipping. [Native tests](../tests/native/language_tests.blood) exercise the corresponding Blood operations. [Shape tests](../tests/test_shapes.py) cover runtime dimension checks. Other operating systems and large models have not been verified for this release.
