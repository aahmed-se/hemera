# Contributing to Hemera

Start with the [build prerequisites](docs/build.md#local-development). The default test suite needs Blood 0.0.22 and Python 3.15+. You can work on CPU without GPU drivers or training data downloads.

```sh
make doctor
make test
make test-wheel
```

`make test` checks and lints the Blood sources, runs native and packaging tests, builds the Python library in place and runs the Python suite. Device tests skip when hardware or optional dependencies are absent. `make test-wheel` installs a fresh host wheel and exercises it outside the checkout.

## Project layout

| Path | Purpose |
|---|---|
| [native/core](native/core/) | Tensor storage, primitive kernels, tape, gradients and finite differences |
| [native/backends](native/backends/) | Shared matrix geometry, reference CPU, Accelerate and Metal |
| [native/nn](native/nn/) | Neural networks, decoder, attention, training operations and optimizers |
| [native/io](native/io/) and [native/ffi](native/ffi/) | Data, checkpoint format and exported functions for the Python bridge |
| [hemera](hemera/) and [hemera/nn](hemera/nn/) | Python tensor API, shape checking, training utilities and model modules |
| [mini_gpt](mini_gpt/) | Offline byte-level decoder, data, evaluation and demo weights |
| [examples](examples/) and [examples/native](examples/native/) | Python and Blood programs |
| [tests](tests/) and [tests/native](tests/native/) | Python tests, optional PyTorch comparison and Blood tests |
| [Makefile](Makefile), [mk](mk/) and [tools](tools/) | Local builds, cross compilation, PEP 517 packaging and wheel checks |
| [docs](docs/) | [User guide](docs/guide.md), [language models](docs/language-models.md) and [verification](docs/CHECKS.md) |

## Implementation languages

Write new Hemera code in pure Python (3.15+) or Blood only. This applies to kernels, bindings, data loaders, tests and tooling. Keep native implementations in Blood, including any glue needed by the Python API.

Do not add handwritten or generated C or C++ code, or introduce dependencies that implement Hemera features in C or C++. This rule applies to new work and leaves the existing build toolchain and optional acceleration backends in place.

## Making a change

- For a kernel, add a small forward example and a gradient check. Cover both APIs when they share the operation.
- For a backend, compare outputs and gradients with the reference backend. State which device and driver you actually ran. The [execution guide](docs/execution.md) includes the GPU check.
- For the starter, run `python3 -m unittest tests.test_mini_gpt`. Keep personal corpora and checkpoints under the ignored `runs/` directory. The checked-in text files are frozen fixtures for the example model.
- For the wheel builder, run `make test-wheel` and [verify each affected target](docs/build.md#cross-compilation).

Use a focused pull request. Include the problem, a small reproduction, and the tests you ran. For bug reports, include the platform, Blood and Python versions, selected backend and a minimal input you can share. Remove credentials and private training data from logs.

The [verification notes](docs/CHECKS.md) describe the optional PyTorch comparisons, type checks and known coverage gaps.
