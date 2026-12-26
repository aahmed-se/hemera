# Build Hemera with Make

From the repository root, run `make help` to list commands and `make doctor` to see the selected tools. The top-level [Makefile](../Makefile) builds the host programs. [mk/wheels.mk](../mk/wheels.mk) defines the platform targets. Both use the same [library builder](../tools/build_targets.py) as pip.

## Local development

Blood resolves its first-party Arrow and LZ4 packages from [package.lock](../package.lock). A fresh build needs access to the pinned Blood repository or an existing package cache. Run `blood pkg fetch` once to populate the cache and `blood pkg fetch --offline` to verify it. The [MIT license](../LICENSE-BLOOD) for these packages ships with the wheels. Wheel users do not need a compiler or a separate Arrow installation.

Use GNU Make 3.81 or newer and [Blood 0.0.22](https://github.com/anomalyco/blood/releases/tag/v0.0.22) with its matching standard library. The Python package requires Python 3.15 or newer. On macOS, install the Xcode command line tools. On Windows use a developer shell with the Windows SDK and LLVM installed.

```sh
make doctor
make build
make test
make test-wheel
```

| Command | Result |
|---|---|
| `make` or `make build` | Build the release demo in `build/` and the host shared library in `hemera/` |
| `make native` or `make run` | Build the Blood demo or build and run it. No Python dependency |
| `make inplace` | Rebuild only the local Python library |
| `make mini-gpt` | Build the local library, evaluate the bundled weights on held-out text and generate a sample |
| `make check` | Run Blood type, ownership and lint checks |
| `make test` | Run checks, Blood and packaging tests and the Python suite |
| `make wheel` | Package the host library, Python modules, type marker and WebGPU shader in `dist/` |
| `make test-wheel` | Build and install the host wheel offline into a temporary virtual environment and run tests outside the checkout |
| `make clean` | Remove the demo and generated libraries. Keep wheels, toolchains and compiler caches |

Use `BLOOD=/path/to/blood`, `PYTHON=/path/to/python3.15` and `ZIG=/path/to/zig` as command-line Make variables or environment variables. Each should refer to one executable. A checkout-local installation at `.tools/blood/blood` (or `blood.exe`) with the adjacent `std-store` takes precedence over PATH unless `BLOOD` is set. The ignored `.tools/` directory is optional. No target downloads a compiler.

## Cross compilation

Use Zig, Clang and LLVM tools including `llvm-ar`, `llvm-nm`, `llvm-readobj` and `llvm-readelf`. The release check used Zig 0.17.1 and LLVM 22.1.8. Set `BLOOD_LLVM_BIN` to the LLVM bin directory if it isn't on PATH. On Homebrew the builder checks the keg-only `llvm@22` and `llvm` directories. `BLOOD_CC` can select an alternate Clang executable. Leave it unset to use compiler discovery. Zig caches the target runtime on first use, so initial cross builds may take longer.

```sh
make wheel-linux-x64
make wheel TARGET=linux-musl-arm64
make lib-windows-x64
make wheels TARGETS="linux-x64 windows-x64" DIST_DIR=dist/selected
make verify TARGETS="linux-x64 windows-x64" DIST_DIR=dist/selected
```

| Target | Wheel platform | Library and build path |
|---|---|---|
| `macos-arm64` | `macosx_15_0_arm64` | Apple SDK, Blood shared library |
| `macos-x64` | `macosx_15_0_x86_64` | Apple SDK, full link-time optimization |
| `linux-x64` | `linux_x86_64` | Zig with x86-64 glibc 2.28 target |
| `linux-arm64` | `linux_aarch64` | Zig with AArch64 glibc 2.28 target |
| `linux-musl-x64` | `musllinux_1_2_x86_64` | Zig with x86-64 musl |
| `linux-musl-arm64` | `musllinux_1_2_aarch64` | Zig with AArch64 musl |
| `windows-x64` | `win_amd64` | MSVC-compatible Blood objects and Windows runtime |
| `windows-arm64` | `win_arm64` | ARM64 Windows objects and runtime |

- `make wheel-<target>` builds a single wheel. `make lib-<target>` writes only the shared library to `build/<target>/`. Explicit targets leave the host Python package alone.
- `make wheels-macos`, `make wheels-glibc`, `make wheels-musl`, `make wheels-linux` and `make wheels-windows` select groups. Linux includes both runtimes.
- `make wheels` selects all eight on macOS, Linux and Windows targets on Linux, and the native Windows target on Windows. Override the space-separated `TARGETS` list for any subset. Mac targets require a Mac with the Apple SDK.
- `make verify` checks every selected wheel in `DIST_DIR`. `make release` builds the host programs, runs tests, creates the selected wheels and verifies them. Make serializes access to the Blood project store.

Named Linux builds compile a Blood static archive and use `zig cc` to link a shared library with the chosen runtime. A native host wheel uses Blood's host linker. The generic Linux tags do not claim manylinux certification. Choose the glibc builds for glibc Python and musllinux builds for musl Python. See the [Python platform tag specification](https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/). Optional WebGPU dependencies have their own platform coverage. Building a wheel requires no GPU or CUDA installation.

Windows cross builds on macOS and Linux use [a compiler driver](../tools/windows_link.py) for Blood 0.0.22. It forwards compilation to Clang and passes the final object and resource list to Zig's MinGW/UCRT linker. A [small Zig object](../tools/windows_fp.zig) provides the MSVC floating-point marker. The driver maps the Windows synchronization import library to its corresponding API set. A compiler upgrade that changes the link command may require revisiting this adapter. Native Windows builds use the installed SDK.

## PEP 517 and verification

```sh
python3 -m pip wheel --no-deps --no-index --wheel-dir dist .
python3 -m pip wheel --no-deps --no-index --wheel-dir dist --config-settings=target=linux-arm64 .
python3 build_backend.py --target windows-x64 --out dist
```

The backend validates the library architecture and format before packaging. [Wheel verification](../tools/check_wheels.py) compares the filename and wheel metadata, recomputes RECORD checksums, checks required resources, inspects Linux runtime dependencies and checks the exported ABI against the Blood sources.

Static verification cannot catch every loader or runtime error. On a matching machine, install the selected wheel outside the source tree, then run the examples and tests. For hardware validation see [GPU setup](execution.md). The [verification notes](CHECKS.md) distinguish these checks from cross compilation.
