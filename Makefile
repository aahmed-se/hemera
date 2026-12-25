# GNU Make 3.81+ (including the version shipped with Apple's command line tools).
.DEFAULT_GOAL := build
# Blood uses one project store. Don't change its target during another build.
.NOTPARALLEL:

ifeq ($(OS),Windows_NT)
PYTHON ?= python
EXE := .exe
else
PYTHON ?= python3
EXE :=
endif
LOCAL_BLOOD := .tools/blood/blood$(EXE)
BLOOD ?= $(if $(wildcard $(LOCAL_BLOOD)),$(CURDIR)/$(LOCAL_BLOOD),blood)
ZIG ?= zig
DIST_DIR ?= dist
export BLOOD ZIG
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: all build native inplace run mini-gpt check test test-native test-python test-build doctor help clean
all: build
build: native inplace

native:
ifeq ($(OS),Windows_NT)
	@if not exist build mkdir build
else
	@mkdir -p build
endif
	"$(BLOOD)" build hemera.demo.main --release --lto full -o "build/hemera$(EXE)"

inplace:
	"$(PYTHON)" build_backend.py --inplace

mini-gpt: inplace
	"$(PYTHON)" -m mini_gpt.evaluate

run: native
	"./build/hemera$(EXE)"

check:
	"$(BLOOD)" check
	"$(BLOOD)" lint

test-native:
	"$(BLOOD)" test --release

test-python: inplace
	"$(PYTHON)" -m unittest discover -s tests

test-build:
	"$(PYTHON)" tools/test_build.py

test: check test-native test-build test-python

doctor:
	"$(PYTHON)" build_backend.py --doctor

# Only known local build products. Keep wheels, previous versions and compiler caches.
clean:
	"$(PYTHON)" -c "from tools.build_targets import clean_local; clean_local()"

include mk/wheels.mk

help:
	@echo "make build                  Host demo and in-place Python library"
	@echo "make native | inplace | run Build or run the host programs"
	@echo "make mini-gpt               Build, score and sample the bundled decoder"
	@echo "make doctor | check | test  Inspect tools, lint, run tests"
	@echo "make wheel                  Host wheel (or specify TARGET=linux-arm64)"
	@echo "make wheel-<target>         One platform wheel, e.g. wheel-windows-x64"
	@echo "make lib-<target>           One library under build/<target>/"
	@echo "make wheels                 All default targets, or set TARGETS='...'"
	@echo "make wheels-linux | wheels-glibc | wheels-musl | wheels-windows | wheels-macos"
	@echo "make test-wheel             Install and test the host wheel in isolation"
	@echo "make verify                 Check existing wheels for TARGETS"
	@echo "make release                Tests, wheel builds, verification"
	@echo "make clean                  Remove local binaries, retain wheels"
	@echo "Default targets: $(TARGETS)"
	@echo "Overrides: BLOOD PYTHON ZIG BLOOD_LLVM_BIN TARGET TARGETS DIST_DIR"
