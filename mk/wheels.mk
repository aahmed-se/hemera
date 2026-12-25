# Named target builds never overwrite the package's host library.
MACOS_TARGETS := macos-arm64 macos-x64
GLIBC_TARGETS := linux-x64 linux-arm64
MUSL_TARGETS := linux-musl-x64 linux-musl-arm64
WINDOWS_TARGETS := windows-x64 windows-arm64
LINUX_TARGETS := $(GLIBC_TARGETS) $(MUSL_TARGETS)
ALL_TARGETS := $(MACOS_TARGETS) $(LINUX_TARGETS) $(WINDOWS_TARGETS)

ifeq ($(OS),Windows_NT)
TARGETS ?= windows-$(if $(filter ARM64,$(PROCESSOR_ARCHITECTURE)),arm64,x64)
else ifeq ($(shell uname -s),Darwin)
TARGETS ?= $(ALL_TARGETS)
else
TARGETS ?= $(LINUX_TARGETS) $(WINDOWS_TARGETS)
endif

ifneq ($(strip $(filter-out $(ALL_TARGETS),$(TARGETS) $(TARGET))),)
$(error Unknown target. Choose from $(ALL_TARGETS))
endif
ifeq ($(strip $(TARGETS)),)
$(error TARGETS cannot be empty)
endif

.PHONY: wheel test-wheel wheels wheels-macos wheels-linux wheels-glibc wheels-musl wheels-windows verify release
.PHONY: $(addprefix wheel-,$(ALL_TARGETS)) $(addprefix lib-,$(ALL_TARGETS))

wheel:
	"$(PYTHON)" build_backend.py --out "$(DIST_DIR)" $(if $(TARGET),--target "$(TARGET)")

$(addprefix wheel-,$(ALL_TARGETS)): wheel-%:
	"$(PYTHON)" build_backend.py --target "$*" --out "$(DIST_DIR)"

$(addprefix lib-,$(ALL_TARGETS)): lib-%:
	"$(PYTHON)" build_backend.py --target "$*" --library --out "build/$*"

wheels: $(addprefix wheel-,$(TARGETS))
wheels-macos: $(addprefix wheel-,$(MACOS_TARGETS))
wheels-glibc: $(addprefix wheel-,$(GLIBC_TARGETS))
wheels-musl: $(addprefix wheel-,$(MUSL_TARGETS))
wheels-linux: wheels-glibc wheels-musl
wheels-windows: $(addprefix wheel-,$(WINDOWS_TARGETS))

verify:
	"$(PYTHON)" tools/check_wheels.py --directory "$(DIST_DIR)" $(TARGETS)

test-wheel: wheel
	"$(PYTHON)" tools/test_wheel_install.py --directory "$(DIST_DIR)" $(if $(TARGET),--target "$(TARGET)")

release: build test wheels verify
