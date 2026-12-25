"""Native Hemera libraries for the current host or a named wheel target."""
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent


@dataclass(frozen=True)
class Target:
    name: str
    cpu: str
    tag: str
    library: str

    @property
    def system(self):
        return self.name.split("-")[0]

    @property
    def musl(self):
        return self.name.startswith("linux-musl-")

    @property
    def blood_target(self):
        return f"{self.cpu}-unknown-linux-musl" if self.musl else self.name


def _targets():
    for suffix, arch, cpu in (("x64", "x86_64", "x86_64"), ("arm64", "arm64", "aarch64")):
        yield Target(f"macos-{suffix}", cpu, f"macosx_15_0_{arch}", "libhemera.dylib")
        yield Target(f"linux-{suffix}", cpu, f"linux_{cpu}", "libhemera.so")
        yield Target(f"linux-musl-{suffix}", cpu, f"musllinux_1_2_{cpu}", "libhemera.so")
        yield Target(f"windows-{suffix}", cpu, "win_amd64" if suffix == "x64" else "win_arm64", "hemera.dll")


TARGETS = {t.name: t for t in _targets()}


def host():
    system = {"darwin": "macos", "linux": "linux", "win32": "windows"}.get(sys.platform)
    machine = platform.machine().lower()
    cpu = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine)
    if not system or not cpu or struct.calcsize("P") != 8:
        raise RuntimeError(f"Unsupported host {sys.platform} {machine}")
    if system == "linux" and platform.libc_ver()[0] != "glibc":
        raise RuntimeError("For musl use an explicit linux-musl-x64 or linux-musl-arm64 target")
    return TARGETS[f"{system}-{cpu}"]


def select(name=None):
    if name is None:
        return host()
    if name not in TARGETS:
        raise ValueError(f"Unknown target {name!r}. Choose from {', '.join(TARGETS)}")
    return TARGETS[name]


def executable(name, env):
    path = shutil.which(name, path=env.get("PATH"))
    if not path:
        raise RuntimeError(f"Missing {name}. See docs/build.md for toolchain setup.")
    return str(Path(path).absolute())


def environment():
    env = dict(os.environ, BLOOD_CPU="generic")
    # Keg-only LLVM installations are common on macOS. Respect explicit overrides.
    brew = shutil.which("brew")
    if brew and sys.platform == "darwin":
        opt = Path(brew).parent.parent / "opt"
        for formula in ("llvm@22", "llvm"):
            folder = opt / formula / "bin"
            if (folder / "llvm-ar").is_file():
                env.setdefault("BLOOD_LLVM_BIN", str(folder))
                break
    if folder := env.get("BLOOD_LLVM_BIN"):
        env["PATH"] = folder + os.pathsep + env["PATH"]
    return env


def blood(env):
    local = ROOT / ".tools" / "blood" / ("blood.exe" if os.name == "nt" else "blood")
    default = str(local) if local.is_file() else "blood"
    return executable(env.get("BLOOD") or default, env)


def _run(args, env):
    subprocess.run(args, check=True, env=env, cwd=ROOT)


def _windows_driver(t, env, work, zig):
    # Blood invokes BLOOD_CC both to lower LLVM IR and to link its object list.
    clang = executable(env.get("BLOOD_CC") or "clang", env)
    marker = work / "windows_fp.obj"
    _run([zig, "build-obj", TOOLS / "windows_fp.zig", "-target", f"{t.cpu}-windows-gnu",
          "-O", "ReleaseSmall", f"-femit-bin={marker}"], env)
    driver = work / "clang"
    command = shlex.join([sys.executable, str(TOOLS / "windows_link.py")])
    driver.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    driver.chmod(0o700)
    env.update(BLOOD_CC=str(driver), HEMERA_CLANG=clang, HEMERA_ZIG=zig,
               HEMERA_WINDOWS_ARCH=t.cpu, HEMERA_FP_OBJECT=str(marker))


def validate_binary(data, t):
    """Reject a host library relabeled as another OS, architecture or libc."""
    arm = t.cpu == "aarch64"
    if len(data) < 64:
        raise ValueError(f"Truncated {t.library}")
    if t.system == "linux":
        # Little-endian ELF64 shared object, with the appropriate runtime.
        valid = (data[:6] == b"\x7fELF\x02\x01" and
                 struct.unpack_from("<HH", data, 16) == (3, 183 if arm else 62) and
                 (b"libc.so\0" if t.musl else b"libc.so.6\0") in data)
    elif t.system == "macos":
        valid = (data[:4] == b"\xcf\xfa\xed\xfe" and
                 struct.unpack_from("<I", data, 4)[0] == (0x100000c if arm else 0x1000007) and
                 struct.unpack_from("<I", data, 12)[0] == 6)
    else:
        pe = struct.unpack_from("<I", data, 60)[0]
        valid = (data[:2] == b"MZ" and pe + 26 <= len(data) and data[pe:pe+4] == b"PE\0\0"
                 and struct.unpack_from("<H", data, pe+4)[0] == (0xaa64 if arm else 0x8664)
                 and struct.unpack_from("<H", data, pe+22)[0] & 0x2000
                 and struct.unpack_from("<H", data, pe+24)[0] == 0x20b)
    if not valid:
        raise ValueError(f"Library format, architecture or runtime does not match {t.name}")


def compile_library(destination, cross=None):
    t = select(cross)
    if t.system == "macos" and sys.platform != "darwin":
        raise RuntimeError("macOS targets require a Mac with the Apple SDK")
    env = environment()
    compiler = blood(env)
    destination = Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep target outputs separate, and only replace a library after validation.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".hm-") as tmp:
        work = Path(tmp)
        lib = work / t.library
        args = [compiler, "build", ".", "--release"]
        if cross:
            args += ["--target", t.blood_target]
        if t.system == "macos":
            env["MACOSX_DEPLOYMENT_TARGET"] = "15.0"
            if t.cpu == "x86_64":
                args += ["--lto", "full"]
        if cross and t.system == "linux":
            zig = executable(env.get("ZIG", "zig"), env)
            archive = work / "libhemera.a"
            _run([*args, "--emit", "staticlib", "--lto", "off", "-o", archive], env)
            abi = "musl" if t.musl else "gnu.2.28"
            _run([zig, "cc", "-target", f"{t.cpu}-linux-{abi}", "-shared", "-O2", "-s",
                  "-Wl,--whole-archive", archive, "-Wl,--no-whole-archive",
                  "-lm", "-ldl", "-lpthread", "-Wl,--no-undefined", "-o", lib], env)
        else:
            if t.system == "windows" and os.name != "nt":
                _windows_driver(t, env, work, executable(env.get("ZIG", "zig"), env))
                args += ["--lto", "off"]
            _run([*args, "--emit", "cdylib", "-o", lib], env)
        validate_binary(lib.read_bytes(), t)
        lib.replace(destination)


def doctor():
    env = environment()
    print(f"Python {platform.python_version()} ({sys.executable})", flush=True)
    for name, program, flag in (
        ("Blood", None, "--version"), ("Zig", env.get("ZIG", "zig"), "version"),
        ("Clang", env.get("BLOOD_CC", "clang"), "--version"),
        ("LLVM archiver", "llvm-ar", "--version"), ("LLVM inspector", "llvm-readobj", "--version"),
    ):
        try:
            path = blood(env) if program is None else executable(program, env)
            version = subprocess.check_output([path, flag], text=True).splitlines()[0]
            print(f"{name}: {path} ({version})")
        except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            print(f"{name}: {exc}")
    print("Wheel targets:", " ".join(TARGETS))


def clean_local():
    """Remove only files emitted by native, inplace and lib-*."""
    demo = "hemera.exe" if os.name == "nt" else "hemera"
    files = {ROOT / "build" / demo}
    for t in TARGETS.values():
        files.add(ROOT / "hemera" / t.library)
        files.add(ROOT / "build" / t.name / t.library)
    for path in files:
        path.unlink(missing_ok=True)
