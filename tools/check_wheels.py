"""Check packaged binaries and wheel contents without running foreign code."""
import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile

from build_backend import DIST, PROJECT, VERSION, targets


def check_exports(data, t):
    env = targets.environment()
    native = targets.ROOT / "native"
    required = {"blood_last_trap_msg", "blood_last_trap_code", "blood_thread_enter",
                "blood_thread_leave", "blood_cdylib_last_trap"}
    for path in native.rglob("*.blood"):
        required.update(re.findall(r'@export\("(hm_\w+)"\)', path.read_text(encoding="utf-8")))
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / t.library
        binary.write_bytes(data)

        def inspect(tool, *args):
            return subprocess.check_output([targets.executable(tool, env), *args, binary],
                                           env=env, text=True)

        if t.system == "windows":
            exports = set(re.findall(r"Name: (\w+)", inspect("llvm-readobj", "--coff-exports")))
        elif t.system == "macos":
            exports = {s.removeprefix("_") for s in inspect("llvm-nm", "-gjU").splitlines()}
        else:
            exports = set(inspect("llvm-nm", "-D", "-gjU").splitlines())
            deps = inspect("llvm-readelf", "--needed-libs").splitlines()
            runtime = "libc.so" if t.musl else "libc.so.6"
            if runtime not in {line.strip() for line in deps}:
                raise ValueError(f"{t.name} missing dependency {runtime}")
    if missing := required - exports:
        raise ValueError(f"{t.name} missing ABI exports {sorted(missing)}")
    return len(required)


def check_record(wheel, record):
    names = wheel.namelist()
    rows = list(csv.reader(io.StringIO(wheel.read(record).decode("utf-8"))))
    if len(names) != len(set(names)) or sorted(names) != sorted(row[0] for row in rows):
        raise ValueError("RECORD and wheel members differ or contain duplicates")
    for name, digest, size in rows:
        if name == record:
            if digest or size:
                raise ValueError("RECORD must not hash itself")
            continue
        data = wheel.read(name)
        actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if digest != "sha256=" + actual or size != str(len(data)):
            raise ValueError(f"Incorrect RECORD entry for {name}")


def verify(directory, t):
    tag = f"py315-none-{t.tag}"
    base = f"{DIST}-{VERSION}"
    info = f"{base}.dist-info"
    path = directory / f"{base}-{tag}.whl"
    with ZipFile(path) as wheel:
        check_record(wheel, f"{info}/RECORD")
        metadata = BytesParser().parsebytes(wheel.read(f"{info}/METADATA"))
        wheel_info = BytesParser().parsebytes(wheel.read(f"{info}/WHEEL"))
        if (metadata["Name"] != PROJECT["name"] or metadata["Version"] != VERSION
                or metadata["License-Expression"] != PROJECT["license"]
                or metadata.get_all("License-File") != PROJECT["license-files"]
                or any(wheel.read(f"{info}/licenses/{name}") != (targets.ROOT / name).read_bytes()
                       for name in PROJECT["license-files"])
                or metadata["Requires-Python"] != PROJECT["requires-python"]
                or wheel_info.get_all("Tag") != [tag] or wheel_info["Root-Is-Purelib"] != "false"):
            raise ValueError(f"{path} has inconsistent metadata")
        native = [f for f in wheel.namelist() if f.endswith((".dll", ".so", ".dylib"))]
        if native != [f"hemera/{t.library}"]:
            raise ValueError(f"{path} has invalid native contents {native}")
        for filename in ("hemera/__init__.py", "hemera/_native.py", "hemera/planning.py", "hemera/devices.py",
                         "hemera/_gguf_gpu.py", "hemera/_web_gguf.py",
                         "hemera/gguf.py", "hemera/models.py", "hemera/hf_tokenizer.py",
                         "hemera/streams.py", "hemera/_reverse.py", "hemera/_kernels.py",
                         "hemera/matmul.wgsl", "hemera/py.typed"):
            wheel.getinfo(filename)
        data = wheel.read(native[0])
    targets.validate_binary(data, t)
    count = check_exports(data, t)
    print(f"OK  {path.name}  ({count} ABI exports)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("dist"))
    parser.add_argument("targets", nargs="+", choices=targets.TARGETS)
    args = parser.parse_args()
    for name in args.targets:
        verify(args.directory, targets.select(name))
