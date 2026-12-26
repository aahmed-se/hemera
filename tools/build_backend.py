"""PEP 517 wheel builder using Blood plus the Python standard library."""
import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import tomllib
from zipfile import ZipFile, ZIP_DEFLATED

if __package__:
    from . import build_targets as targets
else:
    import build_targets as targets

ROOT = targets.ROOT
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
DIST = PROJECT["name"].replace("-", "_")
VERSION = PROJECT["version"]
if sys.version_info < (3, 15):
    raise RuntimeError("Building Hemera requires Python 3.15 or newer")


def target(cross=None):
    t = targets.select(cross)
    return t.library, t.tag


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    cross = (config_settings or {}).get("target")
    libname, host = target(cross)
    tag = f"py315-none-{host}"
    base = f"{DIST}-{VERSION}"
    info = f"{base}.dist-info"
    name = f"{base}-{tag}.whl"
    destination = Path(wheel_directory)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        lib = Path(temp) / libname
        targets.compile_library(lib, cross)
        files = {p.relative_to(ROOT).as_posix(): p.read_bytes()
                 for p in sorted((ROOT / "hemera").rglob("*.py"))}
        files["hemera/py.typed"] = b""
        files["hemera/matmul.wgsl"] = (ROOT / "hemera" / "matmul.wgsl").read_bytes()
        files[f"hemera/{libname}"] = lib.read_bytes()
        urls = "".join(f"Project-URL: {label}, {url}\n" for label, url in PROJECT["urls"].items())
        licenses = "".join(f"License-File: {name}\n" for name in PROJECT["license-files"])
        for license_file in PROJECT["license-files"]:
            files[f"{info}/licenses/{license_file}"] = (ROOT / license_file).read_bytes()
        files[f"{info}/METADATA"] = (
            f"Metadata-Version: 2.4\nName: {PROJECT['name']}\nVersion: {VERSION}\n"
            f"Summary: {PROJECT['description']}\n"
            f"License-Expression: {PROJECT['license']}\n{licenses}{urls}"
            f"Requires-Python: {PROJECT['requires-python']}\nProvides-Extra: webgpu\n"
            f"Requires-Dist: {PROJECT['optional-dependencies']['webgpu'][0]}; extra == 'webgpu'\n"
            "Description-Content-Type: text/markdown\n\n"
            + (ROOT / PROJECT["readme"]).read_text(encoding="utf-8")
        ).encode()
        files[f"{info}/WHEEL"] = (
            f"Wheel-Version: 1.0\nGenerator: hemera\nRoot-Is-Purelib: false\nTag: {tag}\n"
        ).encode()
        record = io.StringIO()
        rows = csv.writer(record, lineterminator="\n")
        for path, data in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.writerow([path, "sha256=" + digest, len(data)])
        rows.writerow([f"{info}/RECORD", "", ""])
        files[f"{info}/RECORD"] = record.getvalue().encode()
        with tempfile.TemporaryDirectory(dir=destination) as staging:
            path = Path(staging) / name
            with ZipFile(path, "w", compression=ZIP_DEFLATED) as wheel:
                for member, data in files.items():
                    wheel.writestr(member, data)
            path.replace(destination / name)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--inplace", action="store_true", help="Compile for local tests and examples")
    action.add_argument("--library", action="store_true", help="Build a shared library in the output directory")
    action.add_argument("--doctor", action="store_true", help="Report available build tools")
    parser.add_argument("--target", choices=targets.TARGETS, help="Explicit target, default is the current host")
    parser.add_argument("--out", default="dist", help="Wheel or library directory")
    args = parser.parse_args()
    if args.doctor:
        targets.doctor()
        return
    if args.inplace and args.target:
        parser.error("Cross builds cannot replace the local Python library")
    if args.inplace or args.library:
        folder = ROOT / "hemera" if args.inplace else Path(args.out)
        path = folder / targets.select(args.target).library
        targets.compile_library(path, args.target)
    else:
        path = Path(args.out) / build_wheel(args.out, {"target": args.target})
    print(path)


if __name__ == "__main__":
    main()
