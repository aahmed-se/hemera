"""Run the Python suite outside the checkout with only the built wheel installed."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import venv

from build_backend import DIST, VERSION, targets


def verify_install(directory, target):
    host = targets.host()
    if target is not None and target != host.name:
        raise ValueError(f"Wheel execution requires a matching host ({host.name})")
    wheel = directory.resolve() / f"{DIST}-{VERSION}-py315-none-{host.tag}.whl"
    with tempfile.TemporaryDirectory(prefix="hemera-test-") as tmp:
        root = Path(tmp)
        venv.create(root / "env", with_pip=True)
        python = root / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env = dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1")
        for folder in ("tests", "examples", "mini_gpt"):
            shutil.copytree(targets.ROOT / folder, root / folder,
                            ignore=shutil.ignore_patterns("native", "__pycache__"))
        subprocess.run([python, "-m", "pip", "install", "--no-index", "--no-deps", wheel],
                       env=env, cwd=root, check=True)
        subprocess.run([python, "-B", "-m", "unittest", "discover", "-s", "tests"],
                       env=env, cwd=root, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("dist"))
    parser.add_argument("--target", choices=targets.TARGETS)
    args = parser.parse_args()
    verify_install(args.directory, args.target)
