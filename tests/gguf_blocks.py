"""Optional independent GGML block checks. Run gguf-py in a separate interpreter."""

import argparse
from array import array
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


# Byte positions of the FP16 scales in each reference block.
_FIELDS = {
    2: [0],
    3: [0, 2],
    6: [0],
    7: [0, 2],
    8: [0],
    10: [80, 82],
    11: [108],
    12: [0, 2],
    13: [0, 2],
    14: [208],
}
_ROWS = 53


def reference(root):
    import gguf
    import numpy as np

    random = np.random.default_rng(41)
    for key, scales in _FIELDS.items():
        kind = gguf.GGMLQuantizationType(key)
        _, stride = gguf.GGML_QUANT_SIZES[kind]
        raw = random.integers(0, 256, (_ROWS, 7 * stride), dtype=np.uint8)
        for offset in scales:
            values = random.uniform(-0.5, 0.5, (_ROWS * 7, 1)).astype(np.float16)
            raw.reshape(-1, stride)[:, offset : offset + 2] = values.view(np.uint8)
        (root / f"{key}.raw").write_bytes(raw.tobytes())
        (root / f"{key}.ref").write_bytes(gguf.quants.dequantize(raw, kind).tobytes())


def compare(root):
    from hemera import _native

    total = 0
    for kind in _FIELDS:
        codes = bytearray((root / f"{kind}.raw").read_bytes())
        expected = array("f", (root / f"{kind}.ref").read_bytes())
        cols = len(expected) // _ROWS
        for left, right in [(0, 0), (7, 12), (9, 3)]:
            actual = _native.gguf_rows(kind, left, cols - left - right, codes, _ROWS)
            subset = array("f")
            for i in range(_ROWS):
                subset.extend(expected[i * cols + left : (i + 1) * cols - right])
            if actual != subset:
                raise AssertionError(f"Different GGML values for type {kind} with trims {left}, {right}")
        total += len(expected)
    print(f"{len(_FIELDS)} formats, {total:,} values and two partial windows per format matched exactly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference-python", type=Path)
    mode.add_argument("--reference-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference_output:
        reference(args.reference_output)
    else:
        with TemporaryDirectory() as tmp:
            subprocess.run([args.reference_python, Path(__file__), "--reference-output", tmp], check=True)
            compare(Path(tmp))
