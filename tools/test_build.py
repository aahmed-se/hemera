"""Fast negative checks for wheel assembly and platform selection."""
import io
import unittest
from zipfile import ZipFile

import build_targets as targets
from check_wheels import check_record


class BuildTests(unittest.TestCase):
    def test_platforms(self):
        matrix = {name: t.tag for name, t in targets.TARGETS.items()}
        self.assertEqual(matrix, {
            "linux-x64": "linux_x86_64", "linux-arm64": "linux_aarch64",
            "linux-musl-x64": "musllinux_1_2_x86_64", "linux-musl-arm64": "musllinux_1_2_aarch64",
            "macos-x64": "macosx_15_0_x86_64", "macos-arm64": "macosx_15_0_arm64",
            "windows-x64": "win_amd64", "windows-arm64": "win_arm64",
        })
        with self.assertRaises(ValueError):
            targets.select("linux-unsupported")

    def test_foreign_arch_or_libc_fails(self):
        header = bytearray(64)
        header[:6] = b"\x7fELF\x02\x01"
        header[16:20] = b"\x03\x00\x3e\x00"
        data = header + b"libc.so.6\0"
        targets.validate_binary(data, targets.select("linux-x64"))
        for name in ("linux-arm64", "linux-musl-x64", "windows-x64", "macos-x64"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                targets.validate_binary(data, targets.select(name))

    def test_bad_record_rejected(self):
        with ZipFile(io.BytesIO(), "w") as wheel:
            wheel.writestr("hemera/__init__.py", "data")
            wheel.writestr("RECORD", "hemera/__init__.py,sha256=wrong,4\nRECORD,,\n")
            with self.assertRaisesRegex(ValueError, "Incorrect RECORD"):
                check_record(wheel, "RECORD")


if __name__ == "__main__":
    unittest.main()
