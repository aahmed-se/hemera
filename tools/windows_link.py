"""Blood 0.0.22 compiler driver for Windows cross builds on a POSIX host.

Keep the compiler's original COFF objects, export directives and resource
file. Replace only the final MSVC SDK link with Zig's MinGW/UCRT link.
"""
import os
from pathlib import Path
import sys


def main(args):
    clang = os.environ["HEMERA_CLANG"]
    if "-shared" not in args:
        os.execv(clang, [clang, *args])
    arch = os.environ["HEMERA_WINDOWS_ARCH"]
    response = [arg for arg in args if arg.startswith("@")]
    if (f"--target={arch}-pc-windows-msvc" not in args or len(response) != 1
            or "-o" not in args):
        sys.exit("Unexpected Blood Windows link command. Check the pinned Blood version.")
    # New dependencies must be mapped deliberately, never silently discarded.
    known = {"-lkernel32", "-lsynchronization", "-lbcrypt", "-lws2_32",
             "-llegacy_stdio_definitions", "-lmsvcrt", "-lucrt", "-lvcruntime"}
    extra = {a for a in args if a.startswith("-l")} - known
    if extra:
        sys.exit(f"Unmapped Windows libraries: {sorted(extra)}")
    dest = args[args.index("-o") + 1]
    zig = os.environ["HEMERA_ZIG"]
    marker = Path(os.environ["HEMERA_FP_OBJECT"])
    os.execv(zig, [zig, "cc", "-target", f"{arch}-windows-gnu", "-O2", "-s",
                   "-shared", *response, str(marker), "-lkernel32",
                   "-lapi-ms-win-core-synch-l1-2-0", "-lbcrypt", "-lws2_32", "-o", dest])


if __name__ == "__main__":
    main(sys.argv[1:])
