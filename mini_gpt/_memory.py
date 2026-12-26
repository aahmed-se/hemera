"""Shared flags for local inference examples."""

import argparse
from typing import Literal, TypedDict


class MemoryOptions(TypedDict):
    memory_budget: int | str | None
    offload: int | Literal["auto"]
    sliding_window: int | None
    reserve_tokens: int | None
    staging_bytes: str | int


def _offload(value):
    if value == "auto":
        return value
    if not value.isdecimal():
        raise argparse.ArgumentTypeError("Expected auto or a nonnegative number of CPU layers")
    return int(value)


def memory_args(parser):
    parser.add_argument("--kv-dtype", choices=("float32", "float16", "int8", "int4"), default="float32")
    parser.add_argument("--memory-budget", help="Persistent device bytes including KV, e.g. 2GiB")
    parser.add_argument("--offload", type=_offload, default=0, help="auto or a number of leading CPU layers")
    parser.add_argument(
        "--sliding-window", type=int, help="Last N tokens per attention query, including itself"
    )
    parser.add_argument("--reserve-tokens", type=int, help="Total KV token capacity to use for planning")
    parser.add_argument("--staging-bytes", help="Maximum mapped WebGPU write size, e.g. 4MiB")


def memory_options(args) -> MemoryOptions:
    return MemoryOptions(
        memory_budget=getattr(args, "memory_budget", None),
        offload=getattr(args, "offload", 0),
        sliding_window=getattr(args, "sliding_window", None),
        reserve_tokens=getattr(args, "reserve_tokens", None),
        staging_bytes=getattr(args, "staging_bytes", None) or 4 << 20,
    )
