"""Collective snapshots on a shared filesystem, with one model and rank-local slots."""
import hashlib
import json
from pathlib import Path

from ._files import atomic_write, unique_keys
from .distributed import _configuration


def _index(directory, group):
    index = json.loads((directory / "index.json").read_bytes(), object_pairs_hook=unique_keys)
    if (not isinstance(index, dict) or index.get("version") != 1 or
            type(index.get("bank")) is not int or index["bank"] not in (0, 1) or
            not isinstance(index.get("sha256"), list) or len(index["sha256"]) != group.world_size or
            any(not isinstance(h, str) or len(h) != 64 for h in index["sha256"])):
        raise ValueError("Invalid distributed checkpoint or different world size")
    return index


def _part(directory, bank, rank):
    return directory / f"bank-{bank}-rank-{rank}.safetensors"


def save(trainer, path):
    directory, group = Path(path), trainer.group
    directory.mkdir(exist_ok=True, parents=True)
    # Only overwrite the inactive bank. A failed writer cannot replace the last good index.
    bank = 0
    if (directory / "index.json").exists():
        bank = 1 - _index(directory, group)["bank"]
    group.barrier(tag="save", layout=[bank, trainer.step, trainer.epoch, trainer.batch, trainer.tokens,
                                      _configuration(trainer.model, trainer.optimizer),
                                      trainer.scaler.state_dict() if trainer.scaler else None])
    part = _part(directory, bank, group.rank)
    trainer._write_snapshot(part, weights=group.rank == 0)
    with part.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    checksums = group.all_gather(digest, tag="checkpoint hashes")
    if group.rank == 0:
        with atomic_write(directory / "index.json", binary=False) as f:
            json.dump(dict(version=1, bank=bank, sha256=checksums), f, indent=2)
    group.barrier(tag="checkpoint published")


def read(trainer, path):
    directory, group = Path(path), trainer.group
    snapshot = index = None
    failure = None
    try:
        index = _index(directory, group)
        part = _part(directory, index["bank"], group.rank)
        snapshot = trainer._read_snapshot(part, weights=group.rank == 0, checksum=index["sha256"][group.rank])
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
        failure = str(exc)
    # No rank installs any state if another rank found an invalid part.
    errors = group.all_gather(failure, tag="validate checkpoint")
    for rank, message in enumerate(errors):
        if message is not None:
            raise ValueError(f"Invalid distributed checkpoint on rank {rank}: {message}")
    assert snapshot is not None and index is not None
    _, fresh, scale, _, cursor = snapshot
    group.barrier(tag="restore", layout=[index, cursor, _configuration(trainer.model, fresh),
                                         scale.state_dict() if scale else None])
    return snapshot
