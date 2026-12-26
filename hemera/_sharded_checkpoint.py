"""SafeTensors training shards with a single, atomically published manifest."""

from array import array
import hashlib
import json
import math
from pathlib import Path

from ._files import atomic_write, mapped_file, unique_keys
from .checkpoint import _install, _optimizer_record
from .dtypes import float32
from .optim import Adam, MuonWithAdamW
from .resident import ResidentLM
from .safetensors import _index, save_safetensors
from .tensor import _rng, from_buffer


_FORMAT = "hemera.resident.shards.v1"


def _manifest(path):
    record = json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
    if (
        not isinstance(record, dict)
        or record.get("format") != _FORMAT
        or type(record.get("bank")) is not int
        or record["bank"] not in (0, 1)
        or not isinstance(record.get("sha256"), list)
        or not 1 <= len(record["sha256"]) <= 64
        or any(not isinstance(h, str) or len(h) != 64 for h in record["sha256"])
    ):
        raise ValueError("Invalid resident shard manifest")
    return record


def _file(root, bank, rank):
    return root / f"resident-{bank}-{rank:02d}.safetensors"


def _slots(opt, names):
    if isinstance(opt, MuonWithAdamW):
        yield from _slots(opt.muon, names)
        yield from _slots(opt.adamw, names)
        return
    for p in opt.params:
        name = names[p]
        if isinstance(opt, Adam):
            if p in opt.moments:
                a, b, _ = opt.moments[p]
                yield a, "first." + name, p
                yield b, "second." + name, p
        elif p in opt.velocity:
            yield opt.velocity[p], "velocity." + name, p


def _save_part(path, items):
    # Only one rank's weights and slots need to be on the host at a time.
    tensors = {name: value.cpu() for name, value in items.items()}
    if any(not all(map(math.isfinite, t._read())) for t in tensors.values()):
        raise ValueError("Checkpoints require finite float32 values")
    save_safetensors(tensors, path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_sharded_checkpoint(path, model: ResidentLM, optimizer=None, *, epoch=0, metadata=None):
    """Write one file per owning stream. A failed save leaves the old bank usable."""
    if not isinstance(model, ResidentLM):
        raise TypeError("Expected a resident or sharded decoder")
    if type(epoch) is not int or epoch < 0 or (metadata is not None and not isinstance(metadata, dict)):
        raise ValueError("Expected a nonnegative step and optional metadata dictionary")
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    index = root / "index.json"
    bank = 1 - _manifest(index)["bank"] if index.exists() else 0
    names = {p: name for name, p in model.named_parameters()}
    parts = {s: {} for s in getattr(model, "streams", (model.stream,))}
    for p, name in names.items():
        parts[p._stream]["weight." + name] = p
    record: dict = dict(
        format=_FORMAT,
        bank=bank,
        epoch=epoch,
        metadata=metadata,
        decoder_config=model.config.to_dict(),
        adapter=model.adapter_metadata(),
        rng_state=_rng.getstate(),
    )
    if optimizer is not None:
        if set(optimizer.params) != set(names):
            raise ValueError("Expected an optimizer for this model")
        keys = {}
        for slot, key, p in _slots(optimizer, names):
            if slot._stream is not p._stream or slot.shape != p.shape:
                raise ValueError("Invalid optimizer slot placement")
            parts[p._stream][key] = slot
            keys[slot] = key
        record["optimizer"] = _optimizer_record(model, optimizer, store=keys.__getitem__)
    record["sha256"] = [_save_part(_file(root, bank, i), items) for i, items in enumerate(parts.values())]
    with atomic_write(index, binary=False) as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))


def _expected_slots(group):
    if not isinstance(group, dict):
        raise ValueError("Invalid optimizer metadata")
    if group.get("kind") == "MuonWithAdamW":
        yield from _expected_slots(group.get("muon"))
        yield from _expected_slots(group.get("adamw"))
        return
    names, slots = group.get("names"), group.get("slots")
    if not isinstance(names, list) or not isinstance(slots, list) or len(names) != len(slots):
        raise ValueError("Invalid optimizer names or slots")
    for name, slot in zip(names, slots, strict=True):
        if not isinstance(name, str):
            raise ValueError("Invalid parameter name")
        if slot is None:
            continue
        if group.get("kind") in ("Adam", "AdamW"):
            if (
                not isinstance(slot, list)
                or len(slot) != 3
                or slot[:2] != ["first." + name, "second." + name]
            ):
                raise ValueError("Invalid moment references")
            yield from slot[:2]
        else:
            if slot != "velocity." + name:
                raise ValueError("Invalid velocity reference")
            yield slot


def load_sharded_checkpoint(path, model: ResidentLM, optimizer=None, *, expected_metadata=None):
    """Validate the entire snapshot, then place each tensor with its current owner."""
    if not isinstance(model, ResidentLM):
        raise TypeError("Expected a resident or sharded decoder")
    root = Path(path)
    record = _manifest(root / "index.json")
    if (
        record.get("decoder_config") != model.config.to_dict()
        or record.get("adapter") != model.adapter_metadata()
        or type(record.get("epoch")) is not int
        or record["epoch"] < 0
        or "rng_state" not in record
    ):
        raise ValueError("Incompatible decoder, adapter base or checkpoint state")
    if expected_metadata is not None and expected_metadata != record.get("metadata"):
        raise ValueError("Checkpoint metadata does not match the requested training run")
    params = dict(model.named_parameters())
    expected = {"weight." + name for name in params}
    if "optimizer" in record:
        expected.update(_expected_slots(record["optimizer"]))
    tensors = {}
    for rank, digest in enumerate(record["sha256"]):
        # Validate and borrow from the very same map, even across atomic replacement.
        view = memoryview(mapped_file(_file(root, record["bank"], rank)))
        if hashlib.sha256(view).hexdigest() != digest:
            raise ValueError(f"Checkpoint checksum differs for shard {rank}")
        entries, _ = _index(view)
        for key, (shape, dtype, start, end) in entries.items():
            name = key.partition(".")[2]
            if (
                key not in expected
                or name not in params
                or dtype != float32
                or shape != params[name].shape
                or "weight." + name not in entries
            ):
                raise ValueError(f"Unexpected, duplicate or misplaced checkpoint tensor {key}")
            expected.remove(key)
            value = from_buffer(view[start:end], shape=shape, dtype=dtype, copy=False)
            if not all(map(math.isfinite, value._read())):
                raise ValueError("Checkpoints require finite float32 values")
            tensors[key] = value
    if expected:
        raise ValueError("Missing sharded checkpoint tensors")

    def read(key, n):
        t = tensors[key]
        if t.numel() != n:
            raise ValueError("Invalid optimizer slot length")
        return array("f", t._read())

    state = {k: tensors["weight." + k] for k in params}
    return _install(state, record, model, optimizer, expected_metadata, read=read)
