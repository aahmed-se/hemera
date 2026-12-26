"""Versioned JSON training checkpoints and Safetensors model weights."""
from array import array
from copy import copy
import json
import math
import random
from pathlib import Path

from ._files import atomic_write
from .safetensors import load_safetensors, save_safetensors
from . import dtypes as dt
from .optim import Adam, AdamW, Muon, MuonWithAdamW, SGD
from .nn import AdapterLM, CausalLM, HybridLM
from .resident import ResidentLM
from .tensor import Tensor, _shape, _leaf, _rng


def _records(state):
    result = []
    for name, t in state.items():
        if not isinstance(name, str) or not name or not isinstance(t, Tensor):
            raise ValueError("Expected named tensors")
        entry = {"name": name, "shape": list(t.shape), "values": t._read().tolist()}
        if t.dtype != dt.float32:
            entry["dtype"] = str(t.dtype)
        result.append(entry)
    return result


def _write(path, record):
    if any("dtype" in entry for entry in record["tensors"]):
        record["version"] = 2
    with atomic_write(path, binary=False) as stream:
        json.dump(record, stream, allow_nan=False, separators=(",", ":"))


def _floats(values, n):
    if not isinstance(values, list) or len(values) != n or any(type(v) not in (int, float) for v in values):
        raise ValueError("Invalid float buffer")
    data = array("f", values)
    if not all(map(math.isfinite, data)):
        raise ValueError("Checkpoints require finite float32 values")
    return data


def _read(path):
    with open(path, encoding="utf-8") as file:
        record = json.load(file)
    if not isinstance(record, dict) or record.get("version") not in (1, 2) or not isinstance(record.get("tensors"), list):
        raise ValueError("Unsupported Hemera checkpoint")
    state = {}
    for entry in record["tensors"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("shape"), list):
            raise ValueError("Malformed checkpoint entry")
        name = entry.get("name")
        if not isinstance(name, str) or not name or name in state:
            raise ValueError("Invalid or duplicate parameter name")
        if any(type(dim) is not int for dim in entry["shape"]):
            raise ValueError("Invalid tensor dimensions")
        shape = _shape(entry["shape"])
        if record["version"] == 1 and "dtype" in entry:
            raise ValueError("Version 1 only supports float32")
        dtype = dt.DType(entry.get("dtype", "float32"))
        values = entry.get("values")
        if dtype.is_floating_point:
            data = _floats(values, math.prod(shape))
        else:
            if not isinstance(values, list) or len(values) != math.prod(shape) or any(type(i) is not int for i in values):
                raise ValueError("Malformed integer data")
            data = values
        state[name] = _leaf(shape, dt.encode(data, dtype), dtype=dtype)
    return state, record


def save(state, path):
    """Save a named tensor mapping, such as model.state_dict()."""
    if Path(path).suffix.lower() == ".safetensors":
        return save_safetensors(state, path)
    _write(path, {"version": 1, "tensors": _records(state)})


def load(path):
    """Load independent tensors from a model or training checkpoint."""
    if Path(path).suffix.lower() == ".safetensors":
        return load_safetensors(path, copy=True)
    return _read(path)[0]


def _names(model, optimizer):
    names = {p: key for key, p in model.named_parameters()}
    if any(p not in names for p in optimizer.params):
        raise ValueError("Optimizer contains parameters outside the model")
    return [names[p] for p in optimizer.params]


def _optimizer_record(model, optimizer, *, store=lambda values: values.tolist()):
    optimizer._validate()
    options: dict[str, object]
    if isinstance(optimizer, MuonWithAdamW):
        return dict(kind=type(optimizer).__name__, names=_names(model, optimizer), ratio=optimizer._ratio,
                    muon=_optimizer_record(model, optimizer.muon, store=store),
                    adamw=_optimizer_record(model, optimizer.adamw, store=store))
    if isinstance(optimizer, Adam):
        options = dict(lr=optimizer.lr, betas=optimizer.betas, eps=optimizer.eps)
        if isinstance(optimizer, AdamW):
            options["weight_decay"] = optimizer.weight_decay
        slots = []
        for p in optimizer.params:
            state = optimizer.moments.get(p)
            slots.append(None if state is None else [store(state[0]), store(state[1]), state[2]])
    elif isinstance(optimizer, (SGD, Muon)):
        options = dict(lr=optimizer.lr, momentum=optimizer.momentum)
        if isinstance(optimizer, Muon):
            options.update(nesterov=optimizer.nesterov, ns_steps=optimizer.ns_steps, eps=optimizer.eps,
                           weight_decay=optimizer.weight_decay, adjust_lr_fn=optimizer.adjust_lr_fn)
        slots = [store(optimizer.velocity[p]) if p in optimizer.velocity else None for p in optimizer.params]
    else:
        raise TypeError("Unsupported optimizer")
    return dict(kind=type(optimizer).__name__, options=options, slots=slots, names=_names(model, optimizer))


def save_checkpoint(path, model, optimizer=None, *, epoch=0, metadata=None):
    """Store weights, optional optimizer state, next epoch and JSON run metadata."""
    if Path(path).suffix.lower() == ".safetensors":
        raise ValueError("Use save() for Safetensors weights. Training checkpoints require JSON")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Expected a nonnegative integer epoch")
    record = {"version": 1, "tensors": _records(model.state_dict()), "epoch": epoch}
    if isinstance(model, (CausalLM, HybridLM, ResidentLM)):
        record["decoder_config"] = model.config.to_dict()
    if isinstance(model, (AdapterLM, ResidentLM)) and model.adapter_metadata() is not None:
        record["adapter"] = model.adapter_metadata()
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise TypeError("Checkpoint metadata must be a dictionary")
        record["metadata"] = metadata
    record["rng_state"] = _rng.getstate()
    if optimizer is not None:
        if isinstance(model, ResidentLM):
            record["optimizer"] = _optimizer_record(model, optimizer, store=lambda slot: slot.cpu()._read().tolist())
        else:
            record["optimizer"] = _optimizer_record(model, optimizer)
    _write(path, record)


def _restore_optimizer(record, model, optimizer, *, read=_floats):
    if (not isinstance(record, dict) or record.get("kind") != type(optimizer).__name__
            or record.get("names") != _names(model, optimizer)):
        raise ValueError("Optimizer type or parameter order mismatch")
    if isinstance(optimizer, MuonWithAdamW):
        fresh = copy(optimizer)
        muon = _restore_optimizer(record.get("muon"), model, optimizer.muon, read=read)
        adamw = _restore_optimizer(record.get("adamw"), model, optimizer.adamw, read=read)
        if not isinstance(muon, Muon) or not isinstance(adamw, AdamW):
            raise ValueError("Invalid optimizer groups")
        fresh.muon, fresh.adamw = muon, adamw
        ratio = record.get("ratio")
        if isinstance(ratio, bool) or not isinstance(ratio, (float, int)) or not 0 <= ratio < math.inf:
            raise ValueError("Invalid saved Muon learning rate ratio")
        fresh._ratio = ratio
        fresh._validate()
        return fresh
    slots = record.get("slots")
    if not isinstance(slots, list) or len(slots) != len(optimizer.params):
        raise ValueError("Invalid optimizer state")
    try:
        fresh = type(optimizer)(optimizer.params, **record["options"])
    except (TypeError, KeyError) as exc:
        raise ValueError("Invalid optimizer configuration") from exc
    for p, slot in zip(fresh.params, slots):
        if slot is None:
            continue
        n = p.numel()
        if isinstance(fresh, Adam):
            if (not isinstance(slot, list) or len(slot) != 3 or type(slot[2]) is not int
                    or not 0 < slot[2] < 2**64 - 1):
                raise ValueError("Invalid Adam state")
            second = read(slot[1], n)
            if any(v < 0 for v in second):
                raise ValueError("Negative Adam second moment")
            first = read(slot[0], n)
            if isinstance(model, ResidentLM):
                first = p._stream.upload(_leaf(p.shape, first))
                second = p._stream.upload(_leaf(p.shape, second))
            fresh.moments[p] = [first, second, slot[2]]
        elif isinstance(fresh, (SGD, Muon)):
            velocity = read(slot, n)
            if isinstance(model, ResidentLM):
                velocity = p._stream.upload(_leaf(p.shape, velocity))
            fresh.velocity[p] = velocity
    return fresh


def load_checkpoint(path, model, optimizer=None, *, expected_metadata=None):
    """Validate before mutating either object. Return the saved epoch."""
    if Path(path).suffix.lower() == ".safetensors":
        raise ValueError("Use load() for Safetensors weights. Training checkpoints require JSON")
    state, record = _read(path)
    return _install(state, record, model, optimizer, expected_metadata)


def _install(state, record, model, optimizer, expected_metadata, *, read=_floats):
    if expected_metadata is not None and record.get("metadata") != expected_metadata:
        raise ValueError("Checkpoint metadata does not match the requested training run")
    if "decoder_config" in record and (
            not isinstance(model, (CausalLM, HybridLM, ResidentLM)) or model.config.to_dict() != record["decoder_config"]):
        raise ValueError("Decoder configuration does not match the training checkpoint")
    if record.get("adapter") != (model.adapter_metadata() if isinstance(model, (AdapterLM, ResidentLM)) else None):
        raise ValueError("Adapter configuration or base weights differ")
    epoch = record.get("epoch", 0)
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Invalid checkpoint epoch")
    fresh = None
    if optimizer is not None:
        fresh = _restore_optimizer(record.get("optimizer"), model, optimizer, read=read)
    rng = None
    if "rng_state" in record:
        try:
            version, data, cached = record["rng_state"]
            if cached is not None and (type(cached) not in (float, int) or not math.isfinite(cached)):
                raise ValueError("Invalid cached normal")
            rng = random.Random()
            rng.setstate((version, tuple(data), cached))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid checkpoint random state") from exc
    model.load_state_dict(state)
    if rng is not None:
        _rng.setstate(rng.getstate())
    if fresh is not None:
        optimizer.__dict__.update(vars(fresh))
    return epoch
