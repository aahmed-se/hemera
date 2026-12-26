"""Reload a CPU export and reproduce the saved validation probe without optimizer state."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import hemera as hm
from .train_indexed import _probe, digest, read


def verify(root: Path):
    report = read(root / "result.json")
    plan = read(root / "plan.json")
    if report["plan"] != plan or digest(root / "model.safetensors") != report.get("export_sha256"):
        raise ValueError("Missing or changed export or training plan")
    if any(d != "cpu" for d in report["devices"]):
        raise ValueError("Exact replay of the validation probe requires a CPU export")
    if (
        digest(root / "tokenizer.json") != plan["tokenizer_sha256"]
        or digest(root / "validation.hmt") != plan["cache"]["validation"]
    ):
        raise ValueError("Changed tokenizer or validation cache")
    cfg = hm.nn.DecoderConfig(**plan["config"])
    settings = plan["settings"]
    valid = hm.TokenDataset(
        root / "validation.hmt",
        context_length=cfg.context_length,
        batch_size=settings["batch_size"],
        pack=settings["pack"],
        seed=settings["seed"],
    )
    with ExitStack() as stack:
        storage = settings.get("activation_dtype", "float32")
        state = hm.load(root / "model.safetensors")
        if "tensor_ranks" in plan:
            ranks = plan["tensor_ranks"]
            if (type(ranks) is not int or ranks < 2 or not report["devices"]
                    or len(report["devices"]) % ranks or len(report["devices"]) // ranks > cfg.layers):
                raise ValueError("Inconsistent tensor-parallel rank count")
            hm.plan_tensor_parallel(cfg, ranks)
            streams = [stack.enter_context(hm.Stream("cpu")) for _ in range(ranks)]
            base = hm.nn.CausalLM(cfg)
            base.load_state_dict(state)
            net = hm.TensorParallelLM(base, streams, activation_dtype=storage)
        else:
            stream = stack.enter_context(hm.Stream("cpu"))
            net = hm.ResidentLM(hm.nn.CausalLM(cfg), stream, activation_dtype=storage)
            net.load_state_dict(state)
        probe = _probe(net, valid)
        if probe != report["logits_sha256"]:
            raise ValueError("Validation logits differ from training export")
    return dict(verified=True, step=report["completed_steps"], logits_sha256=probe)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    try:
        print(json.dumps(verify(p.parse_args(argv).run), indent=2))
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
