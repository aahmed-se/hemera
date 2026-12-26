"""Check FP32 updates and quantify rounding differences from torch.optim.Muon."""
from contextlib import nullcontext
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys


def cases():
    rng = random.Random(3721)
    for shape, nesterov, rule in product(((3, 7), (7, 3), (5, 5)), (True, False),
                                         ("original", "match_rms_adamw")):
        def values():
            return [[rng.uniform(-1, 1) for _ in range(shape[1])] for _ in range(shape[0])]
        yield values(), [values() for _ in range(4)], dict(
            lr=0.02, momentum=0.95, nesterov=nesterov, weight_decay=0.01, adjust_lr_fn=rule)


def oracle():
    import torch
    torch.set_num_threads(1)
    outputs = []
    for initial, grads, opts in cases():
        weight = torch.tensor(initial)
        m, n = weight.shape
        lr = opts["lr"]
        scale = (math.sqrt(max(1, m / n)) if opts["adjust_lr_fn"] == "original"
                 else 0.2 * math.sqrt(max(m, n)))
        velocity = torch.zeros_like(weight)
        native = weight.clone()
        muon = torch.optim.Muon([native], **opts)
        aux = torch.tensor([0.7, -0.1])
        adam = torch.optim.AdamW([aux], lr=0.003, betas=(0.9, 0.95), weight_decay=0.01)
        for grad in grads:
            g = torch.tensor(grad)
            native.grad, aux.grad = g.clone(), g[0, :2].clone()
            muon.step()
            adam.step()
            velocity.lerp_(g, 1 - opts["momentum"])
            direction = g.lerp(velocity, opts["momentum"]) if opts["nesterov"] else velocity
            x = direction / torch.linalg.vector_norm(direction).clamp_min(1e-7)
            if m > n:
                x = x.T
            for _ in range(5):
                gram = x @ x.T
                poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                x = torch.addmm(x, poly, x, beta=3.4445)
            weight.mul_(1 - lr * opts["weight_decay"]).add_(x.T if m > n else x, alpha=-lr * scale)
            outputs.append([t.flatten().tolist() for t in (weight, aux, native)])
    print(json.dumps((torch.__version__, outputs)))


def check(hm, mode, expected):
    maxima = [0., 0., 0.]
    index = 0
    with (hm.Stream(mode) if mode else nullcontext()) as s:
        def param(data):
            return s.parameter(hm.tensor(data)) if s else hm.tensor(data, requires_grad=True)

        def seed(data):
            return s.upload(hm.tensor(data)) if s else hm.tensor(data)

        for initial, grads, options in cases():
            a, b = param(initial), param([0.7, -0.1])
            opt = hm.optim.MuonWithAdamW([a], [b], muon_lr=options.pop("lr"), **options)
            for g in grads:
                opt.zero_grad()
                a.backward(seed(g))
                b.backward(seed(g[0][:2]))
                opt.step()
                actual = [t.cpu().reshape((t.numel(),)).tolist() for t in (a, b)]
                for i, (values, target, limit) in enumerate(zip((*actual, actual[0]), expected[index],
                                                               (2e-5, 2e-6, 0.005), strict=True)):
                    for x, y in zip(values, target, strict=True):
                        if not abs(x - y) <= limit:
                            raise AssertionError((mode, index, i, x, y))
                        maxima[i] = max(maxima[i], abs(x - y))
                index += 1
    assert index == len(expected)
    print(f"{mode or hm.get_backend()}   {index} updates   FP32 max {maxima[0]:.3g}   "
          f"AdamW max {maxima[1]:.3g}   torch.optim.Muon max {maxima[2]:.3g}")


def main():
    import hemera as hm
    python = os.environ.get("TORCH_PYTHON", sys.executable)
    data = subprocess.check_output([python, str(Path(__file__).resolve()), "--oracle"], text=True)
    version, expected = json.loads(data)
    print("PyTorch", version)
    for mode in ("reference", "parallel", "accelerate"):
        if mode in hm.available_backends():
            with hm.backend(mode):
                check(hm, None, expected)
    for mode in ["cpu", *(d for d in ("metal", "webgpu") if d in hm.available_backends())]:
        check(hm, mode, expected)


if __name__ == "__main__":
    oracle() if sys.argv[1:] == ["--oracle"] else main()
