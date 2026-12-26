"""Compare sparse Blood routing against a dense PyTorch computation."""
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def oracle():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    results = []
    for case in json.load(sys.stdin):
        x, router, *weights = [torch.tensor(v, requires_grad=True) for v in case["inputs"]]
        valid = torch.tensor(case["valid"])[:, None]
        k = case["k"]
        logits = x @ router.T
        indices = logits.topk(k, dim=-1).indices
        selected = torch.zeros_like(logits).scatter_(1, indices, 1.)
        counts = (selected * valid).sum(0)
        probs = logits.softmax(-1)
        gates = probs * selected
        if k > 1:
            gates = gates / gates.sum(-1, keepdim=True)
        output = torch.zeros_like(x)
        for i in range(len(weights) // 3):
            a, b, c = weights[3*i:3*i+3]
            expert = (F.silu(x @ a.T) * (x @ b.T)) @ c.T
            output = output + (expert * gates[:, i:i+1] if i < router.shape[0] else expert)
        balance = router.shape[0] * ((probs * valid).sum(0) * counts).sum() / (valid.sum()**2 * k)
        z = (logits.logsumexp(-1).square() * valid[:, 0]).sum() / valid.sum()
        loss = output.square().mean() + 0.01 * balance + 0.001 * z
        loss.backward()
        results.append([p.detach().reshape(-1).tolist() for p in
                        (output, indices, counts, balance, z, loss, x.grad, router.grad, *(w.grad for w in weights))])
    print(json.dumps([torch.__version__, results]))


def check():
    import hemera as hm
    cases = []
    for k in (1, 2, 4):
        hm.manual_seed(41 + k)
        layer = hm.nn.MoE(8, 12, hm.nn.MoEConfig(top_k=k, shared_experts=1))
        x = hm.randn(23, 8)
        cases.append(dict(k=k, inputs=[p.tolist() for p in (x, *layer.parameters())],
                          valid=[float(i % 5 != 0) for i in range(23)]))
    data = subprocess.check_output([os.environ.get("TORCH_PYTHON", sys.executable),
                                    str(Path(__file__).resolve()), "--oracle"],
                                   input=json.dumps(cases), text=True)
    version, expected = json.loads(data)
    runs = [(backend, None) for backend in hm.available_backends()]
    for device in ("cpu", "metal", "webgpu"):
        if device == "cpu" or device in hm.available_backends():
            runs.append(("reference", ("cpu", device)))
    if len(hm.webgpu.adapters()) >= 2:
        runs.append(("reference", ("webgpu:0", "webgpu:1")))
    for backend, devices, compiled in [(b, d, flag) for b, d in runs for flag in (False, True)]:
        worst, n = 0., 0
        compilation = hm.GraphCompiler().activate() if compiled else nullcontext()
        with hm.backend(backend), compilation:
            for case, references in zip(cases, expected, strict=True):
                hm.manual_seed(41 + case["k"])
                layer = hm.nn.MoE(8, 12, hm.nn.MoEConfig(top_k=case["k"], shared_experts=1))
                x = hm.tensor(case["inputs"][0], requires_grad=True)
                with hm.ExpertParallel(layer, devices) if devices else nullcontext():
                    out, routes = layer.forward_with_routing(x, valid=hm.tensor(case["valid"]))
                    loss = out.square().mean() + routes.auxiliary_loss
                    loss.backward()
                    values = (out, routes.indices, routes.counts, routes.balance, routes.z_loss,
                              loss, x.grad, *(p.grad for p in layer.parameters()))
                    for value, ref in zip(values, references, strict=True):
                        for a, b in zip(value._read(), ref, strict=True):
                            if not math.isclose(a, b, rel_tol=3e-5, abs_tol=2e-5):
                                raise AssertionError((backend, case["k"], a, b))
                            worst = max(worst, abs(a - b))
                        n += 1
        mode = "compiled" if compiled else "eager"
        print(f"{mode} {devices or backend} passed {n} comparisons with PyTorch {version}, max absolute error {worst:.3g}")


if __name__ == "__main__":
    oracle() if sys.argv[1:] == ["--oracle"] else check()
