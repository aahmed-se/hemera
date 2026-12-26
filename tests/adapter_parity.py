"""Optional independent CPU quantization + LoRA reference using a separate PyTorch install."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def oracle():
    import torch
    torch.set_num_threads(1)
    d = json.load(sys.stdin)
    w = torch.tensor(d["w"])
    groups = torch.nn.functional.pad(w, (0, -w.size(1) % 5)).reshape(w.size(0), -1, 5)
    scales = groups.abs().amax(-1, keepdim=True)
    norm = groups / scales.masked_fill(scales == 0, 1)
    table = torch.tensor([-1., -.696192801, -.525073051, -.394917488, -.284441382, -.184773430,
                          -.091050036, 0., .079580300, .160930201, .246112302, .337915242,
                          .440709829, .562617004, .722956836, 1.])
    results = []
    for kind in ("float32", "int8", "int4", "nf4"):
        if kind == "nf4":
            decoded = table[(norm[..., None] - table).abs().argmin(-1)]
        else:
            level = 127 if kind == "int8" else 7
            decoded = (norm * level).round() / level
        weight = w if kind == "float32" else (decoded * scales).flatten(1)[:, :w.size(1)]
        x, a, b = [torch.tensor(d[key], requires_grad=True) for key in ("x", "a", "b")]
        y = x @ weight.T + (x @ a.T @ b.T) * (5 / 3)
        y.backward(torch.tensor(d["dy"]))
        results.append([t.flatten().tolist() for t in (weight, y, x.grad, a.grad, b.grad)])
    print(json.dumps((str(torch.__version__), results)))


def check():
    import hemera as hm
    hm.manual_seed(318)
    data = {k: hm.randn(*shape).tolist() for k, shape in
            dict(w=(7, 13), x=(2, 4, 13), a=(3, 13), b=(7, 3), dy=(2, 4, 7)).items()}
    data["w"][0][:5] = [0.] * 5
    version, expected = json.loads(subprocess.check_output(
        [os.environ.get("TORCH_PYTHON", sys.executable), str(Path(__file__).resolve()), "--oracle"],
        input=json.dumps(data), text=True))
    for backend in ("reference", "parallel", "accelerate"):
        if backend not in hm.available_backends():
            continue
        worst = 0.
        with hm.backend(backend):
            for kind, results in zip((None, "int8", "int4", "nf4"), expected, strict=True):
                layer = hm.nn.Linear(13, 7, bias=False)
                layer.load_state_dict({"weight": hm.tensor(data["w"])})
                base = layer if kind is None else hm.nn.QuantizedLinear.from_linear(layer, kind, block_size=5)
                model = hm.nn.LoRALinear(base, rank=3, alpha=5)
                model.load_state_dict({"lora_a": hm.tensor(data["a"]), "lora_b": hm.tensor(data["b"])})
                x = hm.tensor(data["x"], requires_grad=True)
                y = model(x)
                y.backward(hm.tensor(data["dy"]))
                w = base.weight if kind is None else base.weight.dequantize()
                actual = (w, y, x.grad, model.lora_a.grad, model.lora_b.grad)
                for t, ref in zip(actual, results, strict=True):
                    for u, v in zip(t._read(), ref, strict=True):
                        if not math.isclose(u, v, rel_tol=2e-5, abs_tol=2e-5):
                            raise AssertionError((backend, kind, u, v))
                        worst = max(worst, abs(u - v))
        print(f"{backend} passed 20 comparisons with PyTorch {version}, max absolute error {worst:.3g}")


if __name__ == "__main__":
    oracle() if "--oracle" in sys.argv else check()
