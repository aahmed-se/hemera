"""Check online attention and mixed products against an independent PyTorch process."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def oracle():
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    torch.set_num_threads(1)
    data = json.load(sys.stdin)
    results = []
    for causal in (False, True):
        q, k, v = [torch.tensor(x, requires_grad=True) for x in data["qkv"]]
        keep = ~torch.tensor(data["mask"])[:, None, None, :]
        if causal:
            keep = keep & torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).tril()
        y = scaled_dot_product_attention(q, k, v, attn_mask=keep)
        y.backward(torch.tensor(data["dy"]))
        results.append([t.flatten().tolist() for t in (y, q.grad, k.grad, v.grad)])
    for dtype in (torch.float16, torch.bfloat16):
        # Round operands once. Differentiate the FP32 arithmetic on those values.
        a, b = [torch.tensor(x).to(dtype).float().requires_grad_() for x in data["ab"]]
        y = a @ b
        y.backward(torch.tensor(data["dc"]))
        results.append([t.flatten().tolist() for t in (y, a.grad, b.grad)])
    print(json.dumps((torch.__version__, results), allow_nan=False))


def check():
    import hemera as hm

    hm.manual_seed(109)
    data = dict(qkv=[hm.randn(*shape).tolist() for shape in
                     ((2, 2, 73, 8), (2, 1, 131, 8), (2, 1, 131, 5))],
                mask=[[i % 7 == 0 for i in range(131)], [True] * 131],
                dy=hm.randn(2, 2, 73, 5).tolist(),
                ab=[hm.randn(17, 13).tolist(), hm.randn(13, 11).tolist()],
                dc=hm.randn(17, 11).tolist())
    ref = subprocess.check_output([os.environ.get("TORCH_PYTHON", sys.executable),
                                   str(Path(__file__).resolve()), "--oracle"],
                                  input=json.dumps(data), text=True)
    version, expected = json.loads(ref)
    for backend in hm.available_backends():
        results = []
        with hm.backend(backend):
            for causal in (False, True):
                q, k, v = [hm.tensor(x, requires_grad=True) for x in data["qkv"]]
                y = hm.nn.scaled_dot_product_attention(
                    q, k, v, is_causal=causal, key_padding_mask=hm.tensor(data["mask"], dtype=hm.bool),
                    implementation="online")
                y.backward(hm.tensor(data["dy"]))
                results.append((y, q.grad, k.grad, v.grad))
            for dtype in (hm.float16, hm.bfloat16):
                a, b = [hm.tensor(x, requires_grad=True) for x in data["ab"]]
                with hm.autocast(dtype):
                    y = a @ b
                y.backward(hm.tensor(data["dc"]))
                results.append((y, a.grad, b.grad))
            worst, count = 0., 0
            for group, refs in zip(results, expected, strict=True):
                for tensor, values in zip(group, refs, strict=True):
                    for x, r in zip(tensor._read(), values, strict=True):
                        if not math.isclose(x, r, abs_tol=2e-5, rel_tol=2e-5):
                            raise AssertionError((backend, count, x, r))
                        worst = max(worst, abs(x - r))
                    count += 1
        print(f"{backend} passed {count} comparisons with PyTorch {version}, max absolute error {worst:.3g}")


if __name__ == "__main__":
    oracle() if "--oracle" in sys.argv else check()
