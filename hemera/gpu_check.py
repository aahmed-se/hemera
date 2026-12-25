"""Verify a WebGPU device against Blood's CPU reference with a small decoder."""
import argparse
import math

import hemera as hm


def _step(model, inputs, targets):
    loss = model.loss(inputs, targets).backward_and_item()
    params = list(model.parameters())
    norm = hm.nn.clip_grad_norm_(params, 1.0)
    hm.optim.AdamW(params, lr=0.001, eps=1e-5).step()
    values = [loss, norm]
    for p in params:
        values.extend(p.grad._read())
        values.extend(p._read())
    return values


def check(backend="nvidia", device=0):
    hm.manual_seed(31)
    cfg = hm.nn.DecoderConfig(vocab_size=12, width=8, heads=2, kv_heads=1, layers=1, hidden=16)
    state = hm.nn.CausalLM(cfg).state_dict()
    x, y = hm.tensor([[1, 2, 3, 4]]), hm.tensor([[2, 3, 4, 5]])
    with hm.backend(backend, device=device):
        info = hm.webgpu.adapters(backend)[device]
        print(f"Adapter {device}   {info['device']}   {info['backend_type']}   vendor {info['vendor_id']:#06x}")
        for mixed in (False, True):
            with hm.autocast(enabled=mixed):
                model = hm.nn.CausalLM(cfg)
                model.load_state_dict(state)
                with hm.backend("reference"):
                    expected = _step(model, x, y)
                model.load_state_dict(state)
                actual = _step(model, x, y)
            tolerance = 5e-4 if mixed else 3e-5
            for a, b in zip(actual, expected, strict=True):
                if not math.isfinite(a) or not math.isclose(a, b, abs_tol=tolerance, rel_tol=tolerance):
                    raise RuntimeError(f"Decoder mismatch. Expected {b}, got {a}")
            error = max(abs(a - b) for a, b in zip(actual, expected))
            print(f"{'FP16' if mixed else 'FP32'} inputs   loss {actual[0]:.6f}   max absolute error {error:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="nvidia", choices=("webgpu", "vulkan", "nvidia"))
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()
    try:
        check(args.backend, args.device_index)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
