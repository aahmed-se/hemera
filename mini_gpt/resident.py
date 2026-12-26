"""Train a tiny causal decoder on one text window without reading back each update."""
import argparse
from pathlib import Path
from random import Random

import hemera as hm


def train(device: str = "cpu", steps: int = 12, length: int = 24, *, optimizer: str = "adamw",
          precision: str = "float32"):
    """Deliberately overfit one sample to check the entire training path."""
    if not 2 <= length <= 256 or steps < 1:
        raise ValueError("Expected 2 to 256 tokens and at least one step")
    if precision not in ("float32", "float16", "bfloat16"):
        raise ValueError("Expected float32, float16 or bfloat16")
    text = Path(__file__).with_name("train.txt").read_text(encoding="utf-8")[:length+1]
    vocab = sorted(set(text))
    tokens = [vocab.index(c) for c in text]
    width = 16
    rng = Random(17)

    with (hm.Stream(device) as s,
          hm.autocast(precision if precision != "float32" else "float16", enabled=precision != "float32")):
        def matrix(m, n):
            return s.parameter(hm.tensor([[rng.gauss(0., 0.12) for _ in range(n)] for _ in range(m)]))

        indices = s.tokens(hm.tensor(tokens[:-1], dtype=hm.int32))
        targets = s.tokens(hm.tensor(tokens[1:], dtype=hm.int32))
        table = matrix(len(vocab), width)
        query, key, value, out = (matrix(width, width) for _ in range(4))
        gate, up, down = matrix(width, 2*width), matrix(width, 2*width), matrix(2*width, width)
        attn_gain, ffn_gain, final_gain = (s.parameter(hm.ones(width)) for _ in range(3))
        matrices = [query, key, value, out, gate, up, down]
        other = [table, attn_gain, ffn_gain, final_gain]
        if optimizer == "muon":
            opt = hm.optim.MuonWithAdamW(matrices, other, lr=0.025, muon_lr=0.02, betas=(0.9, 0.999))
        elif optimizer == "adamw":
            opt = hm.optim.AdamW([*matrices, *other], lr=0.025)
        else:
            raise ValueError("Expected adamw or muon")

        def objective():
            x = table.gather_rows(indices)
            norm = hm.nn.rms_norm(x, attn_gain)
            q = hm.nn.rotary_embedding(norm @ query)
            k = hm.nn.rotary_embedding(norm @ key)
            attended = hm.nn.scaled_dot_product_attention(q, k, norm @ value, is_causal=True)
            hidden = x + attended @ out
            norm = hm.nn.rms_norm(hidden, ffn_gain)
            hidden = hidden + hm.nn.swiglu(norm @ gate, norm @ up) @ down
            logits = hm.nn.rms_norm(hidden, final_gain).matmul(table, transpose_right=True)
            return hm.nn.token_cross_entropy(logits, targets)

        with hm.no_grad():
            initial = objective()
        for _ in range(steps):
            opt.zero_grad()
            loss = objective()
            loss.backward()
            opt.step()
        with hm.no_grad():
            final = objective()
        s.synchronize()
        if s.stats.downloads:
            raise RuntimeError("Unexpected download during training")
        start, end = initial.cpu().item(), final.cpu().item()
        return start, end, s.stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, metal, webgpu, vulkan:0 or nvidia:0")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--length", type=int, default=24)
    args = parser.parse_args()
    start, end, stats = train(args.device, args.steps, args.length, optimizer=args.optimizer, precision=args.precision)
    print(f"{args.device}  {args.optimizer}  {args.precision}  {args.steps} updates  loss {start:.6f} -> {end:.6f} nats/token")
    print(f"Training downloads 0  Final scalar downloads {stats.downloads}  Buffer reuses {stats.reuses}")
