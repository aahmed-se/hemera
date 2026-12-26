"""Train a tiny causal decoder on one text window without reading back each update."""
import argparse
import math
from pathlib import Path
from random import Random

import hemera as hm


def train(device: str = "cpu", steps: int = 12, length: int = 24):
    """Deliberately overfit one sample to check the entire training path."""
    if not 2 <= length <= 256 or steps < 1:
        raise ValueError("Expected 2 to 256 tokens and at least one step")
    text = Path(__file__).with_name("train.txt").read_text(encoding="utf-8")[:length+1]
    vocab = sorted(set(text))
    tokens = [vocab.index(c) for c in text]
    width = 16
    rng = Random(17)

    with hm.Stream(device) as s:
        def matrix(m, n):
            return s.parameter(hm.tensor([[rng.gauss(0., 0.12) for _ in range(n)] for _ in range(m)]))

        def one_hot(ids):
            return s.upload(hm.tensor([[float(i == j) for j in range(len(vocab))] for i in ids]))

        indices, targets = one_hot(tokens[:-1]), one_hot(tokens[1:])
        mask = s.upload(hm.tensor([[0. if j <= i else -10000. for j in range(length)] for i in range(length)]))
        table, positions = matrix(len(vocab), width), matrix(length, width)
        query, key, value = (matrix(width, width) for _ in range(3))
        up, down = matrix(width, 2*width), matrix(2*width, width)
        opt = hm.optim.AdamW([table, positions, query, key, value, up, down], lr=0.025)

        def objective():
            x = indices @ table + positions
            scores = (x @ query).matmul(x @ key, transpose_right=True)
            probs = (scores * (1 / math.sqrt(width)) + mask).softmax()
            hidden = x + probs @ (x @ value)
            hidden = hidden + (hidden @ up).silu() @ down
            logits = hidden.matmul(table, transpose_right=True)
            return hm.nn.cross_entropy(logits, targets)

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
    parser.add_argument("--length", type=int, default=24)
    args = parser.parse_args()
    start, end, stats = train(args.device, args.steps, args.length)
    print(f"{args.device}  {args.steps} updates  loss {start:.6f} -> {end:.6f} nats/token")
    print(f"Training downloads 0  Final scalar downloads {stats.downloads}  Buffer reuses {stats.reuses}")
