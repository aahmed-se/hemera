"""Train a small causal transformer to predict the next digit in a cycle."""
import sys
from typing import Literal

import hemera as hm
from hemera import nn, Tensor


class CycleModel(nn.Module):
    def __init__(self):
        self.tokens = nn.Embedding(5, 8)
        self.positions = nn.Embedding(4, 8)
        self.block = nn.TransformerEncoderLayer(8, 2, dim_feedforward=16)
        self.head = nn.Linear(8, 5)

    @hm.check_shapes
    def forward[B, T](self, ids: Tensor[B, T]) -> Tensor[B, T, Literal[5]]:
        features = self.tokens(ids) + self.positions(list(range(ids.shape[1])))
        return self.head(self.block(features, is_causal=True))


def main():
    hm.manual_seed(31)
    model = CycleModel()
    opt = hm.optim.Adam(model.parameters(), lr=0.025)
    x = hm.tensor([[(i + j) % 5 for j in range(4)] for i in range(5)])
    y = [(i + j + 1) % 5 for i in range(5) for j in range(4)]
    for step in range(60):
        opt.zero_grad()
        logits = model(x).reshape(-1, 5)
        loss = nn.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        if step in (0, 29, 59):
            print(f"step {step + 1:2}   loss {loss.item():.5f}")
    with hm.no_grad():
        output = model(hm.tensor([[3, 4, 0, 1]])).tolist()[0]
    prediction = [row.index(max(row)) for row in output]
    print("Predictions", prediction)
    assert prediction == [4, 0, 1, 2]


if __name__ == "__main__":
    with hm.backend(sys.argv[1] if len(sys.argv) > 1 else "reference"):
        main()
