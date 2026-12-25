"""Fit a tiny stripe classifier, restore the optimizer, and finish the next epoch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
import sys

import hemera as hm
from hemera import nn, Tensor


def classifier():
    return nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(),
                         nn.MaxPool2d(2), nn.Flatten(), nn.Linear(16, 2))


@hm.check_shapes
def train_batch[B](model, optimizer, x: Tensor[B, Literal[1], Literal[4], Literal[4]],
                    labels: Tensor[B]) -> Tensor[()]:
    optimizer.zero_grad()
    loss = nn.cross_entropy(model(x), labels)
    loss.backward()
    optimizer.step()
    return loss


def main():
    hm.manual_seed(13)
    labels = [i % 2 for i in range(16)]
    images = [[[[float((row if y else col) == 1 + i // 2 % 2) for col in range(4)]
                for row in range(4)]] for i, y in enumerate(labels)]
    loader = hm.DataLoader(hm.TensorDataset(images, labels), 4, shuffle=True, seed=23)
    model = classifier()
    opt = hm.optim.Adam(model.parameters(), lr=0.03)
    with TemporaryDirectory() as directory:
        path = Path(directory, "stripe-model.json")
        for epoch in range(12):
            losses = [train_batch(model, opt, x, y).item() for x, y in loader]
            if epoch in (0, 5, 11):
                print(f"epoch {epoch + 1:2}   loss {sum(losses) / len(losses):.5f}")
            if epoch == 5:
                hm.save_checkpoint(path, model, opt, epoch=epoch + 1)
                model = classifier()
                opt = hm.optim.Adam(model.parameters())
                loader.set_epoch(hm.load_checkpoint(path, model, opt))
    with hm.no_grad():
        scores = model(hm.tensor(images)).tolist()
    hits = sum(int(row[1] > row[0]) == y for row, y in zip(scores, labels))
    print(f"Training accuracy {hits}/{len(scores)}")
    assert hits == len(scores)


if __name__ == "__main__":
    with hm.backend(sys.argv[1] if len(sys.argv) > 1 else "reference"):
        main()
