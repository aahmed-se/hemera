"""Three-class classification with a train/test split and a model checkpoint."""
import random
import hemera as hm
from hemera import nn


def dataset(count, seed):
    rng = random.Random(seed)
    examples = []
    for label, (cx, cy) in enumerate([(-2, -1), (2, -1), (0, 2)]):
        for _ in range(count):
            examples.append(([rng.gauss(cx, .45), rng.gauss(cy, .45)], label))
    rng.shuffle(examples)
    return hm.tensor([x for x, _ in examples]), [y for _, y in examples]


def model():
    return nn.Sequential(nn.Linear(2, 12), nn.ReLU(), nn.Linear(12, 3))


def main():
    hm.manual_seed(12)
    train, labels = dataset(24, 7)
    test, expected = dataset(10, 8)
    net = model()
    opt = hm.optim.Adam(net.parameters(), lr=0.03)
    for epoch in range(70):
        opt.zero_grad()
        loss = nn.cross_entropy(net(train), labels)
        loss.backward()
        opt.step()
        if epoch in (0, 19, 39, 69):
            print(f"epoch {epoch+1:2d}   cross entropy {loss.item():.5f}")

    # State dictionaries contain independent snapshots, including biases.
    restored = model()
    restored.load_state_dict(net.state_dict())
    with hm.no_grad():
        pred = restored(test).softmax().tolist()
    correct = sum(max(range(len(p)), key=p.__getitem__) == y for p, y in zip(pred, expected))
    print(f"Held-out synthetic examples correct   {correct}/{len(expected)}")
    assert correct >= 27


if __name__ == "__main__":
    main()
