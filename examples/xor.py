"""Run with python3 -m examples.xor [reference|accelerate|metal]."""
import sys
import hemera as hm
from hemera import nn


def train(name="reference"):
    hm.manual_seed(42)
    x = hm.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = hm.tensor([[0], [1], [1], [0]])
    net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
    opt = hm.optim.Adam(net.parameters(), lr=0.03)
    with hm.backend(name):
        for step in range(201):
            opt.zero_grad()
            loss = nn.mse_loss(net(x), y)
            if step % 50 == 0:
                print(f"{name:>10}   step {step:3d}   MSE {loss.item():.8f}")
            if step == 200:
                break
            loss.backward()
            opt.step()
        with hm.no_grad():
            predictions = net(x).tolist()
        print("Predictions", [round(row[0], 5) for row in predictions])
        assert loss.item() < 1e-4
    return net


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else "reference")
