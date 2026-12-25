"""Check a batched model's Jacobian, then fit binary labels with SGD."""
import hemera as hm
from hemera import nn


def main():
    hm.manual_seed(7)
    x = hm.tensor([[[-2, -1], [1, 2]], [[-1, -2], [2, 1]]])
    target = hm.tensor([[[0], [1]], [[0], [1]]])
    model = nn.Linear(2, 1)
    criterion = nn.BCEWithLogitsLoss()

    def objective(weight, bias):
        return criterion(x @ weight.T + bias, target)

    hm.gradcheck(objective, (model.weight, model.bias))
    optimizer = hm.optim.SGD(model.parameters(), lr=0.1, momentum=0.8)
    for step in range(61):
        optimizer.zero_grad()
        loss = criterion(model(x), target)
        if step % 20 == 0:
            print(f"step {step:2}   BCE {loss.item():.6f}")
        loss.backward()
        optimizer.step()
    with hm.no_grad():
        print("Predictions", model(x).sigmoid().tolist())


if __name__ == "__main__":
    main()
