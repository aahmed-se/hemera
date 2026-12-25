"""Fit a linear map with on-device matrix products and SGD."""
import argparse
import hemera as hm


def fit(steps=30, backend="metal"):
    def upload(data):
        if backend == "metal":
            return hm.metal.tensor(data)
        return hm.webgpu.tensor(data, backend=backend)

    # Rows of x are orthogonal up to a scale. For 1/2 ||xW - xT||²,
    # dW = xᵀ (xW - xT). Only the final weights cross back to the host.
    with (upload([[1, 1], [1, -1]]) as x,
          upload([[2, -1], [3, 1]]) as teacher,
          upload(hm.zeros(2, 2)) as weight,
          upload(hm.zeros(2, 2)) as error):
        for _ in range(steps):
            error.addmm_(x, weight, beta=0.0)
            error.addmm_(x, teacher, alpha=-1.0)
            weight.addmm_(x, error, transpose_left=True, alpha=-0.125)
        return weight.cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["metal", "webgpu", "vulkan", "nvidia"], default="metal")
    print("Learned weights", fit(backend=parser.parse_args().backend).tolist())
