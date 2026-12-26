"""Fit a linear map with on-device matrix products and SGD."""
import argparse
import hemera as hm


@hm.check_shapes(x=hm.Shape("B K", device="$gpu"), teacher=hm.Shape("K N", device="$gpu"),
                 weight=hm.Shape("K N", device="$gpu"), error=hm.Shape("B N", device="$gpu"))
def update(x: hm.DeviceTensor, teacher: hm.DeviceTensor, weight: hm.DeviceTensor, error: hm.DeviceTensor):
    error.addmm_(x, weight, beta=0.0)
    error.addmm_(x, teacher, alpha=-1.0)
    weight.addmm_(x, error, transpose_left=True, alpha=-0.125)


def fit(steps=30, backend="metal"):

    # Rows of x are orthogonal up to a scale. For 1/2 ||xW - xT||²,
    # dW = xᵀ (xW - xT). Only the final weights cross back to the host.
    with (hm.upload(hm.tensor([[1, 1], [1, -1]]), backend) as x,
          hm.upload(hm.tensor([[2, -1], [3, 1]]), backend) as teacher,
          hm.upload(hm.zeros(2, 2), backend) as weight,
          hm.upload(hm.zeros(2, 2), backend) as error):
        for _ in range(steps):
            update(x, teacher, weight, error)
        return weight.cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["metal", "webgpu", "vulkan", "nvidia"], default="metal")
    print("Learned weights", fit(backend=parser.parse_args().backend).tolist())
