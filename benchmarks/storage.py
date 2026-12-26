"""Measure Python construction only. No NumPy or torch dependency."""
from array import array
import random
import statistics
import time

import hemera as hm


def run(rows, cols):
    data = array("f", range(rows * cols))
    view = memoryview(data).cast("B").cast("f", (rows, cols))
    cases = {
        "list conversion": (lambda: hm.tensor(view.tolist()), 1),
        "tensor(buffer)": (lambda: hm.tensor(view), 100),
        "borrowed": (lambda: hm.from_buffer(view, copy=False), 100),
    }
    for call, _ in cases.values():
        x = call()
        if x.shape != view.shape or memoryview(x).tobytes() != data.tobytes():
            raise ValueError("Input shape or values changed")
    rng = random.Random(97)
    results = {name: [] for name in cases}
    for i in range(-2, 11):
        order = list(cases)
        rng.shuffle(order)
        for name in order:
            call, count = cases[name]
            start = time.perf_counter_ns()
            for _ in range(count):
                call()
            us = (time.perf_counter_ns() - start) / (count * 1000)
            if i >= 0:
                results[name].append(us)
    for name, samples in results.items():
        print(f"{rows:3} × {cols:3}   {name:16}  {statistics.median(samples):10.2f} µs")


if __name__ == "__main__":
    run(32, 128)
    run(128, 512)
