"""Double-buffer batches while a shared projection stays on one device."""
import argparse
from collections import deque

import hemera as hm


def project_batches(device: str, batches: int = 8):
    if batches < 2:
        raise ValueError("Expected at least two batches")
    results = []
    pending = deque()
    with hm.Stream(device, max_pending=12) as stream:
        weight = stream.upload(hm.ones(32, 16))
        inputs = [stream.upload(hm.zeros(8, 32)) for _ in range(2)]
        outputs = [stream.upload(hm.zeros(8, 16)) for _ in range(2)]
        for index in range(batches):
            slot = index % 2
            # A new upload waits for the previous product using this slot.
            inputs[slot].copy_(hm.ones(8, 32) * (index + 1))
            # Overwriting the output waits for its last download.
            outputs[slot].addmm_(inputs[slot], weight, beta=0.0)
            pending.append(outputs[slot].cpu_async())
            if len(pending) == 2:
                results.append(pending.popleft().wait())
        results.append(pending.popleft().wait())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, metal or a WebGPU selector such as nvidia:0")
    parser.add_argument("--batches", type=int, default=8)
    args = parser.parse_args()
    values = project_batches(args.device, args.batches)
    sums = [x.sum().item() for x in values]
    if sums != [4096 * (i + 1) for i in range(args.batches)]:
        raise RuntimeError("Pipeline results differ from the reference")
    print(f"{args.device} completed {len(values)} batches, final sum {sums[-1]:g}")
