"""Interleave CPU configurations to check sensitivity to threads and evaluation mode."""
import json
from pathlib import Path
import random
import statistics
import time
import numpy as np
from .compare import Runner, check_models, examples, hm, timed, torch

def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the parity checks stay active")
    data = examples()
    default = torch.get_num_threads()
    pytorch = Runner("cpu", data)
    portable = Runner("reference", data)
    cases = {"cpu": (pytorch, default), "one": (pytorch, 1), "reference": (portable, default)}
    if "accelerate" in hm.available_backends():
        cases["accelerate"] = (Runner("accelerate", data), default)
    fast = cases.get("accelerate", cases["reference"])[0]
    parity = check_models([case[0] for name, case in cases.items() if name != "one"])
    expected = pytorch.generate()
    rng = random.Random(23)
    out = {"default_threads": default, "warmups": 2, "rounds": 11, "parity": parity, "measurements": {}}
    for job in ("train", "generate", "validate"):
        entries = cases.copy()
        if job == "generate":
            entries["cpu_last"] = (pytorch, default)
            entries["one_last"] = (pytorch, 1)
        if job == "validate":
            entries["graph"] = (fast, default)
        out["measurements"][job] = rows = {key:{"ms":[]} for key in entries}
        for i in range(-2, 11):
            order = list(entries)
            rng.shuffle(order)
            for name in order:
                engine, threads = entries[name]
                if torch.get_num_threads() != threads:
                    torch.set_num_threads(threads)
                with engine.context():
                    if job == "train":
                        engine.reset()
                        call = engine.epoch
                    elif job == "generate":
                        call = (lambda: engine.generate(last_only=True)) if name.endswith("_last") else engine.generate
                    elif name == "graph":
                        call = lambda: engine.validation(True)
                    else:
                        call = engine.validation
                    time.sleep(0.04)
                    ms, value = timed(engine, call, 1)
                    if job == "validate":
                        assert abs(value - parity["cpu"]["validation"]) < 1e-5
                    elif job == "train":
                        assert np.isfinite(value)
                    else:
                        assert value == expected, f"{name} generated different tokens"
                    if i >= 0:
                        rows[name]["ms"].append(ms)
        for name, row in rows.items():
            row["median_ms"] = statistics.median(row["ms"])
            row["q1_ms"], row["q3_ms"] = np.percentile(row["ms"], [25, 75]).tolist()
            print(job, name, row["median_ms"], row["q1_ms"], row["q3_ms"], flush=True)
    torch.set_num_threads(default)
    Path("cpu_control.json").write_text(json.dumps(out, indent=2) + "\n")

if __name__ == "__main__":
    main()
