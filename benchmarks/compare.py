"""FP32 Hemera vs stock eager PyTorch on the bundled mini-GPT starter."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

import hemera as hm
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "mini_gpt"
DEMO = DATA / "hemera-mini.json"
CFG = hm.nn.DecoderConfig(**json.loads(DEMO.read_bytes())["decoder_config"])
ADAMW = dict(lr=0.008, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
PROMPT = list(b"The model takes a tensor")
STEPS, GENERATED, WIDTH = 20, 32, CFG.context_length


class TorchGPT(nn.Module):
    """Same decoder, with native RMSNorm, causal SDPA, SiLU and a tied output."""
    def __init__(self, weights, device, cfg=CFG):
        super().__init__()
        self.cfg = cfg
        self.weights = nn.ParameterList([nn.Parameter(torch.from_numpy(x).to(device))
                                         for x in weights.values()])
        self.p = dict(zip(weights.keys(), self.weights))
        d = self.cfg.width // self.cfg.heads
        freq = self.cfg.rope_base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
        phase = torch.outer(torch.arange(self.cfg.context_length, dtype=torch.float32), freq)
        self.cs, self.sn = phase.cos().to(device), phase.sin().to(device)

    def rotate(self, x, start=0):
        end = start + x.size(-2)
        cs, sn = self.cs[start:end], self.sn[start:end]
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * cs - b * sn, a * sn + b * cs), -1).flatten(-2)

    def forward(self, ids, *, last_only=False):
        batch, length = ids.shape
        d = self.cfg.width // self.cfg.heads
        p = self.p
        embed = p["embedding.weight"]
        x = F.embedding(ids, embed)
        for i in range(self.cfg.layers):
            prefix = f"blocks.{i}."
            a = prefix + "attention."
            h = F.rms_norm(x, (self.cfg.width,), p[prefix + "attn_norm.weight"], 1e-6)
            last = last_only and i == self.cfg.layers - 1
            query = h[:, -1:] if last else h
            q = F.linear(query, p[a + "q.weight"]).view(batch, query.size(1), self.cfg.heads, d).transpose(1, 2)
            k = F.linear(h, p[a + "k.weight"]).view(batch, length, self.cfg.kv_heads, d).transpose(1, 2)
            v = F.linear(h, p[a + "v.weight"]).view(batch, length, self.cfg.kv_heads, d).transpose(1, 2)
            # The final position sees the whole prefix. A one-row causal
            # mask would select only the first key.
            if last:
                x = x[:, -1:]
            y = F.scaled_dot_product_attention(self.rotate(q, length - 1 if last else 0), self.rotate(k), v,
                                               is_causal=not last, enable_gqa=True)
            y = y.transpose(1, 2).reshape(batch, query.size(1), self.cfg.width)
            x = x + F.dropout(F.linear(y, p[a + "out.weight"]), self.cfg.dropout, self.training)
            h = F.rms_norm(x, (self.cfg.width,), p[prefix + "ffn_norm.weight"], 1e-6)
            f = prefix + "ffn."
            h = F.silu(F.linear(h, p[f + "gate.weight"])) * F.linear(h, p[f + "up.weight"])
            x = x + F.dropout(F.linear(h, p[f + "down.weight"]), self.cfg.dropout, self.training)
        return F.linear(F.rms_norm(x, (self.cfg.width,), p["norm.weight"], 1e-6), embed)

    def loss(self, x, y):
        return F.cross_entropy(self(x).flatten(0, 1), y.flatten())


def examples():
    # Exactly the first starter epoch, before any timing starts.
    corpus = hm.ByteCorpus(DATA / "train.txt", context_length=WIDTH, batch_size=2, seed=13)
    train = [tuple(v.numpy().astype(np.int64) for v in corpus.batch(i)) for i in range(2 * STEPS)]
    text = np.frombuffer((DATA / "validation.txt").read_bytes(), dtype=np.uint8).astype(np.int64)
    n = (len(text) - 1) // WIDTH * WIDTH
    x = text[:n].reshape(-1, WIDTH)
    y = text[1:n+1].reshape(-1, WIDTH)
    valid = [(x[i:i+8], y[i:i+8]) for i in range(0, len(x), 8)]
    return train, valid


class Runner:
    def __init__(self, name, data):
        self.name = name
        self.torch = name in ("cpu", "mps")
        self.device = name if self.torch else None
        def convert(a):
            return torch.tensor(a, device=name) if self.torch else hm.tensor(a)
        self.train, self.valid = [[(convert(a), convert(b)) for a, b in part] for part in data]
        self.sync = torch.mps.synchronize if name == "mps" else lambda: None
        self.eval_model = self.build(True).eval()

    def context(self):
        return nullcontext() if self.torch else hm.backend(self.name)

    def build(self, demo):
        hm.manual_seed(7)
        model = hm.nn.CausalLM(CFG)
        if demo:
            hm.load_checkpoint(DEMO, model)
        if not self.torch:
            return model
        return TorchGPT({k: v.numpy() for k, v in model.state_dict().items()}, self.name)

    def reset(self):
        torch.manual_seed(7)
        self.model = self.build(False).train()
        self.params = self.model.p if self.torch else dict(self.model.named_parameters())
        opt = torch.optim.AdamW if self.torch else hm.optim.AdamW
        self.opt = opt(list(self.params.values()), **ADAMW)

    def update(self, i):
        self.opt.zero_grad()
        total = 0.
        for j in (2*i, 2*i+1):
            loss = self.model.loss(*self.train[j]) / 2
            if self.torch:
                loss.backward()
                total = total + loss.detach()
            else:
                total += loss.backward_and_item()
        if self.torch:
            nn.utils.clip_grad_norm_(self.params.values(), 1.)
        else:
            hm.nn.clip_grad_norm_(self.params.values(), 1.)
        self.opt.step()
        return total

    def epoch(self):
        total = sum(self.update(i) for i in range(STEPS))
        return float(total) / STEPS

    def validation(self, lazy=False):
        cm = torch.inference_mode() if self.torch else (nullcontext() if lazy else hm.no_grad())
        with cm:
            total = 0.
            for x, y in self.valid:
                loss = self.eval_model.loss(x, y)
                total = total + (loss if self.torch else loss.item()) * x.shape[0]
            return float(total) / sum(x.shape[0] for x, _ in self.valid)

    def generate(self, last_only=False):
        if not self.torch:
            return self.eval_model.generate(PROMPT, GENERATED, temperature=0)
        with torch.inference_mode():
            ids = torch.tensor([PROMPT], device=self.name)
            for _ in range(GENERATED):
                logits = self.eval_model(ids[:, -WIDTH:], last_only=last_only)
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                ids = torch.cat((ids, nxt), dim=1)
            return ids[0].tolist()

    def probe(self):
        # Dropout off only in the equality check. Timed training uses 5%.
        self.reset()
        self.model.eval()
        to_np = (lambda t: t.detach().cpu().numpy()) if self.torch else (lambda t: t.numpy())
        logits = to_np(self.model(self.train[0][0]))
        loss = float(self.update(0))
        def flat(grad):
            return np.concatenate([to_np(p.grad if grad else p).ravel() for p in self.params.values()])
        return dict(logits=logits, loss=loss, grads=flat(True), updated=flat(False),
                    validation=self.validation(), generated=self.generate())


def check_models(runners):
    checks = {}
    for r in runners:
        with r.context():
            state = r.probe()
            if r.name == "cpu":
                expected = state
            assert state["updated"].size == 26784
            checks[r.name] = row = {}
            for key in ("logits", "loss", "grads", "updated", "validation"):
                delta = np.asarray(state[key]) - expected[key]
                row[key + "_max_abs"] = float(np.max(np.abs(delta)))
                row[key + "_rms"] = float(np.mean(delta.astype(float)**2)**0.5)
            row["validation"] = state["validation"]
            row["same_generation"] = state["generated"] == expected["generated"]
            print("CHECK", r.name, row, flush=True)
            assert row["logits_max_abs"] < 1e-4 and row["loss_max_abs"] < 1e-5
            assert row["grads_max_abs"] < 1e-4 and row["validation_max_abs"] < 1e-5
            assert row["updated_rms"] < 1e-4
            assert row["same_generation"]
    return checks


def as_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return x.numpy()


def kernel(r, name, inputs, gradient):
    """Materialize an output on every call. Setup and correctness reads are untimed."""
    attention = name == "attention"
    if r.torch:
        args = [torch.tensor(x, device=r.name, requires_grad=attention) for x in inputs]
    else:
        args = [hm.tensor(x, requires_grad=attention) for x in inputs]
        if r.name == "metal" and not attention:
            args = [hm.metal.tensor(x) for x in args]

    if attention:
        func = F.scaled_dot_product_attention if r.torch else hm.nn.scaled_dot_product_attention

        def run():
            for x in args:
                if r.torch:
                    x.grad = None
                else:
                    x.zero_grad()
            out = func(*args, is_causal=True)
            out.backward(seed)
        seed = torch.tensor(gradient, device=r.name) if r.torch else hm.tensor(gradient)
        out = func(*args, is_causal=True)
        out.backward(seed)
        check = [as_numpy(val) for val in (out, *(x.grad for x in args))]
    else:
        def run():
            return args[0] @ args[1]
        check = [as_numpy(run())]
    return run, check


def timed(r, func, count):
    r.sync()
    start = time.perf_counter_ns()
    for _ in range(count):
        result = func()
        r.sync()
    elapsed = (time.perf_counter_ns() - start) * 1e-6 / count
    return elapsed, result


def measure(name, runners, rounds, warmup, stats):
    gradient = None
    rng = np.random.default_rng(1)
    if name == "attention":
        shape = (2, 4, 128, 32)
        inputs = [rng.standard_normal(shape, dtype=np.float32) for _ in range(3)]
        gradient = rng.standard_normal(shape, dtype=np.float32)
    elif name.startswith("mm"):
        size = int(name[2:])
        inputs = [rng.standard_normal((size, size), dtype=np.float32) * 0.1 for _ in range(2)]
    else:
        inputs = None

    funcs, timings = {}, {}
    for r in runners:
        key = r.name
        row = timings[key] = {"ms": [], "repeats": 1}
        with r.context(), (hm.no_grad() if name.startswith("mm") and not r.torch else nullcontext()):
            if inputs is not None:
                fn, values = kernel(r, name, inputs, gradient)
                if r.name == "cpu":
                    ref = values
                row["max_abs"] = max(float(np.max(np.abs(x-y))) for x,y in zip(values, ref, strict=True))
                for x, y in zip(values, ref, strict=True):
                    np.testing.assert_allclose(x, y, rtol=2e-4, atol=2e-5)
            else:
                fn = {"train": r.epoch, "validate": r.validation, "generate": r.generate,
                      "validate_graph": lambda r=r: r.validation(True)}[name]
            funcs[key] = fn
            for _ in range(warmup):
                if name == "train":
                    r.reset()
                ms, value = timed(r, fn, 1)
                if name.startswith("validate"):
                    assert abs(value - stats["parity"][key]["validation"]) < 1e-5
            if inputs is not None:
                # Calibrate per-sample counts, keeping the same count through all rounds.
                n = max(1, min(3000, round(15 / ms)))
                ms, _ = timed(r, fn, n)
                row["repeats"] = max(1, min(15000, round(60 / ms)))
    # Randomize execution order in each round with a fixed seed.
    order = random.Random(253)
    for index in range(rounds):
        lineup = list(runners)
        order.shuffle(lineup)
        for r in lineup:
            row = timings[r.name]
            with r.context(), (hm.no_grad() if name.startswith("mm") and not r.torch else nullcontext()):
                if name == "train":
                    r.reset()
                time.sleep(0.04)
                sample, result = timed(r, funcs[r.name], row["repeats"])
                row["ms"].append(sample)
                if name == "train":
                    assert math.isfinite(result)
                    row["mean_train_loss"] = result
        if index == 0:
            print(name, "first round", {k:round(v["ms"][0], 4) for k,v in timings.items()}, flush=True)
    for row in timings.values():
        row["median_ms"] = statistics.median(row["ms"])
        row["q1_ms"], row["q3_ms"] = np.percentile(row["ms"], [25, 75]).tolist()
    print(name, "median", {k:round(v["median_ms"], 5) for k,v in timings.items()}, flush=True)
    return timings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--output", type=Path, default=Path("results.json"))
    p.add_argument("--threads", type=int, help="Override PyTorch's default intra-op threads")
    backends = ["cpu", "reference"]
    if "accelerate" in hm.available_backends():
        backends.append("accelerate")
    p.add_argument("--backends", nargs="+", default=backends)
    p.add_argument("--tasks", nargs="+", default=["train","validate","generate","mm128","mm512",
                                                   "attention","validate_graph"])
    args = p.parse_args()
    if args.rounds < 1 or args.warmup < 1 or args.backends[0] != "cpu":
        p.error("Use positive rounds and warmups, with PyTorch cpu first as the numerical oracle")
    if not __debug__:
        p.error("Run without -O so the parity checks stay active")
    if args.threads:
        torch.set_num_threads(args.threads)
    meta = {"hemera":hm.__version__, "engine_sha256":hashlib.sha256(hm._native._path.read_bytes()).hexdigest(), "torch":torch.__version__, "numpy":np.__version__,
            "python":platform.python_version(), "os":platform.platform(),
            "torch_threads":torch.get_num_threads(), "torch_interop_threads":torch.get_num_interop_threads(),
            "precision":"FP32", "warmup":args.warmup, "rounds":args.rounds, "backends":args.backends,
            "dtype":str(torch.get_default_dtype()), "matmul_precision":torch.get_float32_matmul_precision(),
            "data_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (DEMO, DATA / "train.txt", DATA / "validation.txt")}}
    if sys.platform == "darwin":
        for field in ("machdep.cpu.brand_string","hw.memsize","hw.physicalcpu","hw.logicalcpu"):
            meta[field] = subprocess.check_output(["sysctl","-n",field],text=True).strip()
    print(meta, flush=True)
    data = examples()
    runners = [Runner(b, data) for b in args.backends]
    results = {"environment":meta, "parity":check_models(runners), "measurements":{}}
    for name in args.tasks:
        group = [r for r in runners if not (name == "validate_graph" and r.torch)]
        if not group:
            continue
        results["measurements"][name] = measure(name, group, args.rounds, args.warmup, results)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
