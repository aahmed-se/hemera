"""Use PyTorch as a separate numerical reference, optionally in another environment."""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys


def cases(lib, functional, oracle):
    rng = random.Random(747)

    def leaf(shape):
        data = [rng.gauss(0, 1) for _ in range(math.prod(shape))]
        return lib.tensor(data).reshape(shape).requires_grad_() if oracle else lib.Tensor(
            lib.tensor(data).reshape(shape), requires_grad=True)

    for m, k, n in [(1, 2, 3), (4, 3, 2), (7, 9, 5), (8, 4, 8)]:
        for _ in range(4):
            x, w, bias, col = map(leaf, [(m, k), (n, k), (n,), (m, 1)])
            z = x @ w.T + bias
            labels = lib.tensor([rng.randrange(n) for _ in range(m)])
            branch = (z.sigmoid() + z.tanh()) / (1 + col.square())
            loss = (functional.cross_entropy(z, labels) + (branch * branch + z.relu()).mean()
                    + z.sum(1).square().mean() * 0.02)
            yield z
            yield z.softmax(dim=-1)
            yield loss
            loss.backward()
            for x in (x, w, bias, col):
                yield x.grad

    for left, right in [((3,), (3,)), ((3,), (2, 3, 4)), ((2, 4, 3), (3,)),
                        ((2, 1, 4, 3), (1, 3, 3, 5)), ((3, 4), (2, 1, 4, 1))]:
        a, b = leaf(left), leaf(right)
        y = a @ b
        yield y
        y.backward(leaf(y.shape).detach())
        yield a.grad
        yield b.grad

    for _ in range(6):
        x, bias = leaf((3, 1, 4, 5)), leaf((2, 1, 5))
        z = (x + bias).mT
        y = z.mean((0, -1), keepdim=True) + z.sum(2, keepdim=True)
        yield y
        labels = leaf(y.shape).detach().sigmoid()
        loss = functional.binary_cross_entropy_with_logits(y, labels)
        yield loss
        loss.backward()
        yield x.grad
        yield bias.grad

    for name, options in [("SGD", {}), ("Adam", {}), ("AdamW", {"weight_decay": 0.07}),
                          ("SGD", {"momentum": 0.8}),
                          ("Adam", {"betas": (0.6, 0.92), "eps": 1e-5})]:
        p = leaf((4, 3))
        opt = getattr(lib.optim, name)([p], lr=0.02, **options)
        for _ in range(12):
            opt.zero_grad()
            loss = ((p.exp() + 1).log() + p.square()).mean()
            loss.backward()
            yield p.grad
            opt.step()
            yield p

    for stride, pad in [(1, 0), (1, 1), (2, 1)]:
        x = leaf((2, 2, 5, 6))
        w, bias = leaf((3, 2, 3, 3)), leaf((3,))
        y = functional.conv2d(x, w, bias, stride=stride, padding=pad)
        maximum = functional.max_pool2d(y, 2, stride=1, padding=1)
        average = functional.avg_pool2d(y, 2, stride=1, padding=1)
        yield y
        yield maximum
        yield average
        (maximum.square().mean() + average.mean()).backward()
        yield x.grad
        yield w.grad
        yield bias.grad

    for masked in (True, False):
        q, k, v = [leaf((2, 2, 4, 3)) for _ in range(3)]
        y = functional.scaled_dot_product_attention(q, k, v, is_causal=masked)
        z = functional.layer_norm(y, (3,)) if oracle else functional.layer_norm(y)
        yield y
        yield z
        z.backward(leaf(z.shape).detach())
        yield q.grad
        yield k.grad
        yield v.grad

    table = leaf((5, 3))
    ids = lib.tensor([[0, 1, 2], [3, 1, 1]])
    embedded = functional.embedding(ids, table) if oracle else table.gather_rows(ids)
    yield embedded
    embedded.sum().backward()
    yield table.grad

    # Identical, explicitly initialized decoder weights. The PyTorch reference
    # uses repeated K/V heads, whereas Hemera broadcasts groups of queries.
    ids = lib.tensor([[0, 1, 2, 0], [1, 3, 2, 4]])
    targets = lib.tensor([[1, 2, -100, -100], [3, 2, 4, 0]])
    pad = lib.tensor([[False, False, False, True], [False, False, True, False]])
    dims = {"embedding.weight": (5, 8), "blocks.0.attn_norm.weight": (8,),
            "blocks.0.attention.q.weight": (8, 8), "blocks.0.attention.k.weight": (4, 8),
            "blocks.0.attention.v.weight": (4, 8), "blocks.0.attention.out.weight": (8, 8),
            "blocks.0.ffn_norm.weight": (8,), "blocks.0.ffn.gate.weight": (12, 8),
            "blocks.0.ffn.up.weight": (12, 8), "blocks.0.ffn.down.weight": (8, 12),
            "norm.weight": (8,)}
    params = {key: (leaf(shape) * 0.2 + (1 if len(shape) == 1 else 0)).detach()
              for key, shape in dims.items()}
    if oracle:
        params = {key: p.requires_grad_() for key, p in params.items()}

        def norm(x, name):
            return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * params[name + ".weight"]

        def proj(x, name):
            return functional.linear(x, params["blocks.0." + name + ".weight"])

        def rotate(x):
            phase = lib.arange(4).float()[:, None] * lib.tensor([1.0, 0.01])
            even, odd = x[..., ::2], x[..., 1::2]
            return lib.stack((even * phase.cos() - odd * phase.sin(),
                              even * phase.sin() + odd * phase.cos()), -1).flatten(-2)

        tokens = functional.embedding(ids, params["embedding.weight"])
        x = norm(tokens, "blocks.0.attn_norm")
        q = rotate(proj(x, "attention.q").reshape(2, 4, 2, 4).transpose(1, 2))
        k = rotate(proj(x, "attention.k").unsqueeze(1)).repeat_interleave(2, dim=1)
        v = proj(x, "attention.v").unsqueeze(1).repeat_interleave(2, dim=1)
        scores = q @ k.mT / 2
        mask = lib.ones(4, 4, dtype=lib.bool).triu(1) | pad[:, None, None, :]
        a = scores.masked_fill(mask, -lib.inf).softmax(-1) @ v
        residual = tokens + proj(a.transpose(1, 2).reshape(2, 4, 8), "attention.out")
        h = norm(residual, "blocks.0.ffn_norm")
        ff = functional.silu(proj(h, "ffn.gate")) * proj(h, "ffn.up")
        hidden = norm(residual + proj(ff, "ffn.down"), "norm")
        logits = functional.linear(hidden, params["embedding.weight"])
        loss = functional.cross_entropy(logits.reshape(-1, 5), targets.reshape(-1))
    else:
        cfg = lib.nn.DecoderConfig(vocab_size=5, width=8, heads=2, kv_heads=1,
                                   context_length=4, layers=1, hidden=12)
        model = lib.nn.CausalLM(cfg)
        model.load_state_dict(params)
        params = dict(model.named_parameters())
        logits = model(ids, key_padding_mask=pad)
        loss = lib.nn.token_cross_entropy(logits, targets)
    yield logits
    yield loss
    loss.backward()
    for name in dims:
        yield params[name].grad
    if oracle:
        lib.nn.utils.clip_grad_norm_(params.values(), 0.4)
    else:
        lib.nn.clip_grad_norm_(params.values(), 0.4)
    optimizer = lib.optim.AdamW(params.values(), lr=0.002, weight_decay=0.03, eps=1e-5)
    optimizer.step()
    for name in dims:
        yield params[name]


def resident_cases(lib, functional, stream=None):
    """Compare tied projections and the optimizer buffers after several updates."""
    rng = random.Random(742)
    for name, options in [("SGD", {"momentum": 0.7}), ("Adam", {}), ("AdamW", {"weight_decay": 0.2})]:
        def place(rows, cols, track):
            host = lib.tensor([[rng.uniform(-0.5, 0.5) for _ in range(cols)] for _ in range(rows)])
            if stream is None:
                return host.requires_grad_(track)
            return stream.upload(host, requires_grad=track)

        w = place(5, 4, True)
        x = place(3, 5, False)
        target = lib.tensor([[1., 0., 0., 0., 0.], [0., 0., 0.5, 0.5, 0.], [0., 0., 0., 1., 0.]])
        if stream is not None:
            target = stream.upload(target)
        opt = getattr(lib.optim, name)([w], lr=0.03, **options)
        for _ in range(3):
            opt.zero_grad()
            hidden = x @ w
            hidden = hidden * hidden.sigmoid()
            logits = hidden @ w.mT if stream is None else hidden.matmul(w, transpose_right=True)
            loss = functional.cross_entropy(logits, target)
            loss.backward()
            opt.step()
        yield loss
        yield w.grad
        yield w
        if stream is None:
            keys = ["momentum_buffer"] if name == "SGD" else ["exp_avg", "exp_avg_sq"]
            for key in keys:
                yield opt.state[w][key]
        elif name == "SGD":
            yield opt.velocity[w]
        else:
            yield from opt.moments[w][:2]


    # Shared token table, ignored positions and two independent rotary sequences.
    def parameter(shape):
        t = lib.tensor([rng.uniform(-.8, .8) for _ in range(math.prod(shape))]).reshape(shape)
        return t.requires_grad_() if stream is None else stream.parameter(t)

    ids = lib.tensor([[0, 1, 2, 1], [1, 2, 0, 0]], dtype=lib.int64)
    targets = lib.tensor([[1, 2, -100, 0], [3, -100, 2, 1]], dtype=lib.int64)
    table, gain, up = parameter((5, 6)), parameter((6,)), parameter((2, 4, 6))
    if stream is None:
        hidden = functional.embedding(ids, table)
        norm = hidden * (hidden.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * gain
        phase = lib.arange(4).float()[:, None] / 10000. ** (lib.arange(0, 6, 2).float() / 6)
        a, b = norm[..., ::2], norm[..., 1::2]
        rot = lib.stack((a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()), -1).flatten(-2)
        features = functional.silu(rot) * up
        logits = features @ table.mT
        loss = functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
    else:
        hidden = table.gather_rows(stream.tokens(ids))
        norm = functional.rms_norm(hidden, gain)
        rot = functional.rotary_embedding(norm)
        features = functional.swiglu(rot, up)
        logits = features.matmul(table, transpose_right=True)
        loss = functional.token_cross_entropy(logits, stream.tokens(targets))
    loss.backward()
    yield from (hidden, norm, rot, features, logits, loss, table.grad, gain.grad, up.grad)


def oracle_main():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)

    def serialize(tensors):
        return [(list(t.shape), t.detach().reshape(-1).tolist()) for t in tensors]

    print(json.dumps([torch.__version__, serialize(cases(torch, F, True)),
                      serialize(resident_cases(torch, F))], allow_nan=False))


def compare(mode, results, expected, version):
    worst = 0.0
    for i, (x, (shape, values)) in enumerate(zip(results, expected, strict=True)):
        if list(x.shape) != shape:
            raise AssertionError(f"{mode} case {i} shape {x.shape} vs {shape}")
        for a, b in zip(x._read(), values, strict=True):
            if not math.isfinite(a) or abs(a - b) > 2e-5 + 2e-5 * abs(b):
                raise AssertionError(f"{mode} case {i} got {a}, expected {b}")
            worst = max(worst, abs(a - b))
    print(f"{mode} passed {len(expected)} comparisons with PyTorch {version}. "
          f"Maximum absolute difference {worst:.3g}")


def main():
    import hemera as hm
    python = os.environ.get("TORCH_PYTHON", sys.executable)
    data = subprocess.check_output([python, str(Path(__file__).resolve()), "--oracle"], text=True)
    version, expected, resident = json.loads(data)
    for mode in hm.available_backends():
        with hm.backend(mode):
            compare(mode, cases(hm, hm.nn, False), expected, version)
    for mode in ["cpu", *(d for d in ("metal", "webgpu") if d in hm.available_backends())]:
        with hm.Stream(mode) as stream:
            results = (t.cpu() for t in resident_cases(hm, hm.nn, stream))
            compare(f"stream/{mode}", results, resident, version)


if __name__ == "__main__":
    if sys.argv[1:] == ["--oracle"]:
        oracle_main()
    else:
        main()
