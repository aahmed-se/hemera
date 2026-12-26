"""Optional local parity check. Transformers runs in a separate environment."""

import argparse
from array import array
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def reference(root, out, steps, gguf):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        **({"gguf_file": str(gguf.resolve())} if gguf else {"use_safetensors": True}),
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    chat = [{"role": "user", "content": "What is the capital of France?"}]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    texts = [
        "The capital of France is",
        prompt,
        "I'm here.   \r\n  x=2.5",
        " café 中文 🙂 عربى",
        "def f(x):\n    return x**2",
    ]
    data = dict(chat=chat, tokens=[(text, tok.encode(text)) for text in texts], sequences=[])
    with torch.inference_mode():
        for i, text in enumerate(texts[:2]):
            x = tok.encode(text)
            seq = []
            cache = None
            for j in range(steps):
                result = model(input_ids=torch.tensor([x]), past_key_values=cache, use_cache=True)
                cache = result.past_key_values
                scores = result.logits[0, -1].contiguous()
                (out / f"{i}-{j}.f32").write_bytes(scores.numpy().tobytes())
                x = [scores.argmax().item()]
                seq.extend(x)
                if x[0] == tok.eos_token_id:
                    break
            data["sequences"].append(seq)
    (out / "ref.json").write_text(json.dumps(data), encoding="utf-8")


def check(root, out, mesh, tolerance):
    import hemera as hm

    data = json.loads((out / "ref.json").read_text())
    errors = []
    with hm.from_pretrained(root, mesh=hm.DeviceMesh(mesh)) as model:
        tok = model.tokenizer
        assert tok.apply_chat_template(data["chat"], tokenize=False) == data["tokens"][1][0]
        for text, ids in data["tokens"]:
            assert tok.encode(text) == ids, text
            assert tok.decode(ids) == text, text
        for i, seq in enumerate(data["sequences"]):
            x = data["tokens"][i][1]
            with model.cache(page_size=4, num_pages=(len(x) + len(seq) + 3) // 4) as cache:
                for j, expected in enumerate(seq):
                    logits = cache.append({0: x})._read()
                    row = array("f", (out / f"{i}-{j}.f32").read_bytes())
                    errors.append(max(abs(a - b) for a, b in zip(logits, row, strict=True)))
                    x = [logits.index(max(logits))]
                    assert x == [expected], (i, j, x, expected)
                    assert errors[-1] <= tolerance, (i, j, errors[-1])
    print(json.dumps(dict(mesh=mesh, rows=len(errors), max_abs_error=max(errors), sequences=data["sequences"])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "--gguf", type=Path, help="Compare this GGUF using the local checkpoint config and tokenizer"
    )
    p.add_argument("--reference-python", type=Path)
    p.add_argument("--reference-output", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--mesh", nargs="+", default=["cpu", "cpu"])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--atol", type=float, default=0.0003)
    args = p.parse_args()
    if args.steps <= 0:
        p.error("Use a positive step count")
    if args.reference_output:
        reference(args.checkpoint, args.reference_output, args.steps, args.gguf)
        return
    if not args.reference_python:
        p.error("Provide --reference-python with PyTorch and Transformers installed")
    with TemporaryDirectory() as tmp:
        subprocess.run(
            [
                args.reference_python,
                Path(__file__),
                args.checkpoint,
                *(["--gguf", args.gguf] if args.gguf else []),
                "--reference-output",
                tmp,
                "--steps",
                str(args.steps),
            ],
            check=True,
        )
        check(args.gguf or args.checkpoint, Path(tmp), ["cpu"], args.atol)
        check(args.gguf or args.checkpoint, Path(tmp), args.mesh, args.atol)


if __name__ == "__main__":
    main()
