"""Train a byte-pair mini-GPT from Arrow IPC and verify a weights-only reload."""
import argparse
from dataclasses import replace
from itertools import islice
from pathlib import Path

import hemera as hm

from .model import CONFIG, TRAIN


def run(output: Path, *, text: Path = TRAIN, arrow: Path | None = None, steps: int = 20,
        vocab_size: int = 320, column: str = "text"):
    if steps < 1:
        raise ValueError("Expected at least one step")
    if not 256 <= vocab_size <= 65536:
        raise ValueError("Expected a vocabulary size between 256 and 65536")
    paths = [output / "tokenizer.json", output / "model.safetensors"]
    if arrow is None:
        paths.append(output / "corpus.arrow")
    for path in paths:
        if path.exists():
            raise FileExistsError(f"{path} already exists. Choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    if arrow is None:
        arrow = output / "corpus.arrow"
        with text.open(encoding="utf-8", newline="") as docs:
            hm.arrow.write_text(arrow, docs, column=column, batch_size=64)
    tokenizer = hm.BPETokenizer.train(hm.arrow.iter_text(arrow, column=column), vocab_size=vocab_size)
    tokenizer.save(output / "tokenizer.json")
    config = replace(CONFIG, vocab_size=tokenizer.vocab_size)
    corpus = hm.StreamingDataset.from_arrow(arrow, column=column, tokenizer=tokenizer,
                                            context_length=config.context_length, batch_size=2,
                                            shuffle_buffer=64, prefetch=2, seed=13)
    hm.manual_seed(7)
    model = hm.nn.CausalLM(config)
    optimizer = hm.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    losses = []
    for x, y in islice(corpus, steps):
        optimizer.zero_grad()
        losses.append(model.loss(x, y).backward_and_item())
        hm.nn.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    if not losses:
        raise ValueError("Need a document with at least two tokens after merging")
    weights = output / "model.safetensors"
    hm.save_safetensors(model.state_dict(), weights,
                        metadata={"vocab_size": str(config.vocab_size), "tokenizer": "tokenizer.json"})
    restored_tokenizer = hm.BPETokenizer.load(output / "tokenizer.json")
    restored = hm.nn.CausalLM(replace(CONFIG, vocab_size=restored_tokenizer.vocab_size))
    restored.load_state_dict(hm.load_safetensors(weights))
    prompt = tokenizer.encode("The model ")
    tokens = model.eval().generate(prompt, 16, temperature=0.0)
    if tokens != restored.eval().generate(restored_tokenizer.encode("The model "), 16, temperature=0.0):
        raise RuntimeError("Greedy decoding changed after reload")
    return losses, restored_tokenizer.decode(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text", type=Path, default=TRAIN, help="UTF-8 file, one document per line")
    inputs.add_argument("--arrow", type=Path, help="Use an existing Arrow IPC file or stream")
    parser.add_argument("--column", default="text")
    parser.add_argument("--steps", type=int, default=20, help="Maximum updates in one pass")
    parser.add_argument("--vocab-size", type=int, default=320)
    parser.add_argument("--out", type=Path, default=Path("runs/stream"))
    args = parser.parse_args()
    try:
        losses, sample = run(args.out, text=args.text, arrow=args.arrow, column=args.column,
                             steps=args.steps, vocab_size=args.vocab_size)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{len(losses)} updates, mean loss {sum(losses) / len(losses):.5f} nats/token")
    print(f"Reload verified in {args.out}. Generated {sample!r}")


if __name__ == "__main__":
    main()
