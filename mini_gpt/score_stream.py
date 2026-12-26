"""Compare a streamed BPE decoder with its initialization on held-out text."""
import argparse
from dataclasses import replace
from pathlib import Path
from typing import cast

import hemera as hm

from .model import CONFIG, VALIDATION


def score(model: hm.nn.CausalLM, tokenizer: hm.BPETokenizer, text: Path) -> tuple[float, int]:
    """Weight each batch by real next-token targets, excluding right padding."""
    total, count = 0.0, 0
    model.eval()
    with hm.no_grad():
        batches = hm.StreamingDataset.from_text(text, tokenizer=tokenizer, batch_size=8,
                                                context_length=model.config.context_length)
        for inputs, labels in batches:
            rows = cast(list[list[int]], labels.tolist())
            n = sum(item != -100 for row in rows for item in row)
            total += n * model.loss(inputs, labels).item()
            count += n
    if not count:
        raise ValueError("No validation targets. Provide a line with at least two tokens")
    return total / count, count


def evaluate(path: Path, text: Path = VALIDATION):
    tokenizer = hm.BPETokenizer.load(path / "tokenizer.json")
    config = replace(CONFIG, vocab_size=tokenizer.vocab_size)
    hm.manual_seed(7)
    model = hm.nn.CausalLM(config)
    before, count = score(model, tokenizer, text)
    model.load_state_dict(hm.load_safetensors(path / "model.safetensors"))
    after, _ = score(model, tokenizer, text)
    sample = model.generate(tokenizer.encode("The model "), 32, temperature=0.0)
    return before, after, count, tokenizer.decode(sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output directory from mini_gpt.stream")
    parser.add_argument("--text", type=Path, default=VALIDATION, help="Held-out UTF-8 documents")
    args = parser.parse_args()
    try:
        before, after, count, sample = evaluate(args.directory, args.text)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{count:,} validation targets   Initial {before:.5f}   Reloaded {after:.5f} nats/token")
    print(f"Generated {sample!r}")


if __name__ == "__main__":
    main()
