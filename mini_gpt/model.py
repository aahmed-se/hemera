"""Shared settings for a 26,784-parameter decoder and its bundled data."""
from pathlib import Path

import hemera as hm
from hemera import nn

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "train.txt"
VALIDATION = ROOT / "validation.txt"
DEMO = ROOT / "hemera-mini.json"
CONFIG = nn.DecoderConfig(width=32, hidden=64, heads=4, kv_heads=2, layers=2,
                          context_length=24, dropout=0.05)


def new_model() -> nn.CausalLM:
    hm.manual_seed(7)
    return nn.CausalLM(CONFIG)


def sample(model: nn.CausalLM, prompt: str, temperature: float, length: int = 32) -> str:
    ids = hm.ByteTokenizer.encode(prompt)
    output = model.generate(ids, length, temperature=temperature, top_k=20, seed=7)
    return hm.ByteTokenizer.decode(output)
