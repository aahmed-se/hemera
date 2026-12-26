"""Byte-level BPE for selected Hugging Face tokenizer.json pipelines."""

import hashlib
from heapq import heappop, heappush
from pathlib import Path
import re
import unicodedata

from .weights import read_json

# Only recognized, data-only chat formats are rendered. Never run a template.
_CHAT = {
    "5595e8741bb5500f9d395e05a0aefe6ca1e8d54c5dd8b98bcf7760d895fdc6e6": "qwen3",
    "872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788": "smollm2",
    "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8": "qwen3",
}
_QWEN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_SUFFIXES = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def _alphabet():
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    return tuple(chr(i if i in visible else next(extra)) for i in range(256))


_BYTES = _alphabet()
_INVERSE = {char: i for i, char in enumerate(_BYTES)}


def _kind(c):
    k = unicodedata.category(c)[0]
    return k if k in ("L", "N") else "s" if c.isspace() else "p"


def _pieces(text, qwen):
    """GPT-2 or Qwen byte pretokenization using Unicode letter/number classes."""
    i, n = 0, len(text)
    kinds = "".join(map(_kind, text))
    while i < n:
        start = i
        if text[i] == "'":
            prefix = text[i : i + 3]
            if qwen:
                prefix = prefix.lower()
            match = next((s for s in _SUFFIXES if prefix.startswith(s)), None)
            if match:
                i += len(match)
                yield text[start:i]
                continue
        if i + 1 < n:
            if qwen and kinds[i] not in "LN" and text[i] not in "\r\n" and kinds[i + 1] == "L":
                i += 1
            elif text[i] == " " and (kinds[i + 1] == "p" or (not qwen and kinds[i + 1] != "s")):
                i += 1
        kind = kinds[i]
        i += 1
        if not (kind == "N" and qwen):
            while i < n and kinds[i] == kind:
                i += 1
        if kind == "s":
            newline = max(text.rfind("\n", start, i), text.rfind("\r", start, i)) if qwen else -1
            if newline >= start:
                i = newline + 1
            elif i < n and i - start > 1:
                i -= 1
        elif kind == "p" and qwen:
            while i < n and text[i] in "\r\n":
                i += 1
        yield text[start:i]


class HFTokenizer:
    def __init__(self, path, *, vocab_size=None):
        root = Path(path)
        data = read_json(root / "tokenizer.json")
        info = read_json(root / "tokenizer_config.json") if (root / "tokenizer_config.json").exists() else {}
        model = data.get("model", {})
        if (
            model.get("type") != "BPE"
            or any(
                model.get(k)
                for k in (
                    "byte_fallback",
                    "dropout",
                    "ignore_merges",
                    "continuing_subword_prefix",
                    "end_of_word_suffix",
                )
            )
            or data.get("normalizer") not in (None, {"type": "NFC"})
            or (data.get("post_processor") or {}).get("type") not in (None, "ByteLevel")
            or (data.get("decoder") or {}).get("type") != "ByteLevel"
            or data.get("truncation")
            or data.get("padding")
            or info.get("add_bos_token")
            or info.get("add_eos_token")
        ):
            raise ValueError("Unsupported tokenizer pipeline. Expected unpadded byte-level BPE")
        self.nfc = bool(data.get("normalizer"))
        pre = data.get("pre_tokenizer") or {}
        steps = pre.get("pretokenizers", []) if pre.get("type") == "Sequence" else [pre]
        self.digits = len(steps) == 2 and steps[0] == {"type": "Digits", "individual_digits": True}
        self.qwen = len(steps) == 2 and steps[0] == {
            "type": "Split",
            "pattern": {"Regex": _QWEN},
            "behavior": "Isolated",
            "invert": False,
        }
        if (
            not steps
            or (len(steps) != 1 and not (self.digits or self.qwen))
            or steps[-1].get("type") != "ByteLevel"
            or steps[-1].get("add_prefix_space", True)
            or steps[-1].get("use_regex", True) == self.qwen
        ):
            raise ValueError("Unsupported byte pretokenizer")
        self._build(model.get("vocab"), model["merges"], data.get("added_tokens", []), info, vocab_size)

    @classmethod
    def from_gguf(cls, metadata, *, vocab_size):
        """Read only the supported byte BPE profiles. Never evaluate Jinja."""

        def get(key, default=None):
            return metadata.get("tokenizer.ggml." + key, default)

        mode = get("pre")
        if (
            get("model") != "gpt2"
            or mode not in ("smollm", "qwen2", "gpt-2", "gpt2")
            or any(
                get(key, False) is not False
                for key in ("add_space_prefix", "add_bos_token", "add_eos_token", "remove_extra_whitespaces")
            )
        ):
            raise ValueError("Unsupported GGUF tokenizer profile or automatic special tokens")
        pieces, types, merges = get("tokens"), get("token_type"), get("merges")
        if (
            not isinstance(pieces, tuple)
            or not 1 <= len(pieces) <= vocab_size
            or not isinstance(types, tuple)
            or len(types) != len(pieces)
            or not isinstance(merges, tuple)
            or any(not isinstance(s, str) for s in merges)
        ):
            raise ValueError("Invalid GGUF token or merge table")
        vocab, added = {}, []
        unused = False
        for i, (text, kind) in enumerate(zip(pieces, types, strict=True)):
            if type(kind) is not int or not isinstance(text, str):
                raise ValueError("Invalid GGUF token")
            if kind == 5:
                unused = True
                continue
            if unused or kind not in (1, 3, 4) or not text or text in vocab:
                raise ValueError("Noncontiguous, unsupported or duplicate GGUF token")
            vocab[text] = i
            if kind != 1:
                if len(added) >= 4096 or len(text) > 1024:
                    raise ValueError("Oversized GGUF added token table")
                added.append(dict(content=text, id=i, special=kind == 3))
        template = metadata.get("tokenizer.chat_template", "")
        if not isinstance(template, str):
            raise ValueError("Invalid GGUF chat template")
        info = {"chat_template": template}
        for name in ("bos_token", "eos_token"):
            index = get(name + "_id")
            if index is not None:
                if type(index) is not int or not 0 <= index < len(vocab):
                    raise ValueError(f"Invalid GGUF {name} ID")
                info[name] = pieces[index]
        tok = cls.__new__(cls)
        tok.qwen = tok.nfc = mode == "qwen2"
        tok.digits = mode == "smollm"
        tok._build(vocab, merges, added, info, vocab_size)
        return tok

    def _build(self, vocab, merges, added_tokens, info, vocab_size):
        if not isinstance(vocab, dict) or not all(_BYTES[j] in vocab for j in range(32, 127)):
            raise ValueError("Missing byte vocabulary")
        self.special_ids = set()
        added = {}
        for token in added_tokens:
            piece, index = token["content"], token["id"]
            if (
                not piece
                or token.get("lstrip")
                or token.get("rstrip")
                or token.get("single_word")
                or token.get("normalized")
                or piece in added
                or vocab.get(piece, index) != index
            ):
                raise ValueError("Unsupported added token")
            vocab[piece] = added[piece] = index
            if token["special"]:
                self.special_ids.add(index)
        if (
            any(type(i) is not int or i < 0 for i in vocab.values())
            or len(set(vocab.values())) != len(vocab)
            or max(vocab.values()) >= len(vocab)
        ):
            raise ValueError("Invalid or duplicate tokenizer IDs")
        self.vocab_size = len(vocab) if vocab_size is None else vocab_size
        if self.vocab_size < len(vocab):
            raise ValueError("Tokenizer IDs exceed model vocabulary")
        self._bytes = [b""] * len(vocab)
        for text, index in vocab.items():
            try:
                self._bytes[index] = text.encode() if text in added else bytes(_INVERSE[c] for c in text)
            except KeyError as exc:
                raise ValueError("Invalid byte alphabet") from exc
        self._ids = tuple(vocab.get(c) for c in _BYTES)
        self._merges = {}
        for i, pair in enumerate(merges):
            try:
                a, b = pair.split(" ") if isinstance(pair, str) else pair
                key = (vocab[a], vocab[b])
                if key in self._merges:
                    raise ValueError("Duplicate merge")
                self._merges[key] = (i, vocab[a + b])
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid merge at index {i}") from exc
        self._added = added
        self._split = (
            re.compile("(" + "|".join(re.escape(k) for k in sorted(added, key=len, reverse=True)) + ")")
            if added
            else None
        )
        self.template = _CHAT.get(hashlib.sha256((info.get("chat_template") or "").encode()).hexdigest())
        self.eos_token_id = vocab.get(info.get("eos_token"))
        self.bos_token_id = vocab.get(info.get("bos_token"))

    def _bpe(self, piece):
        ids = [i for b in piece.encode() if (i := self._ids[b]) is not None]
        count = len(ids)
        if count < 2:
            return ids
        prev, after = list(range(-1, count - 1)), list(range(1, count + 1))
        pending = []

        def offer(i):
            if i >= 0 and (j := after[i]) < count and (rule := self._merges.get((ids[i], ids[j]))) is not None:
                heappush(pending, (rule[0], i, j, rule[1]))

        for i in range(count - 1):
            offer(i)
        while pending:
            order, i, j, value = heappop(pending)
            if after[i] != j or self._merges.get((ids[i], ids[j])) != (order, value):
                continue
            ids[i], ids[j] = value, -1
            after[i], after[j] = after[j], -1
            if after[i] < count:
                prev[after[i]] = i
            offer(prev[i])
            offer(i)
        return [i for i in ids if i >= 0]

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError("Expected a string")
        out = []
        for chunk in self._split.split(text) if self._split else [text]:
            if chunk in self._added:
                out.append(self._added[chunk])
                continue
            if self.nfc:
                chunk = unicodedata.normalize("NFC", chunk)
            if self.digits:
                start = 0
                for i, c in enumerate(chunk):
                    if _kind(c) == "N":
                        for piece in _pieces(chunk[start:i], False):
                            out.extend(self._bpe(piece))
                        out.extend(self._bpe(c))
                        start = i + 1
                chunk = chunk[start:]
            for piece in _pieces(chunk, self.qwen):
                out.extend(self._bpe(piece))
        return out

    def token_bytes(self, index):
        if type(index) is not int or not 0 <= index < self.vocab_size:
            raise ValueError("Invalid token ID")
        return self._bytes[index] if index < len(self._bytes) else b""

    def decode(self, tokens, *, skip_special_tokens=False):
        return b"".join(
            self.token_bytes(i) for i in tokens if not skip_special_tokens or i not in self.special_ids
        ).decode("utf-8", "replace")

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=True, enable_thinking=True):
        if not self.template or not messages:
            raise ValueError("Expected messages and a supported chat template")
        parts = []
        if self.template == "smollm2" and messages[0].get("role") != "system":
            parts.append(
                "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
            )
        for i, msg in enumerate(messages):
            role, content = msg.get("role"), msg.get("content")
            if (
                role not in ("user", "assistant", "system")
                or not isinstance(content, str)
                or set(msg) != {"role", "content"}
                or (role == "system" and i != 0)
                or (self.qwen and role == "assistant" and "</think>" in content)
            ):
                raise ValueError("Only simple text chat turns are supported")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if self.qwen and not enable_thinking:
                parts.append("<think>\n\n</think>\n\n")
        text = "".join(parts)
        return self.encode(text) if tokenize else text
