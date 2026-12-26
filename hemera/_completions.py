"""Text-only completion protocol shared by blocking JSON and streaming responses."""
import codecs
from dataclasses import dataclass
import math
import time
from uuid import uuid4

from .bpe import BPETokenizer
from .text import ByteTokenizer
from .hf_tokenizer import HFTokenizer


class APIError(Exception):
    def __init__(self, status: int, message: str, param=None, code=None):
        super().__init__(message)
        self.status = status
        kind = {401: "authentication_error", 429: "rate_limit_error"}.get(
            status, "server_error" if status >= 500 else "invalid_request_error")
        self.body = {"error": dict(message=message, type=kind, param=param, code=code)}


def _chat_prompt(messages):
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "Expected a nonempty list of text messages", "messages")
    parts = []
    for msg in messages:
        if (not isinstance(msg, dict) or set(msg) != {"role", "content"}
                or msg["role"] not in ("user", "assistant", "developer", "system")
                or not isinstance(msg["content"], str)):
            raise APIError(400, "Each message needs a supported role and string content", "messages")
        parts.append(msg["role"] + "\n" + msg["content"] + "\n")
    return "".join(parts) + "assistant\n"


@dataclass(frozen=True, slots=True)
class Request:
    model: str
    chat: bool
    stream: bool
    include_usage: bool
    tokens: list[int]
    limit: int
    temperature: float
    top_k: int | None
    seed: int | None
    stops: tuple[str, ...]


def parse_request(body, chat: bool, model: str, tokenizer: ByteTokenizer | BPETokenizer | HFTokenizer, max_tokens: int):
    if not isinstance(body, dict):
        raise APIError(400, "Expected a JSON object")
    fields = {"model", "max_tokens", "temperature", "top_k", "seed", "stream", "stream_options", "stop", "n"}
    fields.update(("messages", "max_completion_tokens") if chat else ("prompt",))
    if extra := body.keys() - fields:
        raise APIError(400, "Unsupported parameter", min(extra))
    if "model" not in body:
        raise APIError(400, "Provide a model ID", "model")
    if body["model"] != model:
        raise APIError(404, "Unknown model", "model", "model_not_found")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise APIError(400, "Only one choice per request is supported", "n")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise APIError(400, "Provide a single length limit", "max_completion_tokens")
    key = "max_completion_tokens" if "max_completion_tokens" in body else "max_tokens"
    limit = body.get(key, min(16, max_tokens))
    if type(limit) is not int or not 1 <= limit <= max_tokens:
        raise APIError(400, f"Expected an integer from 1 to {max_tokens}", key)
    temp = body.get("temperature", 0.)
    if type(temp) not in (float, int) or not 0 <= temp <= 2 or not math.isfinite(temp):
        raise APIError(400, "Expected a finite temperature from 0 to 2", "temperature")
    k, seed = body.get("top_k"), body.get("seed")
    if k is not None and (type(k) is not int or not 1 <= k <= tokenizer.vocab_size):
        raise APIError(400, "Expected top_k within the vocabulary", "top_k")
    if seed is not None and type(seed) is not int:
        raise APIError(400, "Expected an integer seed", "seed")
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise APIError(400, "Expected a boolean", "stream")
    opts = body.get("stream_options")
    if opts is not None and (not stream or not isinstance(opts, dict) or opts.keys() - {"include_usage"}
                             or type(opts.get("include_usage", False)) is not bool):
        raise APIError(400, "Use include_usage with streaming", "stream_options")
    stop = body.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    if stop is not None and (not isinstance(stop, list) or not 1 <= len(stop) <= 4
                             or any(not isinstance(s, str) or not 1 <= len(s) <= 256 for s in stop)):
        raise APIError(400, "Provide up to four stop strings of 1 to 256 characters", "stop")
    text = _chat_prompt(body.get("messages")) if chat else body.get("prompt")
    if not isinstance(text, str) or not text:
        raise APIError(400, "Expected one nonempty prompt string", "prompt")
    try:
        if chat and isinstance(tokenizer,HFTokenizer):
            tokens = tokenizer.apply_chat_template(body["messages"])
            assert isinstance(tokens,list)
        else:
            tokens = tokenizer.encode(text)
        if not tokens:
            raise ValueError("Empty token sequence")
    except (ValueError, OverflowError) as exc:
        raise APIError(400, "Cannot encode the supplied text", "messages" if chat else "prompt") from exc
    return Request(model, chat, stream, bool(opts and opts.get("include_usage")), tokens, limit,
                   float(temp), k, seed, tuple(stop or ()))


class TextDecoder:
    """Hold incomplete UTF-8 and possible stop prefixes until safe to emit."""
    def __init__(self, stops: tuple[str, ...]):
        self._utf = codecs.getincrementaldecoder("utf-8")("replace")
        self._stops = stops
        self._pending = ""

    def push(self, piece: bytes, final: bool) -> tuple[str, bool]:
        text = self._pending + self._utf.decode(piece, final=final)
        self._pending = ""
        match = min((pos for s in self._stops if (pos := text.find(s)) >= 0), default=None)
        if match is not None:
            return text[:match], True
        if not final and self._stops:
            # Only a suffix that could finish a stop string on a later token is private.
            keep = 0
            for stop in self._stops:
                for size in range(min(len(text), len(stop)-1), keep, -1):
                    if text.endswith(stop[:size]):
                        keep = size
                        break
            if keep:
                text, self._pending = text[:-keep], text[-keep:]
        return text, False


class Completion:
    """One stable identity and one token counter for all chunks of a request."""
    def __init__(self, request: Request):
        self.request = request
        self.id = ("chatcmpl-" if request.chat else "cmpl-") + uuid4().hex
        self.created = int(time.time())
        self.decoder = TextDecoder(request.stops)
        self.count = 0

    def response(self, text="", reason=None, *, role=False, usage_only=False):
        req = self.request
        choice: dict[str, object] = dict(index=0, finish_reason=reason, logprobs=None)
        if req.chat:
            if req.stream:
                choice["delta"] = ({"role": "assistant", "content": ""} if role else
                                   {"content": text} if text else {})
            else:
                choice["message"] = {"role": "assistant", "content": text}
        else:
            choice["text"] = text
        kind = ("chat.completion.chunk" if req.stream else "chat.completion") if req.chat else "text_completion"
        data: dict[str, object] = dict(id=self.id, object=kind, created=self.created, model=req.model,
                    choices=[] if usage_only else [choice])
        if usage_only or not req.stream:
            n = len(req.tokens)
            data["usage"] = dict(prompt_tokens=n, completion_tokens=self.count, total_tokens=n + self.count)
        elif req.include_usage:
            data["usage"] = None
        return data
