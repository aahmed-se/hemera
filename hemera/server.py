"""Local text generation over HTTP/1.1 with one shared paged decoder."""
import asyncio
from contextlib import asynccontextmanager, suppress
import hmac
from http import HTTPStatus
import json
import math
import re
import time
from typing import Literal

from ._completions import APIError, parse_request
from ._files import unique_keys
from ._serving import Scheduler, Session
from .bpe import BPETokenizer
from .inference import ContinuousBatcher, _positive
from .nn import CausalLM
from .parallel import ParallelLM
from .hf_tokenizer import HFTokenizer
from .text import ByteTokenizer

_HEADER_BYTES = 16 * 1024
_BODY_BYTES = 64 * 1024
_GENERATE = ("/v1/completions", "/v1/chat/completions")


def _encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode("ascii")


def _headers(status, media, length=None, request_id=None):
    lines = [f"HTTP/1.1 {status} {HTTPStatus(status).phrase}", "Connection: close",
             f"Content-Type: {media}", "Cache-Control: no-store"]
    if length is not None:
        lines.append(f"Content-Length: {length}")
    if request_id:
        lines.append("X-Request-Id: " + request_id)
    if status == 401:
        lines.append("WWW-Authenticate: Bearer")
    if status == 429:
        lines.append("Retry-After: 1")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")


async def _json(writer, status, data, request_id=None):
    body = _encode(data)
    writer.write(_headers(status, "application/json", len(body), request_id) + body)
    await writer.drain()


async def _event(writer, data):
    writer.write(b"data: " + (_encode(data) if data is not None else b"[DONE]") + b"\n\n")
    await writer.drain()


async def _read_head(reader):
    # One request per connection. No persistence, pipelining or transfer coding.
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except asyncio.LimitOverrunError:
        raise APIError(431, "Request headers too large") from None
    if len(head) > _HEADER_BYTES:
        raise APIError(431, "Request headers too large")
    lines = head[:-4].split(b"\r\n")
    try:
        method, path, version = lines[0].decode("ascii").split(" ")
    except ValueError:
        raise APIError(400, "Malformed request line") from None
    if version not in ("HTTP/1.0", "HTTP/1.1") or not path.startswith("/"):
        raise APIError(400, "Expected a local HTTP/1.x path")
    headers = {}
    for line in lines[1:]:
        name, sep, value = line.partition(b":")
        name = name.lower()
        if (not sep or not re.fullmatch(rb"[a-z0-9!#$%&'*+.^_`|~-]+", name) or name in headers
                or b"\r" in value or b"\n" in value or b"\x00" in value):
            raise APIError(400, "Invalid or repeated HTTP header")
        headers[name] = value.strip(b" \t")
    if b"transfer-encoding" in headers or b"content-encoding" in headers:
        raise APIError(400, "Use an uncompressed fixed-length request")
    if b"expect" in headers:
        raise APIError(417, "Expect is unsupported")
    return method, path, headers


async def _read_body(reader, headers):
    length = headers.get(b"content-length")
    if length is None:
        raise APIError(411, "Content-Length is required")
    if not length.isdigit():
        raise APIError(400, "Invalid Content-Length")
    if len(length) > 10 or int(length) > _BODY_BYTES:
        raise APIError(413, "Request body too large")
    if headers.get(b"content-type", b"").partition(b";")[0].strip().lower() != b"application/json":
        raise APIError(415, "Expected application/json")
    raw = await reader.readexactly(int(length))
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        raise APIError(400, "Malformed JSON or duplicate object key") from None


async def _deliver(job: Session, writer):
    req = job.request
    if req.stream:
        writer.write(_headers(200, "text/event-stream; charset=utf-8", request_id=job.id))
        await writer.drain()
        if req.chat:
            await _event(writer, job.response(role=True))
    parts = []
    while True:
        item = await job.output.get()
        if isinstance(item, APIError):
            if not req.stream:
                raise item
            await _event(writer, item.body)
            await _event(writer, None)
            return
        text, reason = item
        if req.stream:
            if text:
                await _event(writer, job.response(text))
            if reason:
                await _event(writer, job.response(reason=reason))
                if req.include_usage:
                    await _event(writer, job.response(usage_only=True))
                await _event(writer, None)
                return
        else:
            parts.append(text)
            if reason:
                await _json(writer, 200, job.response("".join(parts), reason), job.id)
                return


async def _watch(job, reader, writer):
    # Notice a closed client during prefill and nonstreaming generation too.
    send = asyncio.create_task(_deliver(job, writer))
    closed = asyncio.create_task(reader.read(1))
    try:
        done, _ = await asyncio.wait((send, closed), return_when=asyncio.FIRST_COMPLETED)
        if send in done:
            await send
    finally:
        job.cancelled = True
        send.cancel()
        closed.cancel()
        await asyncio.gather(send, closed, return_exceptions=True)


class InferenceServer:
    """Single-model local server. Use 'async with server.listen()' to own its lifetime."""
    def __init__(
        self,
        model: CausalLM | ParallelLM,
        *,
        model_id: str = "hemera-mini",
        tokenizer: ByteTokenizer | BPETokenizer | HFTokenizer | None = None,
        max_batch_size: int = 8,
        max_batch_tokens: int | None = None,
        page_size: int = 4,
        num_pages: int | None = None,
        max_requests: int = 32,
        max_tokens: int = 256,
        timeout: float = 60.0,
        api_key: str | None = None,
        profile=None,
        device: str | None = None,
        share_prefix: bool = True,
        kv_dtype: Literal["float32", "float16", "int4", "int8"] | None = None,
    ):
        if not isinstance(model_id, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", model_id):
            raise ValueError("Expected a short model ID of letters, digits, dots, dashes or underscores")
        if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Expected a positive timeout")
        if api_key is not None and (not api_key or not api_key.isascii() or not api_key.isprintable()
                                    or any(c.isspace() for c in api_key)):
            raise ValueError("Expected a nonempty ASCII bearer token without whitespace")
        self.model_id = model_id
        self._auth = None if api_key is None else b"Bearer " + api_key.encode("ascii")
        if tokenizer is None and isinstance(model,ParallelLM):
            tokenizer = model.tokenizer
        self.tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        if self.tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError("Tokenizer and model vocabulary sizes differ")
        self._model = dict(id=model_id, object="model", created=int(time.time()), owned_by="hemera")
        self._limit = _positive("max_tokens", max_tokens)
        self._timeout = timeout
        capacity = _positive("max_requests", max_requests)
        batch = ContinuousBatcher(model, max_batch_size=max_batch_size, max_batch_tokens=max_batch_tokens,
                                  page_size=page_size, num_pages=num_pages, device=device,
                                  share_prefix=share_prefix, kv_dtype=kv_dtype)
        self._scheduler = Scheduler(batch, self.tokenizer, capacity, profile)
        self._clients: set[asyncio.Task] = set()
        self._socket: asyncio.Server | None = None
        self._used = False

    @property
    def port(self) -> int:
        if self._socket is None:
            raise RuntimeError("Server is not listening")
        return self._socket.sockets[0].getsockname()[1]

    def metrics(self):
        """Snapshot of generation counts, latencies and last complete scheduler tick."""
        return self._scheduler.metrics()

    @asynccontextmanager
    async def listen(self, host: str = "127.0.0.1", port: int = 0):
        if self._used:
            raise RuntimeError("Create a new InferenceServer for each listener")
        self._used = True
        try:
            self._socket = await asyncio.start_server(self._accept, host, port, limit=_HEADER_BYTES)
        except BaseException:
            self._scheduler.batch.close()
            raise
        worker = asyncio.create_task(self._scheduler.run(), name="hemera-batcher")
        try:
            yield self
        finally:
            self._socket.close()
            self._socket.close_clients()
            self._scheduler.stop()
            for task in self._clients:
                task.cancel()
            await asyncio.gather(*self._clients, return_exceptions=True)
            await worker
            self._scheduler.batch.close()
            await self._socket.wait_closed()
            self._socket = None

    def _accept(self, reader, writer):
        if len(self._clients) >= self._scheduler.capacity * 2 + 16 or self._scheduler.closed:
            writer.write(_headers(503, "application/json", 2) + b"{}")
            writer.close()
            return
        task = asyncio.create_task(self._handle(reader, writer))
        self._clients.add(task)
        task.add_done_callback(self._clients.discard)

    async def _handle(self, reader, writer):
        streaming = False
        try:
            async with asyncio.timeout(self._timeout):
                method, path, headers = await _read_head(reader)
                if self._auth is not None and not hmac.compare_digest(headers.get(b"authorization", b""), self._auth):
                    raise APIError(401, "Invalid bearer token")
                if path in _GENERATE:
                    if method != "POST":
                        raise APIError(405, "Use POST")
                    body = await _read_body(reader, headers)
                    fields = (body, path == _GENERATE[1], self.model_id, self.tokenizer, self._limit)
                    if isinstance(self.tokenizer, (BPETokenizer,HFTokenizer)):
                        req = await asyncio.to_thread(parse_request, *fields)
                    else:
                        req = parse_request(*fields)
                    job = self._scheduler.submit(req)
                    streaming = req.stream
                    await _watch(job, reader, writer)
                elif method != "GET":
                    raise APIError(405, "Use GET")
                elif path == "/health":
                    if self._scheduler.failed:
                        raise APIError(503, "Decoder unavailable")
                    await _json(writer, 200, {"status": "ok", "model": self.model_id})
                elif path == "/metrics":
                    await _json(writer, 200, self.metrics())
                elif path == "/v1/models":
                    await _json(writer, 200, {"object": "list", "data": [self._model]})
                elif path == "/v1/models/" + self.model_id:
                    await _json(writer, 200, self._model)
                else:
                    raise APIError(404, "Unknown path")
        except (APIError, TimeoutError) as exc:
            error = exc if isinstance(exc, APIError) else APIError(408, "Request deadline exceeded")
            with suppress(OSError, TimeoutError):
                async with asyncio.timeout(1):
                    if streaming:
                        await _event(writer, error.body)
                        await _event(writer, None)
                    else:
                        await _json(writer, error.status, error.body)
        except (asyncio.IncompleteReadError, OSError):
            pass
        finally:
            writer.close()
            with suppress(OSError, TimeoutError):
                async with asyncio.timeout(1):
                    await writer.wait_closed()
