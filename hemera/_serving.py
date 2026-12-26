"""An asyncio scheduler with exclusive ownership of the paged batcher."""
import asyncio
from dataclasses import asdict
import logging
from time import monotonic

from ._completions import APIError, Completion, Request
from .inference import ContinuousBatcher, PagedKVCache


class Session(Completion):
    def __init__(self, request: Request):
        super().__init__(request)
        self.started = monotonic()
        self.key: int | None = None
        self.cancelled = False
        self.output: asyncio.Queue[tuple[str, str | None] | APIError] = asyncio.Queue(64)

    def fail(self, error: APIError):
        while not self.output.empty():
            self.output.get_nowait()
        self.output.put_nowait(error)


class Scheduler:
    def __init__(self, batch: ContinuousBatcher, tokenizer, capacity: int, profile=None):
        self.batch, self.tokenizer, self.capacity = batch, tokenizer, capacity
        self._profile = profile
        self._ready = asyncio.Event()
        self._live: dict[str, Session] = {}
        self._last = batch.stats
        self.closed = False
        self.failed = False
        self.accepted = self.completed = self.cancelled = self.rejected = self.errors = 0
        self.tokens = self._first = 0
        self._latency = self._ttft = 0.

    def metrics(self):
        cache = self.batch.cache
        assert isinstance(cache, PagedKVCache)
        return dict(batch=asdict(self._last), capacity=self.capacity, outstanding=len(self._live),
                    accepted=self.accepted, completed=self.completed, cancelled=self.cancelled,
                    rejected=self.rejected, failed=self.errors, generated_tokens=self.tokens,
                    mean_first_token_ms=1000 * self._ttft / self._first if self._first else None,
                    mean_completion_ms=1000 * self._latency / self.completed if self.completed else None,
                    device=cache.backend if cache._mesh is not None else str(cache.device), transfers=cache.transfers,
                    prefix=cache.prefix_stats, execution=cache.execution_stats,
                    kv_dtype=cache.kv_dtype, kv_bytes=cache.nbytes, weight_bytes=cache.weight_bytes)

    def submit(self, request: Request) -> Session:
        if self.closed or self.failed:
            raise APIError(503, "Inference unavailable")
        if len(self._live) >= self.capacity:
            self.rejected += 1
            raise APIError(429, "Generation queue is full", code="queue_full")
        cache = self.batch.cache
        if cache.reservation(len(request.tokens), request.limit) > cache.capacity:
            raise APIError(400, "Request cannot fit in the KV pool", code="insufficient_pages")
        job = Session(request)
        self._live[job.id] = job
        self.accepted += 1
        self._ready.set()
        return job

    def stop(self):
        self.closed = True
        self._ready.set()

    def _remove(self, job: Session):
        self._live.pop(job.id)
        if job.key is not None:
            self.batch.cancel(job.key)

    def _progress(self, job, event):
        if not job.count:
            self._first += 1
            self._ttft += monotonic() - job.started
        self.tokens += 1
        job.count += 1
        piece = b"" if event.finish_reason=="eos" else self.tokenizer.token_bytes(event.token_id)
        text, stopped = job.decoder.push(piece, event.finish_reason is not None)
        reason = "stop" if stopped or event.finish_reason=="eos" else event.finish_reason
        try:
            if text or reason:
                job.output.put_nowait((text, reason))
        except asyncio.QueueFull:
            # One slow reader must never stall the other slots in this batch.
            job.fail(APIError(503, "Client could not keep up with generation"))
            self._remove(job)
            self.cancelled += 1
            return
        if reason:
            self._remove(job)
            self.completed += 1
            self._latency += monotonic() - job.started

    async def run(self):
        try:
            while not self.closed:
                if not self._live:
                    self._ready.clear()
                    await self._ready.wait()
                    continue
                active = {}
                for job in tuple(self._live.values()):
                    if job.cancelled:
                        self._remove(job)
                        self.cancelled += 1
                        continue
                    if job.key is None:
                        req = job.request
                        job.key = self.batch.submit(req.tokens, req.limit, temperature=req.temperature,
                                                    top_k=req.top_k, seed=req.seed)
                    active[job.key] = job
                if active:
                    # Exactly one tick may be in flight. Arrivals and disconnects
                    # touch only the event-loop registry until the tick returns.
                    events = await asyncio.to_thread(self.batch.step)
                    for event in events:
                        job = active[event.request_id]
                        if not job.cancelled:
                            self._progress(job, event)
                    if self._profile is not None:
                        self._profile.step()
                self._last = self.batch.stats
        except Exception:
            self.failed = True
            logging.getLogger(__name__).exception("Decoder stopped")
        finally:
            for job in tuple(self._live.values()):
                self._remove(job)
                if self.failed:
                    self.errors += 1
                else:
                    self.cancelled += 1
                job.fail(APIError(503, "Inference unavailable"))
            self._last = self.batch.stats
