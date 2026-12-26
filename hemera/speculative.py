"""Single-request speculative decoding over private paged caches.

The target samples every emitted token. Drafting uses a copy of its RNG state,
so rejected proposals never consume a draw from the target stream.
"""

import codecs
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, field
import math
from random import Random
from threading import Lock
from typing import Literal

from . import profiler
from ._prefix import History, PagePlan
from .inference import PagedKVCache, _ids, _positive
from .nn.decoder import _sample_token
from .parallel import ParallelLM
from .tensor import _LIMIT


@dataclass(slots=True)
class SpeculativeStats:
    """Counters for the latest request. Forward counts include prompt prefill."""

    generated: int = 0
    proposed: int = 0
    accepted: int = 0
    corrections: int = 0
    bonuses: int = 0
    target_forwards: int = 0
    draft_forwards: int = 0
    target_rows: int = 0
    draft_rows: int = 0
    replays: int = 0
    target_kv_bytes: int = 0
    draft_kv_bytes: int = 0
    peak_pages: int = 0
    widths: dict[int, int] = field(default_factory=dict)
    target_transfers: dict[str, int] = field(default_factory=dict)
    draft_transfers: dict[str, int] = field(default_factory=dict)
    target_execution: dict[str, int] = field(default_factory=dict)
    draft_execution: dict[str, int] = field(default_factory=dict)

    @property
    def acceptance_rate(self):
        return self.accepted / self.proposed if self.proposed else None

    @property
    def verification_steps(self):
        return sum(self.widths.values())

    def summary(self):
        return dict(
            **asdict(self),
            acceptance_rate=self.acceptance_rate,
            verification_steps=self.verification_steps,
            discarded=self.proposed - self.accepted,
        )


class _Width:
    """Grow on full matches and skip several steps after repeated misses."""

    def __init__(self, limit, adaptive):
        self.limit = limit
        self.adaptive = adaptive
        self.width = min(3, limit) if adaptive else limit
        self.misses = self.cooldown = 0

    def next(self):
        if self.cooldown:
            self.cooldown -= 1
            return 0
        return self.width

    def observe(self, accepted, proposed):
        if not self.adaptive:
            return
        self.misses = 0 if accepted else self.misses + 1
        if accepted == proposed:
            self.width = min(self.width + 1, self.limit)
        elif accepted * 2 < proposed:
            self.width = max(1, self.width // 2)
        else:
            self.width = max(1, self.width - 1)
        if self.misses >= 2:
            self.cooldown = 2 ** min(self.misses - 1, 3)


class _Lookup:
    """Find the latest earlier occurrence of the longest matching suffix."""

    def __init__(self):
        self.index = {}
        self.indexed = 0

    def propose(self, ids, limit):
        n = len(ids)
        for end in range(max(1, self.indexed), n):
            for length in range(1, min(6, end) + 1):
                self.index[tuple(ids[end - length : end])] = end
        self.indexed = n
        for length in range(min(6, n), 0, -1):
            start = self.index.get(tuple(ids[-length:]))
            if start is not None:
                # Overlap supports periodic runs even when fewer than limit
                # tokens follow the matching prefix in the current history.
                return [ids[start + i % (n - start)] for i in range(limit)]
        return []


class _Block:
    """Unpublished rows in the free tail of an exclusive one-slot cache.

    The current page table stays pinned throughout verification. Sliding
    eviction waits until commit, even if the draft crosses a page boundary.
    """

    def __init__(self, cache: PagedKVCache):
        self.cache = cache
        self.history = cache._live.get(0, History())
        self.initial = len(self.history.ids)
        self.peak_pages = len(self.history.pages)

    @property
    def room(self):
        cache = self.cache
        return min(
            cache.num_pages * cache.page_size - len(self.history.ids),
            cache.config.context_length - self.history.base - len(self.history.ids),
        )

    def forward(self, ids, greedy, *, verify=False):
        cache = self.cache
        if len(ids) > self.room:
            raise BufferError("Speculation exceeds the uncommitted KV tail")
        plan = PagePlan(
            {0: self.history},
            [(0, ids)],
            cache.page_size,
            cache.num_pages,
            False,
            cache.window,
            all_rows=verify,
        )
        assert cache._mesh is not None
        rows = cache._mesh.forward(plan, greedy)
        self.history = History(self.history.ids + tuple(ids), plan.spans[0].pages, self.history.base)
        self.peak_pages = len(self.history.pages)
        return rows

    def commit(self, count):
        cache = self.cache
        end = self.initial + count
        if count < 0 or end > len(self.history.ids):
            raise ValueError("Cannot commit an unverified row")
        drop = max(0, end - cache.window + 1) // cache.page_size if cache.window else 0
        offset = drop * cache.page_size
        pages = self.history.pages[drop : cache.pages_for(end)]
        cache._live[0] = History(self.history.ids[offset:end], pages, self.history.base + offset)
        cache._refs = Counter(pages)


class _Sampler:
    def __init__(self, model, temperature, top_k, seed, eos_id):
        self.vocab = model.config.vocab_size
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Expected a finite nonnegative temperature")
        self.temperature = temperature
        self.k = self.vocab if top_k is None else _positive("top_k", top_k)
        if self.k > self.vocab or (
            eos_id is not None and (type(eos_id) is not int or not 0 <= eos_id < self.vocab)
        ):
            raise ValueError("Invalid top_k or EOS token")
        self.stops = model.eos_ids if eos_id is None else (eos_id,)
        self.rng = Random(seed)

    def greedy(self, cache):
        return self.temperature == 0 and cache._mesh is not None and cache._mesh.decoder is not None

    def pick(self, data, row, greedy, rng):
        if greedy:
            return int(data[row])
        scores = memoryview(data)[row * self.vocab : (row + 1) * self.vocab]
        return _sample_token(scores, self.temperature, self.k, rng)


def _catch_up(cache, history, greedy):
    """Fill missing committed rows. The latest output predicts the next token."""
    start = cache.length(0)
    calls = rows = 0
    if start >= len(history):
        raise RuntimeError("No pending token for this decode step")
    while True:
        part = cache.chunk(0, history, cache.token_limit)
        scores = cache._append({0: part.tokens}, greedy)._read()
        start += len(part.tokens)
        rows += len(part.tokens)
        calls += 1
        if start >= len(history):
            return scores, calls, rows


class SpeculativeDecoder:
    """Borrow a target and a draft model or use draft="lookup" for prompt reuse.

    One request runs at a time. Each stream opens its own caches and releases
    them on completion, failure or close. Model lifetimes stay with the caller.
    """

    def __init__(
        self,
        target: ParallelLM,
        draft: ParallelLM | Literal["lookup"],
        *,
        draft_tokens: int = 3,
        adaptive: bool = True,
        page_size: int = 16,
    ):
        if not isinstance(target, ParallelLM) or (not isinstance(draft, ParallelLM) and draft != "lookup"):
            raise TypeError("Expected ParallelLM target and draft, or draft='lookup'")
        if isinstance(draft, ParallelLM):
            a, b = target.tokenizer, draft.tokenizer
            if (
                target.config.vocab_size != draft.config.vocab_size
                or (a is None) != (b is None)
                or (
                    a is not None
                    and b is not None
                    and (a._bytes != b._bytes or a.special_ids != b.special_ids)
                )
            ):
                raise ValueError("Target and draft must share the same token IDs")
        self.target, self.draft = target, draft
        self.page_size = _positive("page_size", page_size)
        self.draft_tokens = _positive("draft_tokens", draft_tokens)
        if type(adaptive) is not bool:
            raise ValueError("Expected boolean adaptive")
        self.adaptive = adaptive
        self._lock = Lock()
        self.stats = SpeculativeStats()

    def generate(self, prompt, max_new_tokens=32, **sampling):
        """Match ParallelLM.generate's text and token-ID return conventions."""
        if isinstance(prompt, str):
            return "".join(self.stream(prompt, max_new_tokens, **sampling))
        ids = list(prompt)
        return ids + list(self.stream(ids, max_new_tokens, **sampling))

    def stream(self, prompt, max_tokens=32, *, temperature=0.0, top_k=None, seed=None, eos_id=None):
        """Yield verified IDs or decoded UTF-8 fragments. Close on early exit."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("A speculative request is already active")
        try:
            self.stats = SpeculativeStats()
            if type(max_tokens) is not int or max_tokens < 0:
                raise ValueError("Expected a nonnegative generation length")
            model = self.target
            if model._closed or (isinstance(self.draft, ParallelLM) and self.draft._closed):
                raise RuntimeError("Closed parallel model")
            text = isinstance(prompt, str)
            ids = _ids(model._encode(prompt) if text else prompt, model.config.vocab_size)
            sampler = _Sampler(model, temperature, top_k, seed, eos_id)
            if not max_tokens:
                return
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            with closing(self._tokens(ids, max_tokens, sampler)) as tokens:
                for i in tokens:
                    if not text:
                        yield i
                    elif model.tokenizer is not None and i not in model.tokenizer.special_ids:
                        if part := decoder.decode(model.tokenizer.token_bytes(i)):
                            yield part
            if text and (tail := decoder.decode(b"", final=True)):
                yield tail
        finally:
            self._lock.release()

    def _tokens(self, ids, maximum, sampler):
        stats = self.stats
        target, draft = self.target, self.draft
        history = ids[-target.config.context_length :]
        length = len(history) + maximum - 1
        lookup = _Lookup() if draft == "lookup" else None
        with ExitStack() as stack:

            def open_cache(model):
                return stack.enter_context(
                    model.cache(
                        page_size=self.page_size,
                        num_pages=model.cache_pages(length, self.page_size),
                        max_sequences=1,
                        share_prefix=False,
                    )
                )

            main = open_cache(target)
            stats.target_kv_bytes = main.nbytes
            helper = None
            policy = _Width(self.draft_tokens, self.adaptive)
            greedy = sampler.greedy(main)
            try:
                while stats.generated < maximum:
                    previous = stats.target_rows
                    replays = stats.replays
                    accepted = 0
                    proposals = []
                    staged = None
                    with profiler.record_function("speculative step", category="inference") as trace:
                        # Only a pending, already verified token may start a block.
                        # Prefill and context replays always use ordinary attention.
                        block = _Block(main)
                        cap = min(
                            policy.next(),
                            maximum - stats.generated - 1,
                            block.room - 1,
                            main.token_limit - 1,
                            _LIMIT // sampler.vocab - 1,
                        )
                        if not stats.generated or main.length(0) == target.config.context_length:
                            cap = 0
                        if isinstance(draft, ParallelLM):
                            cap = min(cap, draft.config.context_length - len(history) + 1)
                        if cap > 0:
                            if lookup is not None:
                                proposals = lookup.propose(history, cap)
                                for j, token in enumerate(proposals):
                                    if token in sampler.stops:
                                        proposals = proposals[: j + 1]
                                        break
                            else:
                                if helper is None:
                                    helper = open_cache(draft)
                                    stats.draft_kv_bytes = helper.nbytes
                                proposals, staged = self._propose(helper, history, cap, sampler)

                        if proposals:
                            accepted, emitted = self._verify(
                                block, history[-1], proposals, staged, greedy, sampler
                            )
                            policy.observe(accepted, len(proposals))
                        else:
                            if main.length(0) == target.config.context_length:
                                main.release(0)
                                history = history[-target.config.context_length :]
                                stats.replays += 1
                            scores, calls, rows = _catch_up(main, history, greedy)
                            stats.target_forwards += calls
                            stats.target_rows += rows
                            emitted = [sampler.pick(scores, 0, greedy, sampler.rng)]
                        history.extend(emitted)
                        peak = max(block.peak_pages, main.used_units)
                        if helper is not None:
                            peak += staged.peak_pages if staged is not None else helper.used_units
                        stats.peak_pages = max(stats.peak_pages, peak)
                        if trace is not None:
                            trace.update(
                                generated=len(emitted),
                                forwarded=stats.target_rows - previous,
                                replays=stats.replays - replays,
                                pages=peak,
                                sequences=1,
                                proposed=len(proposals),
                                accepted=accepted,
                                next_width=0 if policy.cooldown else policy.width,
                            )
                    for token in emitted:
                        stats.generated += 1
                        yield token
                    if emitted[-1] in sampler.stops:
                        return
            finally:
                stats.target_transfers = main.transfers
                stats.target_execution = main.execution_stats
                if helper is not None:
                    stats.draft_transfers = helper.transfers
                    stats.draft_execution = helper.execution_stats

    def _verify(self, block, pending, proposals, staged, greedy, sampler):
        """Choose only along the matching causal path, committing each cache once."""
        stats = self.stats
        accepted = 0
        with profiler.record_function("verify draft", category="inference", proposals=len(proposals)):
            scores = block.forward([pending, *proposals], greedy, verify=True)
        emitted = []
        for i in range(len(proposals) + 1):
            chosen = sampler.pick(scores, i, greedy, sampler.rng)
            emitted.append(chosen)
            if i == len(proposals):
                stats.bonuses += 1
                break
            if chosen != proposals[i]:
                stats.corrections += 1
                break
            accepted += 1
            if chosen in sampler.stops:
                break
        # The last draft choice has not passed through the
        # draft model yet. Catch it up on the next round.
        block.commit(1 + accepted)
        if staged is not None:
            staged.commit(min(accepted, len(proposals) - 1))
        n = len(proposals)
        stats.widths[n] = stats.widths.get(n, 0) + 1
        stats.target_forwards += 1
        stats.target_rows += n + 1
        stats.proposed += n
        stats.accepted += accepted
        return accepted, emitted

    def _propose(self, helper, history, cap, sampler):
        # Matching random streams couple proposal and target choices while
        # preserving seeded target sampling even if the very first ID differs.
        rng = sampler.rng
        if sampler.temperature:
            rng = Random(0)
            rng.setstate(sampler.rng.getstate())
        greedy = sampler.greedy(helper)
        with profiler.record_function("draft tokens", category="inference") as trace:
            scores, calls, rows = _catch_up(helper, history, greedy)
            staged = _Block(helper)
            proposals = [sampler.pick(scores, 0, greedy, rng)]
            while len(proposals) < cap and staged.room and proposals[-1] not in sampler.stops:
                scores = staged.forward([proposals[-1]], greedy)
                proposals.append(sampler.pick(scores, 0, greedy, rng))
                calls += 1
                rows += 1
            self.stats.draft_forwards += calls
            self.stats.draft_rows += rows
            if trace is not None:
                trace.update(forwards=calls, rows=rows, proposed=len(proposals))
        return proposals, staged
