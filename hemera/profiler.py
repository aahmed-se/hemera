"""Bounded host traces, training counters and Perfetto-compatible JSON."""
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict
from functools import wraps
import json
import math
from pathlib import Path
import platform
import sys
import threading
from time import perf_counter_ns
from typing import Any

from ._files import atomic_write
from .storage import profile_storage, _profile as _storage

_active: ContextVar[Profile | None] = ContextVar("hemera_profile", default=None)
_wire: ContextVar[dict | None] = ContextVar("hemera_wire", default=None)


def _write(path, value):
    with atomic_write(path, binary=False) as f:
        json.dump(value, f, allow_nan=False, separators=(",", ":"))


def _peak_rss():
    try:
        from resource import RUSAGE_SELF, getrusage
    except ImportError:
        return None
    return getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def _percentile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1] if values else None


def _instant():
    p = _active.get()
    return p if p and p.recording else None


def record_function(name: str, *, category="user", **fields):
    """Record a labeled scope. Only pass JSON-safe metadata, never tensor values."""
    p = _instant()
    return p.span(name, category, **fields) if p else nullcontext(None)


def _trace(name, category):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            p = _instant()
            if p is None:
                return fn(*args, **kwargs)
            with p.span(name, category):
                return fn(*args, **kwargs)
        return wrapped
    return decorate


def _collective(fn):
    @wraps(fn)
    def wrapped(group, *args, **kwargs):
        p = _instant()
        if p is None:
            return fn(group, *args, **kwargs)
        name = args[0] if fn.__name__ == "_exchange" else kwargs.get("tag", fn.__name__.lstrip("_"))
        with p.span(str(name), "collective", sequence=group._seq + 1, transport=group.transport,
                    sent_bytes=0, received_bytes=0, send_us=0., receive_us=0.) as fields:
            token = _wire.set(fields)
            try:
                return fn(group, *args, **kwargs)
            finally:
                _wire.reset(token)
    return wrapped


def _send(stream, buf):
    wire = _wire.get()
    if wire is None:
        return stream.sendall(buf)
    start = perf_counter_ns()
    stream.sendall(buf)
    wire["send_us"] += (perf_counter_ns() - start) / 1000
    wire["sent_bytes"] += memoryview(buf).nbytes


def _receive_into(stream, buf):
    wire = _wire.get()
    if wire is None:
        return stream.recv_into(buf)
    start = perf_counter_ns()
    n = stream.recv_into(buf)
    wire["receive_us"] += (perf_counter_ns() - start) / 1000
    wire["received_bytes"] += n
    return n


class Profile:
    """A one-shot capture. Trainer advances the schedule at each successful update."""
    def __init__(self, *, warmup: int = 0, active: int | None = None, max_events: int = 100_000,
                 rank: int = 0, shapes: bool = False):
        if (type(warmup) is not int or warmup < 0 or type(rank) is not int or rank < 0
                or type(max_events) is not int or max_events < 1 or type(shapes) is not bool
                or active is not None and (type(active) is not int or active < 1)):
            raise ValueError("Invalid profiler schedule or event limit")
        self.warmup, self.active, self.max_events, self.rank, self.shapes = warmup, active, max_events, rank, shapes
        self._steps = self.dropped = 0
        self._start: int | None = None
        self._running = False
        self._events: list[dict[str, Any]] = []
        self._threads: dict[int, str] = {}
        self._lock = threading.Lock()
        self._rss = None

    def __enter__(self):
        if _active.get() is not None or self._start is not None:
            raise RuntimeError("Use one fresh profile per capture")
        self._start = perf_counter_ns()
        self._running = True
        self._token = _active.set(self)
        return self

    def __exit__(self, *exc):
        self._running = False
        _active.reset(self._token)
        self._rss = _peak_rss()

    @property
    def recording(self):
        return self._running and self._steps >= self.warmup and (
            self.active is None or self._steps < self.warmup + self.active)

    def step(self):
        """Advance a manual loop once. Trainer calls this automatically."""
        if not self._running:
            raise RuntimeError("Profile is not running")
        self._steps += 1

    def _add(self, event):
        with self._lock:
            if len(self._events) >= self.max_events:
                self.dropped += 1
                return
            tid = threading.get_native_id()
            self._threads[tid] = threading.current_thread().name
            event.update(pid=self.rank + 1, tid=tid)
            self._events.append(event)

    def _complete(self, name, category, start, end, fields):
        assert self._start is not None
        self._add(dict(ph="X", name=name, cat=category, ts=(start-self._start)/1000,
                       dur=(end-start)/1000, args=fields))

    @contextmanager
    def span(self, name, category, **fields):
        start = perf_counter_ns()
        fields["iteration"] = self._steps
        try:
            yield fields
        except BaseException as exc:
            fields["error"] = type(exc).__name__
            raise
        finally:
            self._complete(name, category, start, perf_counter_ns(), fields)

    def counter(self, name, **values):
        if not self.recording:
            return
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values.values()):
            raise ValueError("Expected finite counter values")
        assert self._start is not None
        self._add(dict(ph="C", name=name, cat="counter", ts=(perf_counter_ns()-self._start)/1000, args=values))

    def trace(self):
        with self._lock:
            meta = [dict(ph="M", name="process_name", pid=self.rank+1, tid=0, args=dict(name=f"Rank {self.rank}"))]
            meta.extend(dict(ph="M", name="thread_name", pid=self.rank+1, tid=tid, args=dict(name=name))
                        for tid, name in self._threads.items())
            return dict(traceEvents=meta + sorted(self._events, key=lambda evt: evt["ts"]),
                        displayTimeUnit="ms", hemera=dict(rank=self.rank, dropped=self.dropped))

    def export_chrome_trace(self, path):
        """Export a local Chrome trace for Perfetto. Times are host monotonic intervals."""
        _write(path, self.trace())

    def summary(self) -> dict[str, Any]:
        with self._lock:
            events = [e for e in self._events if e["ph"] == "X"]
        rows = defaultdict(list)
        ops = Counter()
        traffic = Counter()
        steps: list[dict[str, Any]] = []
        for event in events:
            fields = event["args"]
            rows[event["cat"], event["name"]].append(event["dur"])
            if event["cat"] == "native":
                ops.update(fields.get("ops", {}))
            if event["cat"] == "collective":
                for k in ("sent_bytes", "received_bytes", "send_us", "receive_us"):
                    traffic[k] += fields[k]
            if event["cat"] == "training" and "tokens" in fields:
                steps.append(dict(duration_us=event["dur"], **fields))
        batches = [e for e in events if e["cat"] == "inference" and e["name"] in ("continuous batch", "speculative step")
                   and {"generated", "forwarded", "replays", "pages", "sequences"} <= e["args"].keys()
                   and "error" not in e["args"]]
        inference: dict[str, Any] = {}
        if batches:
            durations = [b["dur"] for b in batches]
            emitted = sum(b["args"]["generated"] for b in batches)
            inference = dict(ticks=len(batches), generated=emitted,
                             forwarded=sum(b["args"]["forwarded"] for b in batches),
                             replays=sum(b["args"]["replays"] for b in batches),
                             peak_pages=max(b["args"]["pages"] for b in batches),
                             peak_batch=max(b["args"]["sequences"] for b in batches),
                             tokens_per_second=emitted * 1e6 / sum(durations) if sum(durations) else None,
                             p50_us=_percentile(durations, .5), p95_us=_percentile(durations, .95))
            speculation = [b["args"] for b in batches if b["name"] == "speculative step"
                           and {"proposed", "accepted"} <= b["args"].keys()]
            if speculation:
                proposed = sum(s["proposed"] for s in speculation)
                accepted = sum(s["accepted"] for s in speculation)
                inference.update(speculative_steps=len(speculation), proposed=proposed,
                                 accepted=accepted, discarded=proposed-accepted,
                                 verification_steps=sum(s["proposed"] > 0 for s in speculation),
                                 acceptance_rate=accepted/proposed if proposed else None)
            resident = [e["args"] for e in events if e["cat"] == "inference"
                        and e["name"] == "resident decoder" and "error" not in e["args"]
                        and {"device", "input_bytes", "output_bytes"} <= e["args"].keys()]
            if resident:
                inference.update(devices=sorted({r["device"] for r in resident}),
                                 input_bytes=sum(r["input_bytes"] for r in resident),
                                 logit_bytes=sum(r["output_bytes"] for r in resident if not r.get("greedy")),
                                 token_id_bytes=sum(r["output_bytes"] for r in resident if r.get("greedy")),
                                 partitions=max(r.get("partitions", 1) for r in resident),
                                 device_reductions=sum(r.get("device_reductions", 0) for r in resident),
                                 peak_attention_splits=max(r.get("attention_splits", 1) for r in resident),
                                 kv_only_tiles=sum(bool(r.get("kv_only")) for r in resident),
                                 submissions=sum(r.get("submissions", 0) for r in resident))
        branches = [e["args"] for e in events if e["cat"]=="inference" and
                    e["name"]=="tensor parallel branch" and "error" not in e["args"]]
        if branches and batches:
            inference.update(mesh_ranks=max(b["ranks"] for b in branches),
                             all_reduces=sum(b["ranks"]>1 for b in branches),
                             collective_bytes=sum(b["collective_bytes"] for b in branches))
        timings = [s["duration_us"] for s in steps]
        tokens = sum(s["tokens"] for s in steps)
        table: list[dict[str, Any]] = [dict(category=cat, name=name, calls=len(times), total_us=sum(times),
                      p50_us=_percentile(times, .5), p95_us=_percentile(times, .95), max_us=max(times))
                 for (cat, name), times in rows.items()]
        return dict(rank=self.rank, system=platform.system(), machine=platform.machine(), peak_process_bytes=self._rss, dropped_events=self.dropped,
                    warmup=self.warmup, active=self.active, updates=len(steps), tokens=tokens,
                    tokens_per_second=tokens * 1e6 / sum(timings) if sum(timings) else None,
                    step_p50_us=_percentile(timings, .5), step_p95_us=_percentile(timings, .95),
                    communication=dict(traffic), graph_ops=dict(ops), steps=steps, inference=inference,
                    timings=sorted(table, key=lambda x: -x["total_us"]))

    def table(self, limit=20):
        rows = ["Scope                              Calls     Total ms       P95 ms"]
        for row in self.summary()["timings"][:limit]:
            label = row["category"] + "/" + row["name"]
            rows.append(f"{label[:34]:34} {row['calls']:5} {row['total_us']/1000:12.3f} {row['p95_us']/1000:12.3f}")
        if self.dropped:
            rows.append(f"Dropped {self.dropped} events. Totals cover retained events only.")
        return "\n".join(rows)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.export_chrome_trace(directory / f"rank-{self.rank}.trace.json")
        _write(directory / f"rank-{self.rank}.summary.json", self.summary())


def profile(*, warmup=0, active=None, max_events=100_000, rank=0, shapes=False):
    return Profile(warmup=warmup, active=active, max_events=max_events, rank=rank, shapes=shapes)


@contextmanager
def _update(trainer):
    p = _active.get()
    start = trainer.step
    try:
        if p is None or not p.recording:
            yield None
            return
        existing = _storage.get()
        with (profile_storage() if existing is None else nullcontext(existing)) as stats:
            before = asdict(stats)
            with p.span("update", "training", step=start + 1, precision=str(trainer.precision)) as fields:
                yield fields
            if trainer.step > start:
                p.counter("storage bytes per update", **{k: v - before[k] for k, v in asdict(stats).items()
                                                        if k.endswith("_bytes")})
                if trainer.shards is not None:
                    p.counter("optimizer bytes", local=trainer.shards.local_state_bytes)
    finally:
        if p and trainer.step > start:
            p.step()


def merge(directory, world_size) -> dict[str, Any]:
    """Combine traces after all workers save. Rank-local clocks start at the capture barrier."""
    if type(world_size) is not int or world_size < 1:
        raise ValueError("Expected a positive rank count")
    root = Path(directory)
    ranks, events = [], []
    for rank in range(world_size):
        summary = json.loads((root / f"rank-{rank}.summary.json").read_bytes())
        trace = json.loads((root / f"rank-{rank}.trace.json").read_bytes())
        if summary["rank"] != rank or trace["hemera"]["rank"] != rank:
            raise ValueError("Wrong rank in profile")
        events.extend(trace["traceEvents"])
        ranks.append(summary)
    by_step = defaultdict(dict)
    for report in ranks:
        for step in report["steps"]:
            by_step[step["step"]][report["rank"]] = step["duration_us"]
    skew = [dict(step=i, slowest_rank=max(times, key=lambda r: times[r]),
                 spread_us=max(times.values())-min(times.values())) for i, times in sorted(by_step.items())
            if len(times) == world_size]
    result = dict(ranks=ranks, step_skew=skew, dropped_events=sum(r["dropped_events"] for r in ranks))
    _write(root / "trace.json", dict(traceEvents=events, displayTimeUnit="ms",
                                     hemera=dict(clocks="relative per rank", ranks=world_size)))
    _write(root / "summary.json", result)
    from ._profile_report import render
    render(root / "report.html", ranks, events, skew)
    return result
