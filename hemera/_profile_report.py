"""Standalone training reports with expandable rank details and an SVG timeline."""
from html import escape
from ._files import atomic_write

_STYLE = """
*{box-sizing:border-box} body{margin:0;background:#f6f6f1;color:#132e32;font:15px/1.55 system-ui,sans-serif}
main{margin:auto;max-width:1180px;padding:40px 4% 68px}
header{border-top:5px solid #143b3d;padding-top:17px}
header b{font:700 13px ui-monospace,monospace;letter-spacing:2px;color:#107469}
h1{font-size:clamp(31px,5vw,51px);letter-spacing:-2px;line-height:1.1;margin:14px 0 10px}
h2{margin:30px 0 12px;font-size:20px;letter-spacing:-.4px}
p{margin:8px 0 16px;color:#53656a;max-width:88ch}
section,details{background:white;border:1px solid #dce3de;border-radius:12px;padding:16px 20px;overflow:auto;margin-top:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(172px,1fr));gap:12px;margin-top:22px}
.grid div{background:#153c3f;color:#c3dfd6;padding:16px 20px;border-radius:10px;font-size:13px}
strong{display:block;color:#fff;font-size:26px;font-weight:600}
table{border-collapse:collapse;width:100%;white-space:nowrap}
td,th{font-variant-numeric:tabular-nums;text-align:right;padding:8px 12px;border-bottom:1px solid #ebeeec}
th{font-size:12px;color:#546969}td:first-child,th:first-child{text-align:left;padding-left:0}
tr:last-child td{border:0} tr:hover{background:#f1faf6} summary{cursor:pointer;font-weight:650}
svg{min-width:720px;width:100%;font:12px ui-monospace,monospace;fill:#385256}
rect:hover{stroke:#153c3f;stroke-width:2}small{color:#4e676a}
.warning{padding:12px 16px;background:#ffebcf;color:#863b05}
"""

_COLORS = {"training": "#24484e", "data": "#689496", "compute": "#139881", "native": "#69b49a",
           "collective": "#e29945", "optimizer": "#6769ad", "checkpoint": "#b45152",
           "stream": "#198ead", "inference": "#167f77", "user": "#79527c"}


def _table(cols, rows):
    header = "".join(f"<th>{escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def _timeline(events):
    intervals = [e for e in events if e["ph"] == "X"]
    if not intervals:
        return "<p>No timed scopes were retained.</p>"
    start = min(e["ts"] for e in intervals)
    duration = max(1., max(e["ts"] + e["dur"] for e in intervals) - start)
    rows = {}
    lanes = {"paged forward": "paged forward", "draft tokens": "draft tokens",
             "verify draft": "verify draft", "speculative step": "decode step",
             "resident decoder": "resident"}
    colors = {"draft tokens": "#6769ad", "verify draft": "#167f77",
              "decode step": "#24484e", "resident": "#198ead"}
    for e in intervals:
        label = e["args"].get("lane", e["cat"]) if e["cat"] == "stream" else e["cat"]
        if e["cat"] == "inference":
            label = lanes.get(e["name"], label)
        if e["cat"] == "pipeline" and "stage" in e["args"]:
            label = f'stage {e["args"]["stage"]}'
        rows.setdefault((e["pid"]-1, label), []).append(e)
    height = 45 + len(rows)*27
    pieces = [f'<svg role="img" aria-label="Host timeline by rank and category" viewBox="0 0 1000 {height}">']
    for tick in range(6):
        x = 165 + 156*tick
        pieces.append(f'<text x="{x}" y="15" text-anchor="middle">{duration*tick/5000:.2f} ms</text>'
                      f'<path d="M{x} 22V{height}" stroke="#e1e7e4"/>')
    for i, ((rank, label), spans) in enumerate(sorted(rows.items())):
        y = 30 + 27*i
        pieces.append(f'<text x="1" y="{y+13}">R{rank}  {escape(str(label)[:15])}</text>')
        for e in spans[:1000]:
            x = 165 + 780*(e["ts"]-start)/duration
            w = max(.7, 780*e["dur"]/duration)
            color = _COLORS.get(e["cat"], "#767b80")
            if e["cat"] == "inference":
                color = colors.get(label, color)
            title = f'Rank {rank} · {e["name"]} · {e["dur"]/1000:.4f} ms'
            if e["cat"] == "pipeline":
                color = {"pipeline forward":"#107469", "pipeline backward":"#6769ad",
                         "pipeline head":"#e29945"}.get(e["name"], color)
                title += f' · {label} · microbatch {e["args"].get("microbatch")}'
            pieces.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="16" rx="2" fill="{color}">'
                          f'<title>{escape(title)}</title></rect>')
    return "".join(pieces) + "</svg>"


def _size(size):
    return "—" if size is None else f"{size/1048576:,.2f}"


def _ms(value):
    return "—" if value is None else f"{value/1000:,.3f}"


def render(path, ranks, events, skew):
    first = ranks[0]
    transports = sorted({str(e["args"]["transport"]) for e in events if "transport" in e["args"]})
    label = " · ".join(transports or ["Local capture"])
    updates = min(r["updates"] for r in ranks)
    rates = [r["tokens_per_second"] for r in ranks if r["tokens_per_second"] is not None]
    cards = [("Ranks", len(ranks)), ("Captured updates", updates),
             ("Tokens per second¹", f"{min(rates):,.0f}" if rates else "—"),
             ("Largest step spread", f"{max(s['spread_us'] for s in skew)/1000:.3f} ms" if skew else "—")]
    decode = first.get("inference") if len(ranks) == 1 and not updates else None
    title, unit = "Training profile", "updates"
    if decode:
        title, unit = "Inference profile", "ticks"
        rate = decode["tokens_per_second"]
        cards = [("Output tokens", decode["generated"]), ("Tokens per second¹", f"{rate:,.2f}" if rate is not None else "—"),
                 ("Peak batch size", decode["peak_batch"]), ("Peak KV pages", decode["peak_pages"])]
    text = [f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Hemera {title}</title><style>{_STYLE}</style><main><header><b>HEMERA / PROFILER</b>'
            f'<h1>{title}</h1><p>{escape(label)} · {escape(first["system"])} · {escape(first["machine"])}'
            f' · {first["warmup"]} warmup {unit}</p></header>']
    dropped = sum(r["dropped_events"] for r in ranks)
    if dropped:
        text.append(f'<p class="warning">Dropped {dropped:,} events. Statistics cover retained events only.</p>')
    text.append('<div class="grid">' + "".join(f"<div>{k}<strong>{escape(str(v))}</strong></div>" for k,v in cards) + "</div>")
    if decode:
        text.append("<h2>Scheduler</h2><section>")
        text.append(_table(["Ticks", "Forwarded tokens", "Window replays", "Tick p50 ms", "Tick p95 ms", "Peak RSS MiB"],
                           [(decode["ticks"], decode["forwarded"], decode["replays"], _ms(decode["p50_us"]),
                             _ms(decode["p95_us"]), _size(first["peak_process_bytes"]))]))
        text.append("</section><p>¹ Generated tokens divided by time inside captured scheduler ticks, including prefill. Peak RSS covers the process lifetime.</p>")
        if decode.get("speculative_steps"):
            rate = decode["acceptance_rate"]
            text.append("<h2>Speculative decoding</h2><section>")
            text.append(_table(["Verified blocks", "Proposed", "Accepted", "Discarded", "Acceptance"],
                               [(decode["verification_steps"], decode["proposed"], decode["accepted"],
                                 decode["discarded"], f"{rate:.1%}" if rate is not None else "—")]))
            text.append("</section><p>Discarded counts include all proposals after the first mismatch.</p>")
        if decode.get("mesh_ranks"):
            text.append("<h2>Tensor parallelism</h2><section>")
            text.append(_table(["Ranks", "Sum reductions", "Logical collective bytes"],
                               [(decode["mesh_ranks"], decode["all_reduces"], f'{decode["collective_bytes"]:,}')]))
            text.append("</section>")
        if decode.get("devices"):
            text.append("<h2>Resident inference</h2><section>")
            text.append(_table(["Devices", "Input and index bytes", "Logit bytes", "Token ID bytes", "Submissions"],
                               [(", ".join(decode["devices"]), f'{decode["input_bytes"]:,}', f'{decode["logit_bytes"]:,}',
                                 f'{decode.get("token_id_bytes", 0):,}', f'{decode.get("submissions", 0):,}')]))
            text.append("</section><p>Logical payloads during decoding. Excludes model setup and driver traffic.</p>")
            if decode.get("partitions"):
                text.append("<h2>GPU execution</h2><section>")
                text.append(_table(["Local partitions", "On-device sums", "Peak attention sections", "KV-only tiles"],
                                   [(decode["partitions"], decode["device_reductions"],
                                     decode["peak_attention_splits"], decode["kv_only_tiles"])]))
                text.append("</section>")
    else:
        text.append("<h2>Rank comparison</h2><section>")
        rows = []
        for r in ranks:
            t = r["communication"]
            rows.append((r["rank"], _ms(r["step_p50_us"]), _ms(r["step_p95_us"]), _size(r["peak_process_bytes"]),
                         _size(t.get("sent_bytes")), _size(t.get("received_bytes")), _ms(t.get("receive_us"))))
        text.append(_table(["Rank","Step p50 ms","Step p95 ms","Peak RSS MiB","Sent MiB","Received MiB","Receive ms"], rows))
        text.append("</section><p>¹ Global tokens divided by timed update durations on the slowest rank. Receive time includes waiting and copying. Peak RSS covers the process lifetime.</p>")
    resident = [s for r in ranks for s in r["steps"] if s.get("resident") and
                {"device", "upload_bytes", "download_bytes", "microbatches"} <= s.keys()]
    if resident:
        text.append("<h2>Resident training</h2><section>")
        text.append(_table(["Devices", "Microbatches", "Upload bytes", "Download bytes"],
                           [(", ".join(sorted({s["device"] for s in resident})),
                             sum(s["microbatches"] for s in resident),
                             f'{sum(s["upload_bytes"] for s in resident):,}',
                             f'{sum(s["download_bytes"] for s in resident):,}')]))
        keys = ("adapter_format", "adapter_rank", "trainable_parameters", "adapter_bytes", "base_bytes")
        adapters = {tuple(s[k] for k in keys) for s in resident if all(k in s for k in keys)}
        if adapters:
            text.append(_table(["Frozen projections", "LoRA rank", "Trainable parameters", "Adapter bytes",
                                "Frozen base bytes"], sorted(adapters)))
        memory = [s for s in resident if "retained_forward_bytes" in s and "peak_live_bytes" in s]
        if memory:
            policies = {(s["device"], s["checkpoint_blocks"], s["loss_chunk_size"]) for s in memory}
            rows = []
            for device, replay, chunk in sorted(policies, key=str):
                steps = [s for s in memory if (s["device"], s["checkpoint_blocks"], s["loss_chunk_size"])
                         == (device, replay, chunk)]
                rows.append((device, "On" if replay else "Off", chunk or "All",
                             f'{max(s["retained_forward_bytes"] for s in steps):,}',
                             f'{max(s["peak_live_bytes"] for s in steps):,}'))
            text.append(_table(["Device", "Block replay", "Tokens per loss chunk",
                                "Retained after forward (bytes)", "Peak live bytes"], rows))
            text.append("<p>Largest retained forward payload and peak logical stream buffers during training. "
                        "The peak includes queued uses and excludes cached buffers and driver workspace.</p>")
        windows = [s["pipeline"] for s in resident if s.get("pipeline")]
        if windows:
            elapsed = sum(w["elapsed_ns"] for w in windows)
            overlap = sum(w["overlap_ns"] for w in windows)
            text.append("<h3>Pipeline overlap</h3>")
            text.append(_table(["Schedule", "Windows", "Overlap (ms)", "Share of window time",
                                "Peak active stages", "Peak saved batches by stage"],
                               [("1F1B", len(windows), f"{overlap/1e6:,.2f}", f"{overlap/max(elapsed,1):.1%}",
                                 max(w["peak_concurrency"] for w in windows),
                                 ", ".join(map(str, windows[-1]["peak_saved"])))]))
            text.append("<p>Overlap counts time with at least two stage workers active, including copies and "
                        "submission waits. GPU utilization requires device timestamps. In the timeline, green "
                        "marks forward work, purple marks backward work and gold marks the tied head.</p>")
        if "stage_times" in resident[-1]:
            step = resident[-1]
            times = step["stage_times"]
            window = step.get("pipeline") or {}
            text.append("<h3>Stage timing for the last update</h3>")
            rows = []
            for rank,timing in enumerate(times):
                values = [timing[k] for k in ("submission_ns","capacity_wait_ns","compute_ns",
                                              "transfer_ns","fence_ns")]
                waits = [window[k][rank] if k in window else None
                         for k in ("stage_wait_ns","payload_wait_ns","drain_ns")]
                rows.append([rank, *("—" if v is None else f"{v/1e6:,.2f}" for v in values+waits)])
            text.append(_table(["Stage","Submit ms","Queue full ms","Compute ms","Copy ms","Fence ms",
                                "Stage wait ms","Payload wait ms","Drain ms"],rows))
            text.append("<p>These host intervals overlap. Copy includes host-staged inputs and gradients. "
                        "Fence includes batched submission and explicit device synchronization.</p>")
        stages = [s["shards"] for s in resident if s.get("shards")]
        if stages:
            text.append("<h3>Layer placement after the last update</h3>")
            text.append(_table(["Rank", "Device", "Block range", "Weights (B)", "Gradients (B)",
                                "Optimizer (B)", "Peak live (B)"],
                               [(part["rank"],part["device"],f'[{part["start_layer"]}, {part["end_layer"]})',
                                 *(f'{part[k]:,}' for k in ("model_bytes","gradient_bytes","optimizer_bytes",
                                                            "peak_live_bytes")))
                                for part in stages[-1]]))
            text.append("<p>Stage transfers use host memory. Downloads include activations and their gradients. "
                        "Uploads also include token IDs and labels. Peaks are per stream.</p>")
        text.append("</section><p>Logical stream transfers during updates. Excludes setup, evaluation and checkpoints.</p>")
    text.append("<h2>Host timeline</h2><section>" + _timeline(events) + "</section>")
    text.append("<p>Hover over a bar for its duration. Each rank uses its own relative clock. The preview shows up to 1,000 spans per row. Open trace.json in Perfetto to inspect every retained event.</p>")
    text.append("<h2>Time by scope</h2><p>Nested scopes overlap. Their inclusive durations cannot be added together.</p>")
    for r in ranks:
        label = f'{decode["ticks"]} scheduler ticks' if decode else f'{r["tokens"]:,} global targets'
        text.append(f'<details{" open" if r["rank"] == 0 else ""}><summary>Rank {r["rank"]} · {escape(label)}</summary>')
        text.append(_table(["Scope","Calls","Total ms","p50 ms","p95 ms","Max ms"],
                    [(x["category"]+" / "+x["name"],x["calls"],*[_ms(x[k]) for k in ("total_us","p50_us","p95_us","max_us")])
                     for x in r["timings"]]))
        text.append("</details>")
    text.append("</main></html>")
    with atomic_write(path, binary=False) as f:
        f.write("".join(text))
