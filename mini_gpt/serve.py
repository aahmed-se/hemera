"""Serve one mini-GPT checkpoint over HTTP with a shared continuous batcher."""
import argparse
import asyncio
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import signal

import hemera as hm
from ._memory import memory_args, memory_options
from hemera.server import InferenceServer
from .finetune import read_base
from .model import DEMO


def load_model(args):
    if getattr(args, "hf", None):
        mesh = hm.DeviceMesh(args.mesh) if args.mesh else None
        opts = memory_options(args)
        if getattr(args, "pages", None) and opts["reserve_tokens"] is None:
            opts["reserve_tokens"] = args.pages * args.page_size
        imported = hm.from_pretrained(
            args.hf,
            mesh=mesh,
            dtype=args.format,
            kv_dtype=args.kv_dtype,
            context_length=args.context_length,
            partitions=getattr(args, "partitions", None),
            device=args.device,
            **opts,
        )
        return imported, imported.tokenizer
    if args.run:
        path = args.run
        plan = json.loads((path / "plan.json").read_text(encoding="utf-8"))
        tokens = path / "tokenizer.json"
        if hashlib.sha256(tokens.read_bytes()).hexdigest() != plan["tokenizer_sha256"]:
            raise ValueError("Tokenizer differs from the saved run plan")
        tokenizer = hm.BPETokenizer.load(tokens)
        config = hm.nn.DecoderConfig(**plan["config"])
        if config.moe is not None or not config.tie_embeddings:
            raise ValueError("Paged serving needs a dense decoder with tied embeddings")
        model = hm.nn.CausalLM(config)
        model.load_state_dict(hm.load_safetensors(path / "model.safetensors"))
    else:
        tokenizer = hm.ByteTokenizer()
        packed = args.adapter / "base.safetensors" if args.adapter else None
        model = read_base(args.base or (packed if packed and packed.is_file() else DEMO))
    if args.adapter:
        model = hm.nn.AdapterLM.load_adapter(model, args.adapter / "adapter.safetensors")
    elif args.format:
        if isinstance(model, hm.nn.QuantizedLM):
            raise ValueError("The checkpoint is already packed")
        model = hm.nn.QuantizedLM(model, args.format)
    return model.eval(), tokenizer


async def serve(args, profile=None):
    key = None
    if args.api_key_env is not None:
        key = os.environ.get(args.api_key_env)
        if not key:
            raise ValueError("The selected API key environment variable is missing or empty")
    model, tokenizer = load_model(args)
    server = InferenceServer(model, model_id=args.model, tokenizer=tokenizer, api_key=key,
                             max_batch_size=args.batch_size, max_batch_tokens=args.batch_tokens,
                             page_size=args.page_size, num_pages=args.pages, max_requests=args.max_requests,
                             max_tokens=args.max_tokens, timeout=args.timeout, profile=profile,
                             device=None if args.hf else args.device,
                             kv_dtype=args.kv_dtype, share_prefix=args.share_prefix)
    placement = ", ".join(model.mesh.devices) if isinstance(model,hm.ParallelLM) else args.device or args.backend
    del model
    stop = asyncio.Event()
    if os.name == "posix":
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGTERM, stop.set)
        loop.add_signal_handler(signal.SIGINT, stop.set)
    async with server.listen(args.host, args.port):
        print(f"Hemera serving {args.model} on http://{args.host}:{server.port}/v1   {placement}", flush=True)
        await stop.wait()
    print(json.dumps(server.metrics()), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000, help="TCP port, or zero to pick an available port")
    p.add_argument("--model", default="hemera-mini", help="Model ID reported to HTTP clients")
    p.add_argument("--api-key-env", help="Require the bearer token stored in this environment variable")
    memory_args(p)
    p.add_argument("--no-share-prefix", dest="share_prefix", action="store_false")
    placement = p.add_mutually_exclusive_group()
    placement.add_argument("--mesh", nargs="+", help="Tensor-parallel devices for --hf or --gguf")
    placement.add_argument("--device", help="cpu, metal, webgpu, vulkan:N or nvidia:N")
    placement.add_argument("--backend", choices=("reference", "parallel", "accelerate"), default="reference")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--hf", "--gguf", type=Path, help="Local SafeTensors directory or GGUF file")
    p.add_argument("--context-length", type=int, help="Optional shorter model context")
    source.add_argument("--base", type=Path, help="Byte-level dense or packed mini-GPT checkpoint")
    source.add_argument("--run", type=Path, help="Dense mini_gpt.pretrain output with a saved BPE tokenizer")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--adapter", type=Path, help="Byte-level LoRA or QLoRA run directory")
    mode.add_argument("--format", choices=("int8", "int4", "nf4", "float32", "gguf"), help="Weight format at startup")
    p.add_argument("--partitions", type=int, help="Exact projection partition count for imported weights")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--batch-tokens", type=int, default=64)
    p.add_argument("--page-size", type=int, default=4)
    p.add_argument("--pages", type=int)
    p.add_argument("--max-requests", type=int, default=32, help="Total queued and running requests")
    p.add_argument("--max-tokens", type=int, default=256, help="Maximum output tokens per request")
    p.add_argument("--timeout", type=float, default=60., help="Total seconds per connection")
    p.add_argument("--profile", type=Path, help="Write trace and report after Ctrl-C")
    args = p.parse_args(argv)
    if not 0 <= args.port <= 65535:
        p.error("Expected port 0 to 65535")
    if not args.hf and args.format in ("float32", "gguf"):
        p.error("Explicit float32 or gguf requires --hf or --gguf")
    if args.hf and (args.adapter or args.format=="nf4" or args.backend!="reference"):
        p.error("--hf and --gguf require the reference backend without NF4 or adapters")
    if not args.hf and (
        args.sliding_window is not None
        or args.memory_budget is not None
        or args.offload
        or args.kv_dtype in ("int4", "int8")
        or args.staging_bytes
        or args.reserve_tokens is not None
        or args.device == "auto"
    ):
        p.error("Memory placement and compressed KV options require --hf or --gguf")
    if args.partitions is not None and not args.hf:
        p.error("--partitions requires --hf or --gguf")
    if not args.hf and (args.mesh or args.context_length is not None):
        p.error("--mesh and --context-length require --hf or --gguf")
    if args.run and args.adapter:
        p.error("The byte-level adapter cannot be paired with a BPE run")
    try:
        with hm.backend(args.backend), hm.profiler.profile() if args.profile else nullcontext() as trace:
            try:
                asyncio.run(serve(args, trace))
            except KeyboardInterrupt:
                pass
        if trace:
            trace.save(args.profile)
            hm.profiler.merge(args.profile, 1)
    except (BufferError, KeyError, OSError, ValueError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
