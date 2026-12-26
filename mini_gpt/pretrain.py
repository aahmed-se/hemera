"""Cache training tokens once and resume AdamW or hybrid Muon at an update boundary."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import hemera as hm
from .model import CONFIG, TRAIN


@dataclass(frozen=True)
class RunPlan:
    config: dict
    batch_size: int
    accumulation: int
    schedule: dict
    pack: bool
    checkpoint_blocks: bool
    tokenizer_sha256: str
    optimizer: str = "adamw"
    muon_lr: float = 0.02
    precision: str = "float32"
    devices: list[str] | None = None
    shard_optimizer: bool = False
    transport: str = "local"


def decoder(vocab_size: int, preset: str):
    if preset in ("mini", "moe"):
        return replace(CONFIG, vocab_size=vocab_size)
    # Tied embedding, two RMSNorm vectors, GQA and three SwiGLU matrices per layer.
    layers = max(1, math.ceil((10_000_000 - (vocab_size + 1) * 320) / 1_106_560))
    return hm.nn.DecoderConfig(vocab_size=vocab_size, width=320, hidden=832, heads=8,
                               kv_heads=4, context_length=512, layers=layers, dropout=0.05)


def documents(text, arrow, column):
    if arrow is not None:
        yield from hm.arrow.iter_text(arrow, column=column)
    else:
        with text.open(encoding="utf-8", newline="") as lines:
            yield from lines


def preflight(args, cfg, batch_size, accumulation, checkpoint_blocks, optimizer, precision):
    if args.expert_devices:
        from hemera.experts import _devices
        if cfg.moe is None:
            raise ValueError("--expert-devices requires an MoE model")
        if (args.devices or args.transport != "local" or args.shard_optimizer
                or args.backend not in ("cpu", "reference", "accelerate", "parallel")):
            raise ValueError("Expert parallelism requires one local CPU coordinator without data parallelism")
        targets = _devices(args.expert_devices, offline=args.plan_only)
        if len(targets) > cfg.moe.experts:
            raise ValueError("Every expert worker needs at least one expert per layer")
        for w, device in enumerate(targets):
            ids = list(range(w, cfg.moe.experts, len(targets)))
            size = len(ids) * cfg.layers * 3 * cfg.width * cfg.hidden * 4
            print(f"Worker {w} on {device}   Experts {ids} per layer   Up to {size:,} bytes of FP32 weights")
        print("Host estimate excludes worker streams, cached weights and staging buffers")
    budget = None if args.memory_mib is None else args.memory_mib * 2**20
    targets = args.devices or [args.backend]
    hardware = [hm.Hardware(d, host_bytes=budget, host_reserve_bytes=args.reserve_mib * 2**20) for d in targets]
    options = dict(optimizer=optimizer, precision=precision, batch_size=batch_size,
                   accumulation_steps=accumulation, checkpoint_blocks=checkpoint_blocks)
    if len(targets) == 1:
        estimates = [hm.plan(cfg, device=hardware[0], **options)]
    else:
        estimates = hm.distributed.plan(cfg, devices=hardware, shard_optimizer=args.shard_optimizer, **options)
        slots = [p.optimizer_bytes for p in estimates]
        print(f"{len(targets)} ranks on {', '.join(targets)}   Global batch up to "
              f"{batch_size * accumulation * len(targets)} sequences per update", flush=True)
        print(f"Optimizer state bytes per rank {slots}   Total {sum(slots):,}", flush=True)
    for rank, estimate in enumerate(estimates):
        if args.plan_only or budget is not None:
            print(f"Rank {rank}  {estimate.memory_report()}", flush=True)
        estimate.validate(require_available=not args.plan_only and args.rank in (None, rank))


def prepare(args):
    path = args.out
    if not args.plan_only and path.exists() and any(path.iterdir()):
        raise ValueError("Choose an empty output directory or use --resume")
    if args.accumulate < 1 or args.batch_size < 1 or not 0 <= args.workers <= 64:
        raise ValueError("Invalid batch size, accumulation or worker count")
    schedule = hm.LRSchedule(args.lr, args.total_steps, args.warmup, minimum=args.lr / 10)
    if args.optimizer == "muon" and not (args.lr > 0 and 0 < args.muon_lr <= 3.40282346e38):
        raise ValueError("Hybrid Muon needs positive peak learning rates")
    if not 256 <= args.vocab_size <= 8192:
        raise ValueError("Choose a vocabulary size from 256 to 8192")
    tokenizer = hm.BPETokenizer.train(documents(args.text, args.arrow, args.column),
                                      vocab_size=args.vocab_size, max_bytes=65536)
    cfg = replace(decoder(tokenizer.vocab_size, args.preset), attention=args.attention)
    if args.preset == "moe":
        moe = hm.nn.MoEConfig(experts=args.experts, top_k=args.top_k, shared_experts=args.shared_experts,
                              balance_loss=args.balance_loss, router_z_loss=args.router_z_loss)
        cfg = replace(cfg, hidden=args.expert_hidden, moe=moe)
    preflight(args, cfg, args.batch_size, args.accumulate, args.checkpoint_blocks, args.optimizer, args.precision)
    if args.plan_only:
        return None
    path.mkdir(parents=True, exist_ok=True)
    hm.prepare_tokens(path / "train.hmt", documents(args.text, args.arrow, args.column),
                      tokenizer=tokenizer, workers=args.workers)
    tokenizer.save(path / "tokenizer.json")
    digest = hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest()
    plan = RunPlan(cfg.to_dict(), args.batch_size, args.accumulate, asdict(schedule),
                   args.pack, args.checkpoint_blocks, digest, args.optimizer, args.muon_lr, args.precision,
                   args.devices, args.shard_optimizer, args.transport)
    (path / "plan.json").write_text(json.dumps(asdict(plan), indent=2), encoding="utf-8")
    return plan


def train(args):
    root = args.out
    if args.resume:
        plan = RunPlan(**json.loads((root / "plan.json").read_text(encoding="utf-8")))
        if not args.plan_only and args.transport != plan.transport:
            raise ValueError(f"Resume requires the original {plan.transport} transport")
        if plan.devices is not None:
            if not isinstance(plan.devices, list) or not plan.devices or not all(isinstance(d, str) for d in plan.devices):
                raise ValueError("Invalid devices in run plan")
            if args.backend_override is not None:
                raise ValueError("Resume uses the devices from the run plan")
        if type(plan.shard_optimizer) is not bool or (plan.shard_optimizer and len(plan.devices or []) < 2):
            raise ValueError("Invalid sharding in run plan")
        args.devices, args.shard_optimizer = plan.devices, plan.shard_optimizer
        if hashlib.sha256((root / "tokenizer.json").read_bytes()).hexdigest() != plan.tokenizer_sha256:
            raise ValueError("Tokenizer differs from the saved run plan")
        preflight(args, hm.nn.DecoderConfig(**plan.config), plan.batch_size, plan.accumulation,
                  plan.checkpoint_blocks, plan.optimizer, plan.precision)
        if args.plan_only:
            return
    elif args.transport != "local" and not args.plan_only:
        return _external(args, None)
    else:
        plan = prepare(args)
        if plan is None:
            return
    if args.transport != "local":
        return _external(args, plan)
    if plan.devices and len(plan.devices) > 1:
        hm.distributed.run(_worker, args, plan, world_size=len(plan.devices), timeout=args.timeout)
    else:
        _worker(None, args, plan)


def _external(args, plan):
    size = len(args.devices or [])
    with hm.distributed.connect(args.rank, size, master_addr=args.master_addr,
                                master_port=args.master_port, local_addr=args.local_addr,
                                transport=args.transport, job_id=args.job_id, timeout=args.timeout) as group:
        group.barrier(tag="launch", layout=[args.devices, args.steps, args.save_every, args.resume,
                                           args.shard_optimizer, bool(args.profile), args.compile])
        if not args.resume:
            if group.rank == 0:
                plan = prepare(args)
            group.barrier(tag="training cache ready")
            if group.rank:
                plan = RunPlan(**json.loads((args.out / "plan.json").read_bytes()))
                preflight(args, hm.nn.DecoderConfig(**plan.config), plan.batch_size, plan.accumulation,
                          plan.checkpoint_blocks, plan.optimizer, plan.precision)
        if plan is None:
            raise ValueError("Missing distributed run plan")
        group.barrier(tag="run plan", layout=asdict(plan))
        _worker(group, args, plan)


def _worker(group, args, plan):
    rank = group.rank if group else 0
    with hm.backend(plan.devices[rank] if plan.devices else args.backend):
        if args.profile is None:
            return _train_rank(group, args, plan, rank)
        if group:
            group.barrier(tag="trace start")
        with hm.profiler.profile(rank=rank, warmup=args.profile_warmup, active=args.profile_steps,
                                 max_events=args.profile_max_events, shapes=args.profile_shapes) as prof:
            _train_rank(group, args, plan, rank)
        prof.save(args.profile)
        if group:
            group.barrier(tag="trace files written")
        if not rank:
            report = hm.profiler.merge(args.profile, group.world_size if group else 1)
            print(prof.table(10))
            print(f"Profile in {args.profile}   Captured updates {report['ranks'][0]['updates']}   "
                  f"Dropped events {report['dropped_events']}", flush=True)


def _train_rank(group, args, plan, rank):
    root = args.out
    cfg = hm.nn.DecoderConfig(**plan.config)
    dataset = hm.TokenDataset(root / "train.hmt", context_length=cfg.context_length,
                              batch_size=plan.batch_size, workers=args.workers,
                              pack=plan.pack, shuffle=True, seed=13, rank=rank,
                              world_size=group.world_size if group else 1)
    hm.manual_seed(7 + rank)
    model = hm.nn.CausalLM(cfg, checkpoint_blocks=plan.checkpoint_blocks)
    schedule = hm.LRSchedule(**plan.schedule)
    if plan.optimizer == "muon":
        optimizer = hm.optim.MuonWithAdamW.for_decoder(model, lr=schedule.peak, muon_lr=plan.muon_lr)
    elif plan.optimizer == "adamw":
        optimizer = hm.optim.AdamW(model.parameters(), lr=schedule.peak, betas=(0.9, 0.95))
    else:
        raise ValueError("Invalid optimizer in training plan")
    trainer = hm.Trainer(model, optimizer, dataset, schedule=schedule,
                         accumulation_steps=plan.accumulation, precision=plan.precision,
                         group=group, shard_optimizer=plan.shard_optimizer)
    checkpoint = root / ("trainer" if group else "trainer.safetensors")
    if args.resume:
        trainer.load(checkpoint)
    if rank == 0:
        print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {dataset.token_count:,} cached IDs, "
              f"{hm.get_backend()}, {type(optimizer).__name__}, {plan.precision}, {cfg.attention} attention", flush=True)
        if group is not None:
            print(f"Workers over {group.transport}   FP32 gradients via host memory   "
                  f"Optimizer state {'sharded' if trainer.shards else 'replicated'}", flush=True)
    if cfg.moe is not None and rank == 0:
        print(f"Top-{cfg.moe.top_k} of {cfg.moe.experts} routed experts, {cfg.moe.shared_experts} shared, "
              f"{trainer.memory_plan().active_parameter_count:,} active parameters per token")
    placement = hm.ExpertParallel(model, args.expert_devices) if args.expert_devices else nullcontext()
    compiler = hm.GraphCompiler() if args.compile else None
    with placement as experts, (compiler.activate() if compiler else nullcontext()):
        _updates(args, trainer, optimizer, checkpoint, rank)
    if compiler and rank == 0:
        summary = compiler.stats
        print(f"Graph plans {summary.plans}   Hits {summary.hits}   Misses {summary.misses}   "
              f"Fallbacks {summary.fallbacks}   SwiGLU {summary.swiglu}   RMSNorm {summary.weighted_rms}   "
              f"Square reductions {summary.square_reduce}   Stream SwiGLU {summary.stream_swiglu}")
    if experts:
        for stats in experts.stats:
            print(f"Layer {stats.layer} worker {stats.worker}   Training rows {stats.rows:,}   "
                  f"Backward rows {stats.backward_rows:,}   Activation bytes {stats.activation_bytes:,}   "
                  f"Weight bytes {stats.weight_bytes:,}   Gradient bytes {stats.gradient_bytes:,}")
    if rank:
        return
    if cfg.moe is not None:
        model.eval()
        with hm.no_grad():
            x, y = next(iter(dataset.iter_from(0, 0)))
            _, routes = model.forward_with_routing(x, targets=y)
            for i, route in enumerate(routes):
                print(f"Layer {i} expert assignments on first batch {list(map(int, route.counts._read()))}")
    hm.save_safetensors(dict(model.named_parameters()), root / "model.safetensors",
                        metadata={"tokenizer": "tokenizer.json", "vocab_size": str(cfg.vocab_size)})


def _updates(args, trainer, optimizer, checkpoint, rank):
    remaining = args.steps
    while remaining:
        chunk = min(remaining, args.save_every)
        losses = trainer.train(chunk)
        trainer.save(checkpoint)
        remaining -= chunk
        if rank:
            continue
        rates = f"LR {optimizer.lr:.6g}"
        if isinstance(optimizer, hm.optim.MuonWithAdamW):
            rates = f"AdamW {rates}   Muon LR {optimizer.muon.lr:.6g}"
        if trainer.scaler is not None:
            rates += f"   Loss scale {trainer.scaler.scale:g}   Retries {trainer.scaler.overflows}"
        print(f"Update {trainer.step}   Targets {trainer.tokens:,}   {rates}   "
              f"Mean update loss {sum(losses) / chunk:.5f}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/pretrain"))
    p.add_argument("--resume", action="store_true", help="Restore plan, token cache and training state")
    p.add_argument("--plan-only", action="store_true", help="Estimate training memory without writing any run files")
    p.add_argument("--memory-mib", type=int, help="Host memory budget per rank in MiB")
    p.add_argument("--reserve-mib", type=int, default=0, help="Set aside part of --memory-mib for other allocations")
    p.add_argument("--steps", type=int, default=20, help="Additional optimizer updates")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--backend", dest="backend_override", help="CPU backend or GPU selector")
    p.add_argument("--world-size", type=int, help="Total workers. Local launches use consecutive WebGPU indices")
    p.add_argument("--compile", action="store_true", help="Reuse Blood graph plans and fuse eligible kernels for this invocation")
    p.add_argument("--expert-devices", nargs="+", help="Place routed experts on local streams for this invocation, e.g. nvidia:0 nvidia:1")
    p.add_argument("--devices", nargs="+", help="Backend per rank, e.g. cpu metal or nvidia:0 nvidia:1")
    p.add_argument("--shard-optimizer", action="store_true", help="Assign optimizer slots to one rank per tensor")
    p.add_argument("--timeout", type=float, default=120., help="Collective socket timeout in seconds")
    network = p.add_argument_group("Externally launched processes on a trusted training network")
    network.add_argument("--transport", choices=("local", "tcp", "rdma"), default="local")
    network.add_argument("--rank", type=int, help="Global process rank starting at zero")
    network.add_argument("--master-addr", help="Rank zero IPv4 address on the training fabric")
    network.add_argument("--master-port", type=int, help="Rank zero listener port")
    network.add_argument("--local-addr", help="Optional local source IPv4 address")
    network.add_argument("--job-id", type=int, help="Shared numeric job label")
    tracing = p.add_argument_group("Profiler")
    tracing.add_argument("--profile", type=Path, help="Write Perfetto traces and JSON summaries to this directory")
    tracing.add_argument("--profile-warmup", type=int, default=0, help="Updates to skip before capture")
    tracing.add_argument("--profile-steps", type=int, help="Maximum active updates")
    tracing.add_argument("--profile-max-events", type=int, default=100000, help="Maximum retained events per rank")
    tracing.add_argument("--profile-shapes", action="store_true")
    init = p.add_argument_group("New run options")
    source = init.add_mutually_exclusive_group()
    source.add_argument("--text", type=Path)
    source.add_argument("--arrow", type=Path)
    init.add_argument("--column")
    init.add_argument("--preset", choices=("mini", "moe", "10m"))
    sparse = p.add_argument_group("MoE preset options")
    sparse.add_argument("--experts", type=int)
    sparse.add_argument("--top-k", type=int)
    sparse.add_argument("--shared-experts", type=int)
    sparse.add_argument("--expert-hidden", type=int)
    sparse.add_argument("--balance-loss", type=float)
    sparse.add_argument("--router-z-loss", type=float)
    init.add_argument("--vocab-size", type=int)
    init.add_argument("--batch-size", type=int)
    init.add_argument("--accumulate", type=int)
    init.add_argument("--lr", type=float)
    init.add_argument("--precision", choices=("float32", "float16", "bfloat16"))
    init.add_argument("--attention", choices=("auto", "streaming", "online"))
    init.add_argument("--optimizer", choices=("adamw", "muon"), help="Use AdamW or hybrid Muon with AdamW")
    init.add_argument("--muon-lr", type=float, help="Peak rate for hidden matrices with --optimizer muon")
    init.add_argument("--total-steps", type=int, help="Length of warmup and cosine decay together")
    init.add_argument("--warmup", type=int)
    init.add_argument("--pack", action="store_true", default=None, help="Allow cross-document context")
    init.add_argument("--checkpoint-blocks", action="store_true", default=None)
    args = p.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("Expected a positive timeout")
    if args.profile_warmup < 0 or args.profile_max_events < 1 or (
            args.profile_steps is not None and args.profile_steps <= 0):
        p.error("Invalid profiling window or event limit")
    if args.expert_devices and (args.transport != "local" or args.devices or args.world_size is not None
                                or args.shard_optimizer):
        p.error("Use --expert-devices separately from data parallel and network options")
    if args.transport == "local" and any(v is not None for v in (
            args.rank, args.master_addr, args.master_port, args.local_addr, args.job_id)):
        p.error("Network options require --transport tcp or rdma")
    if args.transport != "local" and not args.plan_only and (
            args.rank is None or not args.master_addr or not args.master_port):
        p.error("Network runs require --rank, --master-addr and --master-port")
    if args.job_id is None:
        args.job_id = 0
    if args.resume and (args.world_size is not None or args.devices or args.shard_optimizer):
        p.error("--resume restores rank count, devices and sharding from the saved run")
    if args.devices and (args.world_size is not None or args.backend_override):
        p.error("Use --devices alone to set the backend for each rank")
    args.backend = args.backend_override or "reference"
    if args.world_size is not None:
        if args.world_size < 1:
            p.error("Expected a positive world size")
        args.devices = [args.backend] * args.world_size
        if args.transport == "local" and args.backend.partition(":")[0] in ("webgpu", "vulkan", "nvidia"):
            try:
                d = hm.Device(args.backend)
            except ValueError as exc:
                p.error(str(exc))
            args.devices = [str(hm.Device(d.backend, d.adapter_index + r)) for r in range(args.world_size)]
    if args.transport != "local" and not args.resume and len(args.devices or []) < 2:
        p.error("Network training requires --world-size or --devices with at least two ranks")
    if args.shard_optimizer and len(args.devices or []) < 2:
        p.error("--shard-optimizer requires at least two ranks")
    if args.muon_lr is not None and args.optimizer != "muon":
        p.error("--muon-lr requires --optimizer muon")
    if args.steps < 1 or args.save_every < 1:
        p.error("Expected positive steps and save interval")
    expert_defaults = dict(experts=4, top_k=2, shared_experts=0, expert_hidden=32,
                           balance_loss=0.01, router_z_loss=0.001)
    if args.preset != "moe" and any(getattr(args, key) is not None for key in expert_defaults):
        p.error("Expert settings require a new run with --preset moe")
    defaults = dict(**expert_defaults, precision="float32", attention="auto", text=TRAIN, arrow=None, column="text", preset="mini", vocab_size=320,
                    batch_size=1 if args.preset == "10m" else 2, accumulate=1,
                    lr=0.0003 if args.preset == "10m" else 0.003, optimizer="adamw", muon_lr=0.02,
                    total_steps=500, warmup=5, pack=False, checkpoint_blocks=False)
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
        elif args.resume:
            p.error(f"--resume uses the saved {key} setting")
    try:
        train(args)
    except (ValueError, OSError, TypeError, KeyError, MemoryError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
