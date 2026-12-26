"""The one training loop, for 1 rank or many.

    python -m til.train --config configs/toy.yaml [key=value ...]

Every rank runs this file. One optimizer step:

1. for each of ``accum`` micro-batches: load this rank's slice of the global batch, run
   forward and backward (gradients add up across micro-batches);
2. (DDP does its work inside backward: it averages gradients across ranks, so every rank
   holds the same gradient afterwards);
3. clip the gradient norm, set the learning rate, apply AdamW, clear the gradients;
4. one small all-reduce shares the loss and the stop flag (til/preempt.py);
5. rank 0 logs; every rank takes part in a checkpoint when one is due or a stop was agreed.

Files in the run directory ``<out>/``: ``config.json``, ``env.json``, ``trace.jsonl``
(one line per logged step), ``resumes.jsonl``, ``summary.json``, ``DONE``, ``ckpt/``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from til import checkpoint as ckpt
from til.config import Config, load_config
from til.data import TokenData
from til.dist import Dist, all_reduce_sum, init_dist, shutdown, wrap_model
from til.fault import fault_point
from til.model import MODEL_SIZES, build_model
from til.preempt import EXIT_GUARD, EXIT_REQUEUE, Preemption, check_guard, record_resume
from til.timing import StepTimer


def lr_at(step: int, cfg: Config) -> float:
    """Linear warm-up, then a cosine from ``lr`` down to ``min_lr`` at ``max_steps``.
    A pure function of the step, so a resumed run needs no scheduler state."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    frac = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * frac))


def make_optimizer(model: torch.nn.Module, cfg: Config, device: torch.device) -> torch.optim.AdamW:
    """AdamW. Weight decay applies to matrices (weights, embeddings) but not to vectors
    (biases, LayerNorm gains), the usual GPT choice."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=cfg.fused_adamw and device.type == "cuda")


def autocast(cfg: Config, device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.precision == "bf16")


@torch.no_grad()
def evaluate(model, data: TokenData, cfg: Config, dist: Dist) -> float:
    """Mean validation loss over fixed batches (the same ones at every evaluation)."""
    model.eval()
    total = 0.0
    for i in range(cfg.eval_batches):
        x, y = data.batch(cfg.seed, i, 0, 1, dist.rank, dist.world, cfg.batch_size)
        with autocast(cfg, dist.device):
            total += model(x.to(dist.device), y.to(dist.device)).item()
    model.train()
    return all_reduce_sum([total / cfg.eval_batches / dist.world], dist)[0]


def env_info(dist: Dist) -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], check=False, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    info = {"torch": torch.__version__, "python": platform.python_version(), "host": platform.node(),
            "world": dist.world, "device": str(dist.device), "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "argv": sys.argv, "time_unix": time.time()}
    if dist.device.type == "cuda":
        info.update(gpu=torch.cuda.get_device_name(dist.device), cuda=torch.version.cuda,
                    gpu_mem_gb=round(torch.cuda.get_device_properties(dist.device).total_memory / 1e9, 1))
    return info


def append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def train(cfg: Config) -> int:
    dist = init_dist(want_group=cfg.parallel != "none")
    out = Path(cfg.out)
    size = MODEL_SIZES[cfg.model]
    seq_len = cfg.seq_len or size.ctx
    if cfg.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg.seed)  # the same initial weights on every rank
    model = build_model(cfg.model, cfg.dropout, manual_attn=cfg.deterministic).to(dist.device)
    torch.manual_seed(cfg.seed + 1 + dist.rank)  # then a different random stream per rank (dropout)
    # Wrap before building the optimizer: FSDP replaces each weight by this rank's shard,
    # and the optimizer must hold the shards.
    net = wrap_model(model, cfg.parallel, dist, cfg.ddp_bucket_view, cfg.fsdp_reshard, cfg.fsdp_mp)
    sharded = cfg.parallel == "fsdp"
    if cfg.compile:
        # Compiles on first use, so the first steps are slow; the report skips them.
        net = torch.compile(net)
    opt = make_optimizer(model, cfg, dist.device)
    preempt = Preemption(cfg.term_budget_s, cfg.usr1_budget_s).install()

    # ---- resume
    step, train_s, resumed = 0, 0.0, None
    latest, rejected = ckpt.find_latest(out / "ckpt") if cfg.resume else (None, [])
    if latest is not None:
        state = ckpt.load_checkpoint(latest, dist, model, opt, sharded)
        step, train_s = int(state["step"]), float(state.get("train_s", 0.0))
        if dist.main:
            reason = check_guard(out, step, cfg.max_restarts, cfg.max_no_progress)
            if reason:
                print(f"[train] restart guard: {reason}", flush=True)
                shutdown(dist)
                return EXIT_GUARD
            resumed = record_resume(out, state, latest.name, rejected, dist.world)
            print(f"[train] resumed from {latest.name} (rejected: {rejected})", flush=True)
    if dist.main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1) + "\n")
        (out / "env.json").write_text(json.dumps({**env_info(dist), "params": model.param_counts(),
                                                  "resumed_from_step": step}, indent=1) + "\n")

    train_data = TokenData(cfg.data_dir, "train", seq_len)
    val_data = TokenData(cfg.data_dir, "val", seq_len) if cfg.eval_every else None
    slow = None
    if cfg.loader == "tokenize":
        from til.slow_data import slow_batches

        slow = slow_batches(cfg.raw_text, seq_len, cfg.batch_size, cfg.seed, dist.rank, dist.world,
                            cfg.loader_workers, cfg.loader_pin)
    tokens_per_step = cfg.batch_size * dist.world * cfg.accum * seq_len
    timer = StepTimer(cfg.timing, dist.device)
    last_ckpt_s, last_save_s = train_s, None
    window: list[dict] = []
    exit_code = 0
    if dist.main:
        print(f"[train] {cfg.model} {model.param_counts()['total'] / 1e6:.1f}M params, world {dist.world}, "
              f"{dist.device}, {tokens_per_step} tokens/step, steps {step}..{cfg.max_steps}", flush=True)

    # DDP exchanges gradients inside backward(). ``no_sync`` turns that off, which is how
    # the cost of the exchange is measured (M2); the ranks then train separate models.
    no_sync = net.no_sync if (cfg.parallel == "ddp" and not cfg.ddp_sync) else contextlib.nullcontext
    net.train()
    while step < cfg.max_steps:
        fault_point(f"step_{step}", dist.rank)
        loss_sum = torch.zeros((), device=dist.device)
        for micro in range(cfg.accum):
            with timer.section("data"):
                if slow is not None:
                    x, y = next(slow)
                else:
                    x, y = train_data.batch(cfg.seed, step, micro, cfg.accum, dist.rank, dist.world, cfg.batch_size)
                x, y = x.to(dist.device, non_blocking=True), y.to(dist.device, non_blocking=True)
            with no_sync():
                with timer.section("forward"), autocast(cfg, dist.device):
                    loss = net(x, y) / cfg.accum
                with timer.section("backward"):
                    loss.backward()
            loss_sum += loss.detach()
        with timer.section("optim"):
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip or float("inf"))
            lr = lr_at(step, cfg)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.step()
            # weights + gradients + optimizer state, before the gradients are freed
            state_bytes = torch.cuda.memory_allocated(dist.device) if dist.device.type == "cuda" else 0
            opt.zero_grad(set_to_none=True)
        with timer.section("agree"):
            # one collective: the global mean loss, and whether any rank was told to stop
            loss_g, stop = all_reduce_sum([loss_sum.item() / dist.world, float(preempt.requested is not None)], dist)
        step += 1
        times = timer.end_step()
        train_s += times["total"]
        window.append(times)

        if not dist.main and dist.world > 1 and (step % cfg.log_every == 0 or step == cfg.max_steps or stop):
            # Every other rank logs its own timing: rank 0's view hides a slow GPU elsewhere.
            mean = {k: sum(t.get(k, 0.0) for t in window) / len(window) for k in window[0]}
            append_jsonl(out / f"trace_rank{dist.rank}.jsonl",
                         {"step": step, "step_s": mean["total"], "device": str(dist.device),
                          "sections_s": {k: v for k, v in mean.items() if k != "total"}})
        if dist.main and (step % cfg.log_every == 0 or step == cfg.max_steps or stop):
            mean = {k: sum(t.get(k, 0.0) for t in window) / len(window) for k in window[0]}
            rec = {"step": step, "loss": loss_g, "lr": lr, "grad_norm": float(grad_norm),
                   "tokens_per_s": tokens_per_step / mean["total"], "step_s": mean["total"],
                   "sections_s": {k: v for k, v in mean.items() if k != "total"},
                   "train_s": train_s, "wall_unix": time.time()}
            if dist.device.type == "cuda":
                rec["gpu_peak_gb"] = torch.cuda.max_memory_allocated(dist.device) / 1e9
                rec["gpu_peak_reserved_gb"] = torch.cuda.max_memory_reserved(dist.device) / 1e9
                rec["gpu_state_gb"] = state_bytes / 1e9
            append_jsonl(out / "trace.jsonl", rec)
            print(f"[train] step {step} loss {loss_g:.4f} lr {lr:.2e} {rec['tokens_per_s']:.0f} tok/s", flush=True)
        if step % cfg.log_every == 0:
            window = []

        if val_data is not None and (step % cfg.eval_every == 0 or step == cfg.max_steps):
            val = evaluate(model, val_data, cfg, dist)
            if dist.main:
                append_jsonl(out / "eval.jsonl", {"step": step, "val_loss": val, "train_s": train_s})
                print(f"[train] step {step} val_loss {val:.4f}", flush=True)
            timer.end_step()  # evaluation time is not training time

        due = (cfg.ckpt_every and step % cfg.ckpt_every == 0) or \
              (cfg.ckpt_every_s and train_s - last_ckpt_s >= cfg.ckpt_every_s)
        if stop:
            # Every rank reaches this line at the same step. Deadlines differ per rank (a rank
            # that got no signal has none), so the save decision is also made together:
            # save only if every rank has time.
            estimate = 1.5 * last_save_s if last_save_s is not None else 60.0
            can_save = all_reduce_sum([float(preempt.time_left() > estimate)], dist)[0] == dist.world
            if dist.main:
                print(f"[train] stop agreed at step {step}; saving: {can_save}", flush=True)
            if can_save and step < cfg.max_steps:
                ckpt.save_checkpoint(out / "ckpt", step, dist, model, opt,
                                     {"train_s": train_s, "config": cfg.to_dict()}, cfg.ckpt_keep, sharded)
            if step < cfg.max_steps:
                exit_code = EXIT_REQUEUE
                break
        if due and step < cfg.max_steps:
            last_save_s = ckpt.save_checkpoint(out / "ckpt", step, dist, model, opt,
                                               {"train_s": train_s, "config": cfg.to_dict()}, cfg.ckpt_keep, sharded)
            last_ckpt_s = train_s
            if dist.main:
                saved = ckpt.step_dir(out / "ckpt", step)
                size = sum(f.stat().st_size for f in saved.rglob("*") if f.is_file())
                append_jsonl(out / "ckpt.jsonl", {"step": step, "seconds": last_save_s, "bytes": size,
                                                  "files": sum(1 for f in saved.rglob("*") if f.is_file())})
            timer.end_step()  # checkpoint time is reported separately, not as step time

    if dist.main and exit_code == 0:
        trace = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
        summary = {"steps": step, "train_s": train_s, "final_loss": trace[-1]["loss"] if trace else None,
                   "tokens_per_s_median": sorted(t["tokens_per_s"] for t in trace)[len(trace) // 2] if trace else None,
                   "tokens_per_step": tokens_per_step, "world": dist.world, "resumed": resumed is not None}
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        (out / "DONE").write_text(f"{time.time()}\n")
        print(f"[train] done: {json.dumps(summary)}", flush=True)
    shutdown(dist)
    return exit_code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("overrides", nargs="*", help="key=value")
    args = ap.parse_args()
    sys.exit(train(load_config(args.config, args.overrides)))


if __name__ == "__main__":
    main()
