"""Stopping cleanly when the cluster asks: signals, a cross-rank agreement, a restart guard.

Adapted from ``pts/train/resume.py`` in rl-post-training-systems, which handled one
process. What is new for several ranks is the agreement (docs/DECISIONS.md D6).

**Signals.** The cluster warns a job with SIGTERM (preemption, time limit, cancel) or
with SIGUSR1 (the early time-limit warning requested with ``sbatch --signal``). The
handler only records the request and a deadline; it does no work, because a signal
handler can run between any two operations of the training step.

**Agreement.** Each rank may receive the signal at a different moment, or not at all.
Once per step every rank contributes its flag to a SUM all-reduce (til/train.py), and all
of them act on the combined result. So either every rank stops after step s, or none does.

**Exit code 75** tells the job script "I stopped because I was asked to: resubmit me".

**Restart guard.** Every resume appends a line to ``<out>/resumes.jsonl``. The guard
refuses to start after ``max_restarts`` resumes, or after ``max_no_progress`` consecutive
resumes from the same step, which is what a crash loop looks like.
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

EXIT_REQUEUE = 75  # stopped on request (checkpointed if there was time): resubmit
EXIT_GUARD = 3  # the restart guard refused to start: do not resubmit


class Preemption:
    def __init__(self, term_budget_s: float, usr1_budget_s: float):
        self.budgets = {"SIGTERM": term_budget_s, "SIGUSR1": usr1_budget_s}
        self.requested: str | None = None
        self.deadline = float("inf")

    def install(self) -> Preemption:
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, self._handle)
        return self

    def _handle(self, signum, frame) -> None:
        name = signal.Signals(signum).name
        if self.requested is None:
            print(f"[preempt] pid {os.getpid()} received {name}", flush=True)
        self.requested = self.requested or name
        self.deadline = min(self.deadline, time.monotonic() + self.budgets.get(name, 0.0))

    def time_left(self) -> float:
        return self.deadline - time.monotonic()


def read_resumes(out: Path) -> list[dict]:
    p = Path(out) / "resumes.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def check_guard(out: Path, step: int, max_restarts: int, max_no_progress: int) -> str | None:
    """A reason to refuse this restart, or None."""
    prev = read_resumes(out)
    if len(prev) >= max_restarts:
        return f"{len(prev)} resumes already (max_restarts={max_restarts})"
    same = 0
    for r in reversed(prev):
        if r.get("step") != step:
            break
        same += 1
    if same >= max_no_progress:
        return f"{same} consecutive resumes from step {step} without progress: probably a crash loop"
    return None


def truncate_trace(out: Path, step: int) -> int:
    """Steps after the checkpoint were lost with the killed job and will be redone: move
    their trace lines to ``trace_lost.jsonl`` so ``trace.jsonl`` has each step once."""
    p = Path(out) / "trace.jsonl"
    if not p.exists():
        return 0
    keep, lost = [], []
    for line in p.read_text().splitlines():
        try:
            rec = json.loads(line)
        except ValueError:  # a line torn by the kill
            continue
        (lost if rec.get("step", 0) > step else keep).append(line)
    if lost:
        with open(Path(out) / "trace_lost.jsonl", "a") as f:
            f.write("".join(x + "\n" for x in lost))
    tmp = p.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(x + "\n" for x in keep))
    tmp.replace(p)
    return len(lost)


def record_resume(out: Path, state: dict, ckpt_name: str, rejected: list[dict], world: int) -> dict:
    rec = {"time_unix": time.time(), "step": int(state["step"]), "checkpoint": ckpt_name,
           "saved_world": state.get("world"), "world": world, "rng_restored": state.get("rng_restored"),
           "rejected": rejected, "lost_steps": truncate_trace(out, int(state["step"])),
           "downtime_s": max(0.0, time.time() - float(state.get("saved_unix", time.time()))),
           "job_id": os.environ.get("SLURM_JOB_ID"), "restart": len(read_resumes(out)) + 1}
    with open(Path(out) / "resumes.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec
