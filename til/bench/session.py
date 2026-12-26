"""Run a list of training or benchmark steps back to back inside ONE GPU allocation.

    python -m til.bench.session configs/sessions/m2_scaling.yaml

Why: a scaling curve needs the 1-, 2- and 4-GPU points on the same node and GPU type,
and each separate job would wait in the queue on its own (docs/DECISIONS.md D4). One
4-GPU allocation runs every point as its own ``srun`` step with the rank count it needs.

The plan file is YAML:

    out: results/m2/scaling_h200          # each step writes to <out>/<name>
    common: [model=gpt2, max_steps=300]   # overrides added to every step
    steps:
      - {name: weak_n1, ranks: 1, args: [batch_size=16]}
      - {name: weak_n4, ranks: 4, args: [batch_size=16]}
      - {name: probe, ranks: 2, module: til.bench.smoke, args: []}
      - name: resume_drill           # dies once at step 150, then the retry resumes
        ranks: 1
        retries: 1
        env: {TIL_FAULT: step_150, TIL_FAULT_ONCE: "{out}.fired"}

``env`` adds environment variables for the step (``{out}`` is replaced by the step's
directory). ``retries`` reruns a step that failed, which is how a kill-and-resume drill
is written: the fault fires once, and the retry resumes from the last checkpoint.

Behaviour:

- A step whose directory already has ``DONE`` is skipped, so a session that was preempted
  and resubmitted continues with the first unfinished step.
- A stop signal (SIGTERM, SIGUSR1) is forwarded to the running step. The step's ranks
  checkpoint and exit with 75; the session then exits with 75 so the job script resubmits.
- A step that fails with a real error is recorded and the session moves on, so one bad
  configuration does not waste the allocation. The session's exit code is then 1.
- ``<out>/session.jsonl`` gets one line per step attempt: name, ranks, exit code, seconds,
  and each GPU's temperature, power and clock speed before and after.
- ``warm: [glob, ...]`` in the plan reads those files once before the first step.

Under Slurm each step is ``srun --ntasks=R --kill-on-bad-exit=1``.
Outside Slurm (tests, a laptop) it is ``scripts/launch_local.py -n R``.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

EXIT_REQUEUE = 75


def step_command(ranks: int, module: str, args: list[str]) -> list[str]:
    py = [sys.executable, "-m", module, *args]
    if os.environ.get("SLURM_JOB_ID"):
        # every rank sees all the job's GPUs and uses the one matching its rank (F0.16)
        return ["srun", f"--ntasks={ranks}", "--overlap",
                f"--cpus-per-task={os.environ.get('SLURM_CPUS_PER_TASK', '4')}",
                f"--kill-on-bad-exit={os.environ.get('TIL_KILL_ON_BAD_EXIT', '1')}", "--label", *py]
    return [sys.executable, "scripts/launch_local.py", "-n", str(ranks), "--", *py[1:]]


GPU_QUERIES = ("index,temperature.gpu,power.draw,utilization.gpu,memory.used,pstate",
               "index,clocks.current.graphics,clocks.max.graphics",
               "index,clocks_throttle_reasons.active")


def gpu_snapshot() -> dict | None:
    """Temperature, power draw and clock speed of every GPU in the allocation, so a run
    that is slow because the GPU was slow can be recognised afterwards (F1.11). Each
    query is tried on its own: an unsupported field must not lose the others."""
    snap = {}
    for query in GPU_QUERIES:
        try:
            res = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return snap or None
        if res.returncode == 0:
            snap[query] = res.stdout.strip().splitlines()
    return snap or None


def warm_files(patterns: list[str]) -> dict:
    """Read files once so they are in the operating system's file cache before anything
    is timed. Without this the first runs on a fresh node wait on storage (F1.2, F1.10)."""
    t0, total = time.time(), 0
    for pattern in patterns:
        for path in sorted(Path().glob(pattern)):
            with open(path, "rb") as f:
                while chunk := f.read(1 << 24):
                    total += len(chunk)
    return {"warm_bytes": total, "warm_seconds": round(time.time() - t0, 2)}


def main() -> int:
    plan = yaml.safe_load(Path(sys.argv[1]).read_text())
    out = Path(plan["out"])
    out.mkdir(parents=True, exist_ok=True)
    if plan.get("warm"):
        rec = {"name": "_warm", **warm_files(plan["warm"]), "time_unix": time.time(),
               "job_id": os.environ.get("SLURM_JOB_ID")}
        with open(out / "session.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[session] warmed the file cache: {rec}", flush=True)
    stop: dict = {"signal": None}
    current: dict = {"proc": None}

    def on_signal(signum, frame):
        stop["signal"] = stop["signal"] or signal.Signals(signum).name
        print(f"[session] {signal.Signals(signum).name}: forwarding to the running step", flush=True)
        proc = current["proc"]
        if proc is not None and proc.poll() is None:
            proc.send_signal(signum)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)

    failed = 0
    for step in plan["steps"]:
        name, ranks = step["name"], int(step.get("ranks", 1))
        step_out = out / name
        if (step_out / "DONE").exists():
            print(f"[session] {name}: already done, skipping", flush=True)
            continue
        if stop["signal"]:
            break
        args = [*plan.get("common", []), *step.get("args", []), f"out={step_out}"]
        cmd = step_command(ranks, step.get("module", "til.train"), args)
        env = {**os.environ, **{k: str(v).replace("{out}", str(step_out)) for k, v in step.get("env", {}).items()}}
        for attempt in range(1 + int(step.get("retries", 0))):
            print(f"[session] {name} (attempt {attempt + 1}): {' '.join(cmd)}", flush=True)
            gpu_before = gpu_snapshot()
            t0 = time.time()
            current["proc"] = subprocess.Popen(cmd, env=env)
            while True:  # wait() is interrupted by signals; the handler forwards them
                try:
                    rc = current["proc"].wait()
                    break
                except InterruptedError:
                    continue
            rec = {"name": name, "ranks": ranks, "attempt": attempt + 1, "exit_code": rc,
                   "seconds": round(time.time() - t0, 1), "time_unix": time.time(),
                   "job_id": os.environ.get("SLURM_JOB_ID"), "signal": stop["signal"],
                   "gpu_before": gpu_before, "gpu_after": gpu_snapshot()}
            with open(out / "session.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[session] {name}: exit {rc} after {rec['seconds']} s", flush=True)
            if rc in (0, EXIT_REQUEUE) or stop["signal"]:
                break
        if rc == EXIT_REQUEUE or stop["signal"]:
            return EXIT_REQUEUE
        if rc != 0:
            failed += 1
    if stop["signal"]:
        return EXIT_REQUEUE
    if not failed:
        (out / "DONE").write_text(f"{time.time()}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
