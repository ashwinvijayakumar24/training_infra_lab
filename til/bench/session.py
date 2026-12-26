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
- Drill options per step: ``kill_on_bad_exit: false`` (srun leaves survivors running),
  ``launcher: torchrun``, ``timeout: <seconds>`` (stop a step that hangs), ``out:
  <other step's name>`` (run in that step's directory, to resume it), and ``expect:``
  ``fail``, ``hang`` or ``requeue`` when the step is not meant to exit 0 first time.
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


def step_command(ranks: int, module: str, args: list[str], kill_on_bad_exit: bool = True,
                 launcher: str = "srun", srun_args: list[str] | None = None) -> list[str]:
    py = [sys.executable, "-m", module, *args]
    if launcher == "torchrun":
        # PyTorch's own launcher: starts the ranks itself and sets RANK and WORLD_SIZE
        return [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={ranks}", "-m", module, *args]
    if os.environ.get("SLURM_JOB_ID"):
        # every rank sees all the job's GPUs and uses the one matching its rank (F0.16)
        return ["srun", f"--ntasks={ranks}", "--overlap",
                f"--cpus-per-task={os.environ.get('SLURM_CPUS_PER_TASK', '4')}",
                f"--kill-on-bad-exit={int(kill_on_bad_exit)}", "--label", *(srun_args or []), *py]
    extra = [] if kill_on_bad_exit else ["--no-kill-on-bad-exit"]
    return [sys.executable, "scripts/launch_local.py", "-n", str(ranks), "--grace", "2", *extra, "--", *py[1:]]


def kill_leftovers(step_out: Path) -> None:
    """Kill any process still running for this step. A rank blocked in a collective
    ignores SIGTERM, and torchrun starts its workers in their own sessions, so a step that
    was stopped can leave a rank behind holding a GPU. Every rank's command line ends in
    ``out=<the step's directory>``, which identifies them exactly."""
    subprocess.run(["pkill", "-KILL", "-f", f"out={step_out}( |$)"], check=False)


def stop_step(proc: subprocess.Popen) -> None:
    """End a step that outlived its ``timeout`` (a deliberate hang). SIGTERM first, then
    SIGKILL, then cancel whatever Slurm step is still running in this job: killing
    ``srun`` does not always take the ranks with it."""
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        res = subprocess.run(["squeue", "-s", "-j", job, "-h", "-o", "%i"], capture_output=True, text=True, check=False)
        for step_id in res.stdout.split():
            if step_id.rsplit(".", 1)[-1].isdigit():  # numbered steps only, never the batch step
                subprocess.run(["scancel", "--signal=KILL", step_id], check=False)
        time.sleep(5)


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


TELEMETRY = "timestamp,index,temperature.gpu,power.draw,clocks.current.graphics,clocks_throttle_reasons.active,utilization.gpu"


def start_telemetry(step_out: Path) -> subprocess.Popen | None:
    """Sample every GPU once a second WHILE the step runs, into gpu_telemetry.csv. The
    before/after snapshots are taken when the GPUs are idle and miss throttling that
    happens under load (F2.3)."""
    try:
        step_out.mkdir(parents=True, exist_ok=True)
        log = open(step_out / "gpu_telemetry.csv", "a")  # noqa: SIM115 (closed with the process)
        return subprocess.Popen(["nvidia-smi", f"--query-gpu={TELEMETRY}", "--format=csv,noheader", "-l", "1"],
                                stdout=log, stderr=subprocess.DEVNULL)
    except OSError:
        return None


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
        step_out = out / step.get("out", name)
        expect = step.get("expect", "ok")
        done_marker = step_out / "DONE" if "out" not in step and expect == "ok" else out / f"{name}.done"
        if done_marker.exists():
            print(f"[session] {name}: already done, skipping", flush=True)
            continue
        if stop["signal"]:
            break
        args = [*plan.get("common", []), *step.get("args", []), f"out={step_out}"]
        cmd = step_command(ranks, step.get("module", "til.train"), args,
                           bool(step.get("kill_on_bad_exit", True)), step.get("launcher", "srun"),
                           step.get("srun_args"))
        limit = step.get("timeout")
        env = {**os.environ, **{k: str(v).replace("{out}", str(step_out)) for k, v in step.get("env", {}).items()}}
        for attempt in range(1 + int(step.get("retries", 0))):
            print(f"[session] {name} (attempt {attempt + 1}): {' '.join(cmd)}", flush=True)
            gpu_before = gpu_snapshot()
            sampler = start_telemetry(step_out) if plan.get("telemetry") else None
            t0 = time.time()
            current["proc"] = subprocess.Popen(cmd, env=env)
            timed_out = False
            while True:  # wait() is interrupted by signals; the handler forwards them
                try:
                    rc = current["proc"].wait(timeout=max(0.1, limit - (time.time() - t0)) if limit else None)
                    break
                except InterruptedError:
                    continue
                except subprocess.TimeoutExpired:
                    timed_out = True
                    print(f"[session] {name}: still running after {limit} s, stopping it", flush=True)
                    stop_step(current["proc"])
                    rc = current["proc"].returncode
                    break
            if timed_out or step.get("launcher") == "torchrun" or not step.get("kill_on_bad_exit", True):
                kill_leftovers(step_out)
            if sampler is not None:
                sampler.terminate()
                sampler.wait()
            rec = {"name": name, "ranks": ranks, "attempt": attempt + 1, "exit_code": rc,
                   "seconds": round(time.time() - t0, 1), "time_unix": time.time(),
                   "job_id": os.environ.get("SLURM_JOB_ID"), "signal": stop["signal"],
                   "expect": expect, "timed_out": timed_out,
                   "gpu_before": gpu_before, "gpu_after": gpu_snapshot()}
            with open(out / "session.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[session] {name}: exit {rc} after {rec['seconds']} s", flush=True)
            if stop["signal"] or rc == 0 or (rc == EXIT_REQUEUE and expect != "requeue"):
                break
        if stop["signal"] or (rc == EXIT_REQUEUE and expect != "requeue"):
            return EXIT_REQUEUE
        # expect: fail  -> the step is meant to die (a kill drill with no retry)
        # expect: hang  -> the step is meant to outlive its timeout
        # expect: requeue -> the step stops itself with exit 75 and the retry resumes it
        good = {"ok": rc == 0, "requeue": rc == 0, "fail": rc != 0 and not timed_out, "hang": timed_out}[expect]
        if good:
            done_marker.parent.mkdir(parents=True, exist_ok=True)
            if not done_marker.exists():
                done_marker.write_text(f"{time.time()}\n")
        else:
            failed += 1
    if stop["signal"]:
        return EXIT_REQUEUE
    if not failed:
        (out / "DONE").write_text(f"{time.time()}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
