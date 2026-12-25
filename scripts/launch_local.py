"""Start N ranks on this machine, the way ``srun --ntasks=N`` does on the cluster.

    python scripts/launch_local.py -n 2 -- -m til.train --config configs/toy.yaml

Everything after ``--`` is passed to Python. Each rank gets RANK, WORLD_SIZE and a shared
MASTER_PORT. Used by the tests and for rehearsing the failure drills on a laptop.

``--no-kill-on-bad-exit`` leaves the surviving ranks running when one dies, which is
what ``srun`` does without ``--kill-on-bad-exit=1``; the default kills them, as that flag
does. ``--timeout`` is a safety net for runs that are expected to hang.

Exit code: the first non-zero rank exit code (a death by signal N is reported as 128+N),
or 124 after a timeout.
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=2)
    ap.add_argument("--no-kill-on-bad-exit", action="store_true")
    ap.add_argument("--timeout", type=float, default=0.0)
    ap.add_argument("--grace", type=float, default=10.0, help="seconds between SIGTERM and SIGKILL")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = [sys.executable] + [a for a in args.rest if a != "--"]
    port = str(free_port())
    procs = []
    for rank in range(args.n):
        env = {**os.environ, "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(args.n),
               "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "PYTHONUNBUFFERED": "1"}
        # N ranks that each start one thread per core fight over the same cores
        env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // args.n)))
        procs.append(subprocess.Popen(cmd, env=env))

    def forward(signum, frame):  # pass stop signals on to the ranks, like srun
        for p in procs:
            if p.poll() is None:
                p.send_signal(signum)

    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sig, forward)

    def stop_all() -> None:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        end = time.time() + args.grace
        while time.time() < end and any(p.poll() is None for p in procs):
            time.sleep(0.05)
        for p in procs:
            if p.poll() is None:
                p.kill()

    t0, code = time.time(), 0
    while any(p.poll() is None for p in procs):
        time.sleep(0.05)
        bad = [p.returncode for p in procs if p.poll() is not None and p.returncode != 0]
        if bad and not code:
            code = bad[0] if bad[0] > 0 else 128 - bad[0]
            if not args.no_kill_on_bad_exit:
                print(f"[launch] a rank exited with {bad[0]}: stopping the others", flush=True)
                stop_all()
        if args.timeout and time.time() - t0 > args.timeout:
            print(f"[launch] timeout after {args.timeout:.0f}s: killing all ranks", flush=True)
            for p in procs:
                if p.poll() is None:
                    p.kill()
            return 124
    for p in procs:
        if p.returncode and not code:
            code = p.returncode if p.returncode > 0 else 128 - p.returncode
    return code


if __name__ == "__main__":
    sys.exit(main())
