"""Fault injection for the failure drills: die at a named point, as if SIGKILLed.

``TIL_FAULT=name[@rank]`` makes the process kill itself with SIGKILL the first time it
reaches ``fault_point(name)`` (on that rank only, if given). SIGKILL cannot be caught, so
no ``finally`` block, ``atexit`` hook or buffered write runs: this is what a node crash or
an out-of-memory kill looks like from inside.

``TIL_FAULT_ONCE=<file>``: the fault fires only if the file does not exist, and creates
it first, so the resumed run does not die at the same point again.

``TIL_SIGNAL=SIGUSR1:name[@rank]`` instead sends that signal to the process itself at the
named point. It lets a drill deliver a stop signal to exactly one rank at an exact step.
"""
from __future__ import annotations

import os
import signal
from pathlib import Path


def _matches(spec: str, name: str, rank: int) -> bool:
    want, _, want_rank = spec.partition("@")
    return want == name and (not want_rank or int(want_rank) == rank)


def fault_point(name: str, rank: int = 0) -> None:
    sig_spec = os.environ.get("TIL_SIGNAL", "")
    if sig_spec:
        sig_name, _, where = sig_spec.partition(":")
        if _matches(where, name, rank):
            os.kill(os.getpid(), getattr(signal, sig_name))
    spec = os.environ.get("TIL_FAULT", "")
    if not spec:
        return
    if not _matches(spec, name, rank):
        return
    once = os.environ.get("TIL_FAULT_ONCE")
    if once:
        if Path(once).exists():
            return
        Path(once).write_text(f"{name}@{rank}\n")
    print(f"[fault] rank {rank}: SIGKILL at {name}", flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
