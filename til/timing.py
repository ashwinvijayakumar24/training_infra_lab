"""Timing sections of a training step on a GPU.

**Why it is not just ``time.perf_counter()``.** A PyTorch call on a GPU tensor returns as
soon as the work is queued; the GPU does it later. A wall-clock timer around
``loss.backward()`` therefore measures how long it took to queue the backward pass, and
the real time lands on whichever later line first has to wait for the GPU (``.item()``,
``.cpu()``, a ``print`` of a tensor).

Three modes, so the difference can be measured (M1):

- ``none``: wall clock only. Wrong per section on a GPU; the step total is still right
  if the step ends with something that waits for the GPU.
- ``sync``: call ``torch.cuda.synchronize()`` (block until the GPU's queue is empty) at
  both edges of every section. Correct per section. It removes the overlap between the
  CPU queueing work and the GPU doing it, so it can slow the step slightly.
- ``event``: place CUDA events in the GPU's queue at both edges and read the time between
  them once the step is over. Correct per section without blocking mid-step. Events
  measure GPU-side time only, so a CPU-only section (data loading) reads near zero and
  its wall time is recorded beside it.

On a CPU all three reduce to the wall clock.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import torch


class StepTimer:
    def __init__(self, mode: str, device: torch.device):
        if mode not in ("none", "sync", "event"):
            raise ValueError(f"timing mode {mode!r}")
        self.cuda = device.type == "cuda"
        self.mode = mode if self.cuda else "none"
        self.wall: dict[str, float] = {}
        self.events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.t_step = time.perf_counter()

    def _sync(self) -> None:
        if self.mode == "sync":
            torch.cuda.synchronize()

    @contextmanager
    def section(self, name: str):
        self._sync()
        if self.mode == "event":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.wall[name] = self.wall.get(name, 0.0) + time.perf_counter() - t0
            if self.mode == "event":
                end.record()
                self.events.append((name, start, end))

    def end_step(self) -> dict[str, float]:
        """Seconds per section for the step just finished, plus ``total`` (wall time of
        the whole step, measured after waiting for the GPU). In ``event`` mode the
        sections are GPU-side times and ``wall_<name>`` holds the wall-clock ones."""
        if self.cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        out = dict(self.wall)
        if self.mode == "event":
            out = {f"wall_{k}": v for k, v in self.wall.items()}
            for name, start, end in self.events:
                out[name] = out.get(name, 0.0) + start.elapsed_time(end) / 1e3
        out["total"] = now - self.t_step
        self.wall, self.events, self.t_step = {}, [], now
        return out
