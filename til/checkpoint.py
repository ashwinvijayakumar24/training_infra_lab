"""Checkpoints that survive a kill at any moment and detect their own corruption.

**What an exact resume needs** (everything below is in a checkpoint):

- model weights (the unwrapped module's ``state_dict``);
- optimizer state: AdamW's two running averages per parameter and its step count, which
  sets the bias correction;
- the step number, which also fixes the learning rate (the schedule is a pure function of
  the step) and the data position (the batch is a pure function of the step, til/data.py);
- each rank's random-number-generator states (Python, NumPy, PyTorch CPU and GPU), which
  matter as soon as anything random happens in a step, such as dropout;
- the config and world size the run was started with, to refuse or flag a mismatch;
- counters that feed the summary (training seconds so far).

Not needed here: a gradient-scaler state (bfloat16 autocast uses no scaler) and
accumulated gradients (checkpoints happen only between optimizer steps).

**Layout.** ``<root>/step_00000500/`` holds ``model.pt``, ``optim.pt``,
``rng_rank<r>.pt`` (one per rank), ``state.json`` and ``MANIFEST.json``.

**Atomicity** (docs/DECISIONS.md D5). Files are written into ``step_00000500.tmp/``. Each
is flushed to disk with fsync (without it, "written" data can still be only in memory when
the node dies). ``MANIFEST.json``, listing every file's size and SHA-256, is written last.
Then the directory is renamed to its final name, which the file system does as a single
all-or-nothing operation, and the parent directory is fsynced so the rename itself is on
disk. A reader therefore sees either no ``step_00000500/`` or a complete one. ``*.tmp/``
directories are never read.

**Integrity.** ``find_latest`` walks checkpoints from newest to oldest and returns the
first whose files all match the manifest. A flipped bit or a truncated file is skipped and
reported, and the previous checkpoint is used. ``keep`` (default 2) checkpoints are kept
for that reason.

**Multiple ranks.** Rank 0 creates the temporary directory and writes the shared files;
every rank writes its own RNG file; barriers keep the phases in order.

**Sharded models (FSDP2).** No rank holds the whole model, so rank 0 cannot write it.
PyTorch's distributed checkpoint (``torch.distributed.checkpoint``, "DCP") has every
rank write its own shards into ``dcp/`` (one ``__<rank>_0.distcp`` file per rank and a
``.metadata`` index). DCP has no atomic commit and no checksums of its own, so its files
go inside the same temporary directory and are listed in the same manifest. On load, DCP
fills the shards of whatever world size is loading, which is what lets a checkpoint
saved on 4 ranks be read on 2.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from til.dist import Dist, barrier
from til.fault import fault_point

MANIFEST = "MANIFEST.json"


# ---------------------------------------------------------------------------------- RNG
def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


# ------------------------------------------------------------------------ durable writes
def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_tensor_file(obj, path: Path) -> None:
    with open(path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())


def write_text(path: Path, text: str) -> None:
    with open(path, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------------- save
def step_dir(root: Path, step: int) -> Path:
    return Path(root) / f"step_{step:08d}"


def save_checkpoint(root: Path, step: int, dist: Dist, model: torch.nn.Module,
                    opt: torch.optim.Optimizer, state: dict, keep: int = 2, sharded: bool = False) -> float:
    """Write ``<root>/step_<step>/`` atomically. Every rank must call this at the same
    step. Returns the seconds it took (on this rank)."""
    t0 = time.perf_counter()
    root = Path(root)
    final = step_dir(root, step)
    tmp = final.with_name(final.name + ".tmp")
    if dist.main:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        fault_point("ckpt_begin")
    barrier(dist)  # the directory exists before any other rank writes into it

    save_tensor_file(rng_state(), tmp / f"rng_rank{dist.rank}.pt")
    if sharded:
        import torch.distributed.checkpoint as dcp

        # a collective: every rank writes its own shards (fsynced by the writer)
        dcp.save({"model": model.state_dict(), "optim": opt.state_dict()}, checkpoint_id=tmp / "dcp")
        if dist.main:
            fault_point("ckpt_after_model")
    elif dist.main:
        save_tensor_file(model.state_dict(), tmp / "model.pt")
        fault_point("ckpt_after_model")
        save_tensor_file(opt.state_dict(), tmp / "optim.pt")
    if dist.main:
        write_text(tmp / "state.json", json.dumps({**state, "step": step, "world": dist.world,
                                                   "saved_unix": time.time()}, default=str) + "\n")
    barrier(dist)  # every rank's files are written before the manifest lists them

    if dist.main:
        fault_point("ckpt_before_manifest")
        files = {str(p.relative_to(tmp)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                 for p in sorted(tmp.rglob("*")) if p.is_file()}
        for sub in (p for p in tmp.rglob("*") if p.is_dir()):
            fsync_dir(sub)
        write_text(tmp / MANIFEST, json.dumps({"step": step, "files": files}, indent=1) + "\n")
        fsync_dir(tmp)
        fault_point("ckpt_before_rename")
        shutil.rmtree(final, ignore_errors=True)  # only a re-save of the same step
        tmp.rename(final)
        fsync_dir(root)
        fault_point("ckpt_after_rename")
        prune(root, keep)
    barrier(dist)
    return time.perf_counter() - t0


def list_checkpoints(root: Path) -> list[Path]:
    """Finished checkpoint directories, newest first. ``*.tmp`` is excluded by the name
    pattern."""
    root = Path(root)
    if not root.exists():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("step_") and p.name[5:].isdigit()]
    return sorted(dirs, key=lambda p: int(p.name[5:]), reverse=True)


def prune(root: Path, keep: int) -> None:
    for old in list_checkpoints(root)[max(keep, 1):]:
        shutil.rmtree(old, ignore_errors=True)
    for stale in Path(root).glob("step_*.tmp"):
        shutil.rmtree(stale, ignore_errors=True)


# ---------------------------------------------------------------------------------- load
def verify(ckpt: Path) -> str | None:
    """None if every file matches the manifest, else the reason it does not."""
    try:
        manifest = json.loads((ckpt / MANIFEST).read_text())
    except (OSError, ValueError) as e:
        return f"manifest unreadable: {e}"
    for name, want in manifest["files"].items():
        p = ckpt / name
        if not p.exists():
            return f"{name} is missing"
        if p.stat().st_size != want["bytes"]:
            return f"{name} has {p.stat().st_size} bytes, manifest says {want['bytes']}"
        if sha256_file(p) != want["sha256"]:
            return f"{name} fails its checksum"
    return None


def find_latest(root: Path) -> tuple[Path | None, list[dict]]:
    """The newest checkpoint that verifies, and a record of each newer one rejected."""
    rejected = []
    for ckpt in list_checkpoints(root):
        reason = verify(ckpt)
        if reason is None:
            return ckpt, rejected
        rejected.append({"checkpoint": ckpt.name, "reason": reason})
    return None, rejected


def prime_optimizer(model: torch.nn.Module, opt: torch.optim.Optimizer) -> None:
    """Make a new optimizer allocate its per-parameter state. DCP loads INTO the tensors
    of the state dict it is handed, and a new optimizer's state dict has none, so without
    this the running averages are silently not restored. One step on zero gradients
    creates them; the weights and the state are then overwritten by the load."""
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    opt.step()
    opt.zero_grad(set_to_none=True)


def load_checkpoint(ckpt: Path, dist: Dist, model: torch.nn.Module, opt: torch.optim.Optimizer,
                    sharded: bool = False) -> dict:
    """Restore model, optimizer and this rank's RNG in place. Returns ``state.json``."""
    state = json.loads((ckpt / "state.json").read_text())
    if sharded:
        import torch.distributed.checkpoint as dcp

        prime_optimizer(model, opt)
        loaded = {"model": model.state_dict(), "optim": opt.state_dict()}
        dcp.load(loaded, checkpoint_id=ckpt / "dcp")
        model.load_state_dict(loaded["model"])
        opt.load_state_dict(loaded["optim"])
    else:
        model.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True))
        opt.load_state_dict(torch.load(ckpt / "optim.pt", map_location="cpu", weights_only=True))
    rng_file = ckpt / f"rng_rank{dist.rank}.pt"
    state["rng_restored"] = state["world"] == dist.world and rng_file.exists()
    if state["rng_restored"]:  # a different world size has no matching per-rank streams
        set_rng_state(torch.load(rng_file, map_location="cpu", weights_only=False))
    return state
