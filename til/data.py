"""Token shards on disk and a loader whose batches are a pure function of the step.

**Storage.** ``scripts/prepare_data.py`` writes each split as flat ``uint16`` files
(GPT-2 token ids are below 65536) plus ``manifest.json`` with each shard's token count and
SHA-256. Shards are memory-mapped: the operating system pages them in on demand and keeps
them in its file cache, so nothing is "loaded".

**Sampling.** Optimizer step ``s`` draws one GLOBAL list of start positions from
``(seed, split, s)``, of length ``batch_size * world * accum``. Micro-batch ``m`` is the
``m``-th block of ``batch_size * world`` entries, and rank ``r`` of ``W`` takes entries
``r, r+W, r+2W, ...`` of that block. So the set of sequences behind one optimizer step
depends only on the step and the total count, not on how the count is split across ranks
or micro-batches. Consequences, each of which an experiment relies on:

- No loader state exists, so a checkpoint needs only the step number to resume the data
  stream exactly.
- 1 rank with batch 64 and 4 ranks with batch 16 see the same 64 sequences, so the DDP
  gradient can be compared with the single-process one (M2).
- 4 accumulated micro-batches of 16 see the same 64 sequences as one batch of 64 (M1).
- A run saved at one world size and resumed at another continues the same data stream (M5).

At real scale one assigns whole shards to ranks instead, because a global random index
needs every rank to reach every shard. Here the whole dataset is under 1 GB.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

SPLIT_IDS = {"train": 0, "val": 1}


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_shards(tokens_iter, out_dir: Path, split: str, shard_tokens: int) -> list[dict]:
    """Write a stream of uint16 arrays as shards of ``shard_tokens`` tokens (the last one
    may be shorter). Returns the manifest entries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    buf: list[np.ndarray] = []
    buffered = 0

    def flush(n: int) -> None:
        nonlocal buf, buffered
        data = np.concatenate(buf) if len(buf) > 1 else buf[0]
        head, tail = data[:n], data[n:]
        name = f"{split}_{len(entries):03d}.bin"
        head.astype(np.uint16).tofile(out_dir / name)
        entries.append({"file": name, "tokens": int(head.size), "sha256": sha256_file(out_dir / name)})
        buf, buffered = ([tail] if tail.size else []), int(tail.size)

    for arr in tokens_iter:
        buf.append(np.asarray(arr, dtype=np.uint16))
        buffered += buf[-1].size
        while buffered >= shard_tokens:
            flush(shard_tokens)
    if buffered:
        flush(buffered)
    return entries


class TokenData:
    """All shards of one split, addressed by a global "start position" index."""

    def __init__(self, data_dir: str | Path, split: str, seq_len: int, verify: bool = False):
        data_dir = Path(data_dir)
        manifest = json.loads((data_dir / "manifest.json").read_text())
        self.split, self.seq_len, self.vocab = split, seq_len, manifest["vocab"]
        self.shards: list[np.memmap] = []
        starts = []
        for e in manifest["splits"][split]:
            path = data_dir / e["file"]
            if verify and sha256_file(path) != e["sha256"]:
                raise OSError(f"checksum mismatch for {path}")
            m = np.memmap(path, dtype=np.uint16, mode="r")
            if m.size != e["tokens"]:
                raise OSError(f"{path} has {m.size} tokens, manifest says {e['tokens']}")
            if m.size > seq_len + 1:  # a sequence never crosses a shard boundary
                self.shards.append(m)
                starts.append(m.size - seq_len - 1)
        if not self.shards:
            raise ValueError(f"no shard of split {split!r} is longer than seq_len+1")
        self.cum = np.cumsum(starts)  # cum[i] = number of valid starts in shards 0..i
        self.n_starts = int(self.cum[-1])
        self.tokens = int(sum(m.size for m in self.shards))

    def positions(self, seed: int, step: int, n: int) -> np.ndarray:
        """The global batch for optimizer step ``step``: ``n`` start positions."""
        rng = np.random.default_rng([seed, SPLIT_IDS[self.split], step])
        return rng.integers(0, self.n_starts, size=n)

    def gather(self, positions: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Inputs and next-token targets for the given start positions (CPU int64)."""
        x = np.empty((len(positions), self.seq_len + 1), dtype=np.int64)
        shard_idx = np.searchsorted(self.cum, positions, side="right")
        for i, (p, s) in enumerate(zip(positions, shard_idx)):
            off = int(p - (self.cum[s - 1] if s else 0))
            x[i] = self.shards[s][off:off + self.seq_len + 1]
        t = torch.from_numpy(x)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    def batch(self, seed: int, step: int, micro: int, accum: int, rank: int, world: int,
              batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's slice of micro-batch ``micro`` of the step's global batch."""
        per_micro = batch_size * world
        block = self.positions(seed, step, per_micro * accum)[micro * per_micro:(micro + 1) * per_micro]
        return self.gather(block[rank::world])
