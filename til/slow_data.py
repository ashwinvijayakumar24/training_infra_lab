"""A deliberately expensive loader, for the data-loading experiment (M1, prediction P1.3).

The normal loader (til/data.py) reads pre-tokenised shards from memory and can never be
the bottleneck: a batch is a 64 KB copy. Real pipelines do CPU work per sample (decoding,
tokenising, augmenting). This loader recreates that: every sample is cut from the RAW
text file and tokenised on the spot.

It is a standard PyTorch ``DataLoader``:

- ``num_workers=0``: the training process itself does the tokenising, so the GPU idles
  while it does.
- ``num_workers=K``: K worker processes tokenise in parallel and hand finished batches
  to the training process through a queue. Throughput should rise with K until the GPU,
  not the loader, is the limit.
- ``pin_memory``: batches are placed in page-locked memory, which lets the copy to the
  GPU run asynchronously (``non_blocking=True``).

Not deterministic across worker counts and not resumable: it exists for throughput
measurements only.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class RawTextSamples(Dataset):
    """Sample ``i`` is ``seq_len + 1`` tokens starting at a pseudo-random byte offset."""

    def __init__(self, path: str, seq_len: int, seed: int, chars_per_token: float = 6.0):
        self.path, self.seq_len, self.seed = path, seq_len, seed
        self.size = os.path.getsize(path)
        # Read comfortably more text than seq_len+1 tokens need (about 4 bytes per token
        # for English prose), so one read almost always suffices.
        self.span = int((seq_len + 1) * chars_per_token)
        self._file = None
        self._enc = None

    def __len__(self) -> int:
        return 1 << 40  # effectively endless; the sampler below draws indices

    def __getitem__(self, i: int) -> torch.Tensor:
        if self._file is None:  # opened lazily, once per worker process
            import tiktoken

            self._file = open(self.path, "rb")  # noqa: SIM115 (kept open for the worker's lifetime)
            self._enc = tiktoken.get_encoding("gpt2")
        rng = np.random.default_rng([self.seed, i])
        need = self.seq_len + 1
        while True:
            self._file.seek(int(rng.integers(0, self.size - self.span)))
            text = self._file.read(self.span).decode("utf-8", errors="ignore")
            ids = self._enc.encode_ordinary(text)
            if len(ids) >= need:
                return torch.tensor(ids[:need], dtype=torch.long)


class _Counter(torch.utils.data.Sampler):
    def __init__(self, start: int, stride: int):
        self.start, self.stride = start, stride

    def __iter__(self):
        i = self.start
        while True:
            yield i
            i += self.stride


def slow_batches(path: str, seq_len: int, batch_size: int, seed: int, rank: int, world: int,
                 workers: int, pin: bool):
    """An endless iterator of (inputs, targets) CPU tensors."""
    ds = RawTextSamples(path, seq_len, seed)
    loader = DataLoader(ds, batch_size=batch_size, sampler=_Counter(rank, world), num_workers=workers,
                        pin_memory=pin, persistent_workers=workers > 0,
                        prefetch_factor=4 if workers > 0 else None)
    for batch in loader:
        yield batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
