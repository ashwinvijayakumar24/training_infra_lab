"""Compute ONE gradient of the model on a fixed batch, on 1 or N ranks, and compare it
with a reference gradient element by element.

    python -m til.bench.gradcheck out=DIR model=gpt2 global_batch=64 [key=value ...]

This is the direct test of "DDP matches one large batch" (M2). Comparing loss curves
over many steps does not test it: rounding differences are amplified by training
(docs/FINDINGS.md F1.9). Here nothing is trained. Every run starts from the same weights
(same seed), takes the same ``global_batch`` sequences (same seed, step 0), runs one
forward and backward pass, and rank 0 writes the gradient that the optimizer would see.

How the global batch is given to the ranks (``mode``):

- ``equal``: rank r takes sequences r, r+N, r+2N, ... Every rank has the same count.
- ``unequal``: rank 0 takes most of the batch and the others take a few each. DDP
  averages the ranks' gradients with equal weight, so a sequence on a small rank counts
  for more than it does in the single large batch.
- ``tokens``: equal sequence counts, but part of each sequence's targets is ignored by
  the loss, and how much depends on the sequence. Each rank's loss is a mean over ITS
  valid tokens; the mean of those means is not the mean over all valid tokens.

With one rank, all three modes are the single large batch (with the same ignored tokens
in ``tokens`` mode), which is the reference.

Keys: ``model``, ``data_dir``, ``global_batch``, ``precision`` (fp32|bf16), ``dropout``,
``mode``, ``accum`` (1 rank only: split the batch into micro-batches), ``seed``,
``compare`` (directory of a reference run; writes the comparison), ``save_grad``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from til.data import TokenData
from til.dist import all_reduce_sum, init_dist, shutdown
from til.model import MODEL_SIZES, build_model

DEFAULTS = {"model": "30m", "data_dir": "data/tinystories", "global_batch": 64, "precision": "fp32",
            "dropout": 0.0, "mode": "equal", "accum": 1, "seed": 1337, "compare": "", "save_grad": False,
            "out": ""}
IGNORE = -100  # F.cross_entropy skips targets with this value


def parse(argv: list[str]) -> dict:
    cfg = dict(DEFAULTS)
    for item in argv:
        key, sep, value = item.partition("=")
        if not sep or key not in cfg:
            raise KeyError(f"bad argument {item!r}")
        kind = type(cfg[key])
        cfg[key] = value.lower() in ("1", "true", "yes") if kind is bool else kind(value)
    return cfg


def assignment(mode: str, n: int, rank: int, world: int) -> np.ndarray:
    """Indices (into the global batch of ``n`` sequences) that this rank computes on."""
    idx = np.arange(n)
    if mode != "unequal" or world == 1:
        return idx[rank::world]
    small = max(1, n // (2 * world))
    first = n - small * (world - 1)
    return idx[:first] if rank == 0 else idx[first + (rank - 1) * small:first + rank * small]


def keep_lengths(mode: str, n: int, seq_len: int) -> np.ndarray:
    """How many leading target tokens of each global sequence count towards the loss."""
    if mode != "tokens":
        return np.full(n, seq_len)
    return np.array([max(1, seq_len * (4 - i % 4) // 4) for i in range(n)])


def compare(grad: torch.Tensor, ref: torch.Tensor) -> dict:
    grad, ref = grad.double(), ref.double()
    diff = grad - ref
    return {"rel_l2_error": float(diff.norm() / ref.norm()),
            "max_abs_diff": float(diff.abs().max()),
            "cosine": float(torch.dot(grad, ref) / (grad.norm() * ref.norm())),
            "norm": float(grad.norm()), "ref_norm": float(ref.norm())}


def main(argv: list[str]) -> int:
    cfg = parse(argv)
    out = Path(cfg["out"])
    dist = init_dist(want_group=False)
    seq_len = MODEL_SIZES[cfg["model"]].ctx
    n = cfg["global_batch"]

    torch.manual_seed(cfg["seed"])  # the same weights in every run and on every rank
    model = build_model(cfg["model"], cfg["dropout"]).to(dist.device)
    torch.manual_seed(cfg["seed"] + 1 + dist.rank)  # as in training: a dropout stream per rank
    net = model
    if dist.world > 1:
        from torch.nn.parallel import DistributedDataParallel

        ids = [dist.device.index] if dist.device.type == "cuda" else None
        net = DistributedDataParallel(model, device_ids=ids)
    net.train()

    data = TokenData(cfg["data_dir"], "train", seq_len)
    positions = data.positions(cfg["seed"], 0, n)
    mine = assignment(cfg["mode"], n, dist.rank, dist.world)
    keep = keep_lengths(cfg["mode"], n, seq_len)
    accum = cfg["accum"] if dist.world == 1 else 1
    t0 = time.time()
    loss_total, valid = 0.0, 0
    for part in np.array_split(mine, accum):
        x, y = data.gather(positions[part])
        for row, i in enumerate(part):
            y[row, keep[i]:] = IGNORE
        valid += int((y != IGNORE).sum())
        with torch.autocast(device_type=dist.device.type, dtype=torch.bfloat16, enabled=cfg["precision"] == "bf16"):
            loss = net(x.to(dist.device), y.to(dist.device)) / accum
        loss.backward()
        loss_total += loss.item()
    per_rank = all_reduce_sum([float(len(mine)) if r == dist.rank else 0.0 for r in range(dist.world)]
                              + [float(valid) if r == dist.rank else 0.0 for r in range(dist.world)]
                              + [loss_total if r == dist.rank else 0.0 for r in range(dist.world)], dist)

    if dist.main:
        out.mkdir(parents=True, exist_ok=True)
        grad = torch.cat([p.grad.detach().float().flatten().cpu() for p in model.parameters()])
        w = dist.world
        result = {**cfg, "world": w, "device": str(dist.device), "seq_len": seq_len,
                  "sequences_per_rank": per_rank[:w], "valid_tokens_per_rank": per_rank[w:2 * w],
                  "loss_per_rank": per_rank[2 * w:], "grad_norm": float(grad.double().norm()),
                  "seconds": round(time.time() - t0, 2), "time_unix": time.time()}
        if cfg["compare"]:
            ref = torch.load(Path(cfg["compare"]) / "grad.pt")
            result["against"] = cfg["compare"]
            result.update(compare(grad, ref))
        if cfg["save_grad"]:
            torch.save(grad, out / "grad.pt")
        (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
        (out / "DONE").write_text(f"{time.time()}\n")
        print(f"[gradcheck] {json.dumps({k: result[k] for k in result if k not in DEFAULTS})}", flush=True)
    shutdown(dist)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
