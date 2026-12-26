"""Summarise an M3 session (FSDP2 against DDP) into one JSON file.

    python -m til.bench.m3_report results/m3/h200

Per run, on rank 0: tokens per second, peak GPU memory, and ``state`` = memory held
right after the optimizer step, which is weights + gradients + optimizer state (and, for
DDP, its communication buffer) with no activations. ``state`` divided by the parameter
count gives bytes per parameter, the quantity the predictions are written in.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from til.bench.m1_report import read_jsonl
from til.model import MODEL_SIZES

SKIP_STEPS = 10
GB = 1e9


def params(model: str) -> dict:
    """Parameter counts by arithmetic (building GPT-2 XL just to count it takes minutes on
    a laptop). tests/test_units.py checks this against the real model."""
    size = MODEL_SIZES[model]
    d = size.d_model
    block = 2 * 2 * d + (3 * d * d + 3 * d) + (d * d + d) + (4 * d * d + 4 * d) + (4 * d * d + d)
    root = size.vocab * d + size.ctx * d + 2 * d
    return {"total": root + size.n_layer * block, "block": block, "root": root}


def predicted(model: str, n: int) -> dict:
    """The hand calculation from docs/PREDICTIONS.md, in GB."""
    c = params(model)
    transient = 8 * c["root"] + 12 * c["block"]
    return {"ddp_state_gb": 16 * c["total"] / GB, "fsdp_resident_gb": 16 * c["total"] / n / GB,
            "transient_gb": transient / GB, "saving_gb": (16 * c["total"] * (1 - 1 / n) - transient) / GB}


def run_stats(run: Path) -> dict | None:
    rows = [r for r in read_jsonl(run / "trace.jsonl") if r["step"] > SKIP_STEPS]
    if not rows or not (run / "DONE").exists():
        return None
    cfg = json.loads((run / "config.json").read_text())
    env = json.loads((run / "env.json").read_text())
    med = statistics.median
    total = params(cfg["model"])["total"]
    out = {"model": cfg["model"], "parallel": cfg["parallel"], "world": env["world"], "batch_size": cfg["batch_size"],
           "tokens_per_s": med([r["tokens_per_s"] for r in rows]), "step_ms": med([r["step_s"] for r in rows]) * 1e3,
           "sections_ms": {k: med([r["sections_s"][k] for r in rows]) * 1e3 for k in rows[0]["sections_s"]},
           "peak_gb": max(r["gpu_peak_gb"] for r in rows), "peak_reserved_gb": max(r["gpu_peak_reserved_gb"] for r in rows),
           "state_gb": med([r["gpu_state_gb"] for r in rows]),
           "state_bytes_per_param": med([r["gpu_state_gb"] for r in rows]) * GB / total, "host": env.get("host")}
    ckpts = read_jsonl(run / "ckpt.jsonl")
    if ckpts:
        out["checkpoint"] = ckpts[-1]
    return out


def main(root: Path) -> dict:
    runs = {run.name: s for run in sorted(p for p in root.iterdir() if p.is_dir()) if (s := run_stats(run))}
    report: dict = {"root": str(root), "skip_steps": SKIP_STEPS, "runs": runs, "comparison": {}}
    for tag, model in (("L", "gpt2-large"), ("XL", "gpt2-xl")):
        if model not in MODEL_SIZES:
            continue
        for n in (2, 4):
            pred = predicted(model, n)
            for b in (4, 8):
                ddp, fsdp = runs.get(f"{tag}_ddp_n{n}_b{b}"), runs.get(f"{tag}_fsdp_n{n}_b{b}")
                if not (ddp and fsdp):
                    continue
                saving = ddp["peak_gb"] - fsdp["peak_gb"]
                report["comparison"][f"{tag}_n{n}_b{b}"] = {
                    "predicted": pred, "ddp_peak_gb": ddp["peak_gb"], "fsdp_peak_gb": fsdp["peak_gb"],
                    "saving_gb": saving, "saving_vs_predicted": saving / pred["saving_gb"],
                    "ddp_state_gb": ddp["state_gb"], "fsdp_state_gb": fsdp["state_gb"],
                    "ddp_bytes_per_param": ddp["state_bytes_per_param"],
                    "fsdp_bytes_per_param": fsdp["state_bytes_per_param"],
                    "fsdp_speed_vs_ddp": fsdp["tokens_per_s"] / ddp["tokens_per_s"]}
    (root / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
