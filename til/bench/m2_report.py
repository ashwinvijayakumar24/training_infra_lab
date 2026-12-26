"""Summarise an M2 session directory (DDP scaling and gradient checks) into one JSON file.

    python -m til.bench.m2_report results/m2/h200

Scaling efficiency at N GPUs is (tokens per second at N) / (N x tokens per second at 1).

- Strong scaling: the global batch is fixed, so each GPU's share shrinks as N grows.
- Weak scaling: each GPU's batch is fixed, so the global batch grows with N.

Each configuration ran several times; the table reports the median and the lowest and
highest value. Nothing here touches a GPU.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from til.bench.m1_report import read_jsonl

SKIP_STEPS = 20


def run_stats(run: Path) -> dict | None:
    rows = [r for r in read_jsonl(run / "trace.jsonl") if r["step"] > SKIP_STEPS]
    if not rows or not (run / "DONE").exists():
        return None
    med = statistics.median
    sections = {k: med([r["sections_s"][k] for r in rows]) * 1e3 for k in rows[0]["sections_s"]}
    cfg = json.loads((run / "config.json").read_text())
    return {"tokens_per_s": med([r["tokens_per_s"] for r in rows]), "step_ms": med([r["step_s"] for r in rows]) * 1e3,
            "sections_ms": sections, "gpu_peak_gb": max(r.get("gpu_peak_gb", 0.0) for r in rows),
            "batch_size": cfg["batch_size"], "host": json.loads((run / "env.json").read_text()).get("host")}


def spread(values: list[float]) -> dict:
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def scaling(root: Path, tag: str) -> dict:
    """Group runs named <tag>_<strong|weak>_n<N>_r<rep> and compute efficiencies."""
    runs: dict[tuple[str, int], list[dict]] = {}
    for run in sorted(root.glob(f"{tag}_*_n*_r*")):
        m = re.fullmatch(rf"{tag}_(strong|weak)_n(\d)_r(\d)", run.name)
        stats = run_stats(run) if m else None
        if stats:
            runs.setdefault((m.group(1), int(m.group(2))), []).append(stats)
    if ("strong", 4) in runs:  # the same configuration closes both curves
        runs.setdefault(("weak", 4), runs[("strong", 4)])
    out: dict = {}
    for kind in ("strong", "weak"):
        base = runs.get((kind, 1))
        if not base:
            continue
        base_tps = statistics.median([r["tokens_per_s"] for r in base])
        table = {}
        for n in (1, 2, 4):
            group = runs.get((kind, n))
            if not group:
                continue
            tps = [r["tokens_per_s"] for r in group]
            sec = {k: statistics.median([r["sections_ms"][k] for r in group]) for k in group[0]["sections_ms"]}
            table[n] = {"batch_per_gpu": group[0]["batch_size"], "tokens_per_s": spread(tps),
                        "speedup": statistics.median(tps) / base_tps,
                        "efficiency": spread([t / (n * base_tps) for t in tps]),
                        "step_ms": statistics.median([r["step_ms"] for r in group]), "sections_ms": sec,
                        "gpu_peak_gb": max(r["gpu_peak_gb"] for r in group)}
        out[kind] = table
    return out


def main(root: Path) -> dict:
    report: dict = {"root": str(root), "skip_steps": SKIP_STEPS}

    grads = {}
    for run in sorted([*root.glob("grad_*"), *root.glob("break_*")]):
        res = run / "result.json"
        if res.exists():
            r = json.loads(res.read_text())
            grads[run.name] = {k: r.get(k) for k in ("world", "precision", "mode", "dropout", "accum", "against",
                                                     "rel_l2_error", "max_abs_diff", "cosine", "grad_norm",
                                                     "sequences_per_rank", "valid_tokens_per_rank", "loss_per_rank")}
    report["gradients"] = grads

    report["scaling"] = {"gpt2": scaling(root, "g2"), "gpt2-medium": scaling(root, "g2m")}
    singles = {}
    for run in sorted([*root.glob("s30m_*"), *root.glob("*_nosync_*")]):
        stats = run_stats(run)
        if stats:
            singles[run.name] = stats
    report["single_runs"] = singles

    session = read_jsonl(root / "session.jsonl")
    report["session"] = {"steps": len([s for s in session if s["name"] != "_warm"]),
                         "failed": [s["name"] for s in session if s.get("exit_code") not in (0, None)],
                         "seconds": sum(s.get("seconds", 0) for s in session),
                         "warm": next((s for s in session if s["name"] == "_warm"), None)}
    (root / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
