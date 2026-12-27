"""Summarise the instrumented M2 scaling rerun (configs/sessions/m2b.yaml).

    python -m til.bench.m2b_report results/m2/h200b

For every run: tokens per second, each rank's forward and backward time, and each GPU's
temperature, clock and throttle state sampled once a second WHILE the run was going.
Scaling efficiency is computed twice: against the 1-GPU run on the same GPUs' first
GPU ("same GPUs"), and against the fastest 1-GPU run of that configuration ("best").
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from til.bench.m1_report import read_jsonl

SKIP_STEPS = 15
med = statistics.median


def telemetry(run: Path) -> dict:
    """Per GPU index: median and max temperature, median clock, and share of samples with
    thermal slowdown, over the samples where the GPU was busy (utilisation 50% or more)."""
    per: dict[int, list[tuple[float, float, float, int, float]]] = {}
    path = run / "gpu_telemetry.csv"
    if not path.exists():
        return {}
    for line in path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        try:
            idx, temp, power = int(parts[1]), float(parts[2]), float(parts[3].split()[0])
            clock, reasons, util = float(parts[4].split()[0]), int(parts[5], 16), float(parts[6].split()[0])
        except (ValueError, IndexError):
            continue
        per.setdefault(idx, []).append((temp, power, clock, reasons, util))
    out = {}
    for idx, rows in sorted(per.items()):
        busy = [r for r in rows if r[4] >= 50] or rows
        out[idx] = {"samples_busy": len(busy), "temp_median": med([r[0] for r in busy]), "temp_max": max(r[0] for r in busy),
                    "power_median_w": med([r[1] for r in busy]), "clock_median_mhz": med([r[2] for r in busy]),
                    "clock_min_mhz": min(r[2] for r in busy),
                    # bit 0x20 is "software thermal slowdown"; 0x4 is the power cap, which a
                    # GPU at full speed also reports; 0x1 is idle
                    "thermal_share": sum(1 for r in busy if r[3] & 0x20) / len(busy),
                    "reasons_seen": sorted({hex(r[3]) for r in busy}),
                    "was_busy": sum(1 for r in rows if r[4] >= 50) >= 3}
    return out


def run_stats(run: Path) -> dict | None:
    rows = [r for r in read_jsonl(run / "trace.jsonl") if r["step"] > SKIP_STEPS]
    if not rows or not (run / "DONE").exists():
        return None
    ranks = {0: {k: med([r["sections_s"][k] for r in rows]) * 1e3 for k in ("forward", "backward")}}
    for f in sorted(run.glob("trace_rank*.jsonl")):
        rr = [r for r in read_jsonl(f) if r["step"] > SKIP_STEPS]
        if rr:
            ranks[int(f.stem.removeprefix("trace_rank"))] = {k: med([r["sections_s"][k] for r in rr]) * 1e3
                                                             for k in ("forward", "backward")}
    cfg = json.loads((run / "config.json").read_text())
    return {"tokens_per_s": med([r["tokens_per_s"] for r in rows]), "step_ms": med([r["step_s"] for r in rows]) * 1e3,
            "batch_size": cfg["batch_size"], "rank_ms": ranks, "gpus": telemetry(run),
            "host": json.loads((run / "env.json").read_text()).get("host")}


def main(root: Path) -> dict:
    runs = {p.name: s for p in sorted(root.iterdir()) if p.is_dir() and (s := run_stats(p))}
    report: dict = {"root": str(root), "skip_steps": SKIP_STEPS, "runs": runs, "scaling": {}}
    for tag in ("g2", "g2m"):
        table: dict = {}
        for kind in ("strong", "weak"):
            ones = {name: s for name, s in runs.items() if re.fullmatch(rf"{tag}_{kind}_n1_gpu\d_r\d", name)}
            if not ones:
                continue
            best = max(s["tokens_per_s"] for s in ones.values())
            by_gpu = {g: med([s["tokens_per_s"] for n, s in ones.items() if f"_gpu{g}_" in n])
                      for g in sorted({re.search(r"_gpu(\d)_", n).group(1) for n in ones})}
            rows = {"n1": {"by_gpu": by_gpu, "best": best}}
            for g, one in by_gpu.items():
                twos = [s["tokens_per_s"] for n, s in runs.items() if re.fullmatch(rf"{tag}_{kind}_n2_gpu{g}_r\d", n)]
                if twos:
                    rows[f"n2_gpu{g}"] = {"tokens_per_s": med(twos), "min": min(twos), "max": max(twos),
                                          "eff_same_gpus": med(twos) / (2 * one), "eff_best": med(twos) / (2 * best)}
            fours = [s["tokens_per_s"] for n, s in runs.items() if re.fullmatch(rf"{tag}_n4_r\d", n)]
            if fours:
                mean_one = statistics.mean(by_gpu.values())
                rows["n4"] = {"tokens_per_s": med(fours), "min": min(fours), "max": max(fours),
                              "eff_mean_of_measured_gpus": med(fours) / (4 * mean_one), "eff_best": med(fours) / (4 * best)}
            nosync = [s["tokens_per_s"] for n, s in runs.items() if re.fullmatch(rf"{tag}_n4_nosync_r\d", n)]
            if nosync and fours:
                rows["n4_nosync"] = {"tokens_per_s": med(nosync), "sync_over_nosync": med(fours) / med(nosync)}
            table[kind] = rows
        report["scaling"][tag] = table
    (root / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
