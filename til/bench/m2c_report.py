"""Summarise the third M2 scaling run (configs/sessions/m2c.yaml).

    python -m til.bench.m2c_report results/m2/h200c

Runs are named ``<model>_<weak|strong>_n<N>_g<gpu digits>`` or ``..._n4_r<rep>``. A run
is "clean" when none of the GPUs it used reported thermal slowdown in more than 10% of
its busy samples. Efficiency is tokens per second over N times the median clean 1-GPU
run of the same model and kind, reported separately for clean and throttled runs.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from til.bench.m2b_report import run_stats

med = statistics.median
THERMAL_LIMIT = 0.10


def main(root: Path) -> dict:
    runs = {}
    for p in sorted(root.iterdir()):
        if not p.is_dir() or not (s := run_stats(p)):
            continue
        used = {i: g for i, g in s["gpus"].items() if g["was_busy"]}
        s["used_gpus"] = sorted(used)
        s["hot_gpus"] = sorted(i for i, g in used.items() if g["thermal_share"] > THERMAL_LIMIT)
        s["clean"] = not s["hot_gpus"]
        runs[p.name] = s
    report: dict = {"root": str(root), "runs": runs, "scaling": {}}
    groups: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for name, s in runs.items():
        m = re.fullmatch(r"(\w+?)_(weak|strong)_n(\d)_(?:g\d+|r\d)", name)
        if m:
            groups.setdefault((m.group(1), m.group(2)), {}).setdefault(int(m.group(3)), []).append({"name": name, **s})
    for (model, kind), by_n in sorted(groups.items()):
        ones = [r["tokens_per_s"] for r in by_n.get(1, []) if r["clean"]]
        if not ones:
            continue
        base = med(ones)
        table = {"one_gpu_clean_median": base, "one_gpu_all": {r["name"]: r["tokens_per_s"] for r in by_n[1]}}
        for n in sorted(k for k in by_n if k > 1):
            for label, pick in (("clean", True), ("with_hot_gpu", False)):
                rows = [r for r in by_n[n] if r["clean"] is pick]
                if rows:
                    t = [r["tokens_per_s"] for r in rows]
                    table[f"n{n}_{label}"] = {"runs": len(t), "tokens_per_s": med(t), "min": min(t), "max": max(t),
                                              "efficiency": med(t) / (n * base), "speedup": med(t) / base,
                                              "step_ms": med([r["step_ms"] for r in rows])}
        report["scaling"][f"{model}_{kind}"] = table
    (root / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    out = main(Path(sys.argv[1]))
    print(json.dumps(out["scaling"], indent=1))
