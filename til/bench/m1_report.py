"""Summarise an M1 session directory into one JSON file.

    python -m til.bench.m1_report results/m1/h200

Reads the per-step traces written by ``til.train`` and writes ``report.json`` next to
them. Nothing here touches a GPU; it only reads files.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

SKIP_STEPS = 100  # warm-up: cuDNN/allocator settle, learning-rate ramp


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def steady(rows: list[dict], skip: int = SKIP_STEPS) -> list[dict]:
    kept = [r for r in rows if r["step"] > skip]
    return kept or rows


def med(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def timing_summary(run: Path, skip: int = SKIP_STEPS) -> dict:
    rows = steady(read_jsonl(run / "trace.jsonl"), skip)
    names = sorted({k for r in rows for k in r.get("sections_s", {})})
    sections = {n: med([r["sections_s"][n] for r in rows if n in r["sections_s"]]) * 1e3 for n in names}
    step_ms = med([r["step_s"] for r in rows]) * 1e3
    return {
        "rows": len(rows),
        "step_ms": step_ms,
        "tokens_per_s": med([r["tokens_per_s"] for r in rows]),
        "sections_ms": sections,
        "sections_sum_ms": sum(sections.values()),
        "sections_share": {n: v / step_ms for n, v in sections.items()} if step_ms else {},
        "gpu_peak_gb": max((r.get("gpu_peak_gb") or 0.0) for r in rows) if rows else None,
    }


def compare_traces(a: Path, b: Path, key: str = "loss") -> dict:
    ra = {r["step"]: r for r in read_jsonl(a / "trace.jsonl")}
    rb = {r["step"]: r for r in read_jsonl(b / "trace.jsonl")}
    steps = sorted(set(ra) & set(rb))
    out: dict = {"steps_compared": len(steps), "last_step": steps[-1] if steps else None}
    for k in (key, "grad_norm"):
        rel = [abs(ra[s][k] - rb[s][k]) / max(abs(ra[s][k]), 1e-30) for s in steps]
        out[f"{k}_max_rel_diff"] = max(rel) if rel else None
        out[f"{k}_first_rel_diff"] = rel[0] if rel else None
        out[f"{k}_identical"] = all(ra[s][k] == rb[s][k] for s in steps)
    return out


def main(root: Path) -> dict:
    report: dict = {"root": str(root), "skip_steps": SKIP_STEPS}

    report["timing"] = {
        mode: timing_summary(root / f"timing_{mode}")
        for mode in ("none", "sync", "event")
        if (root / f"timing_{mode}").exists()
    }

    if (root / "accum_1x64").exists():
        report["accumulation"] = compare_traces(root / "accum_1x64", root / "accum_4x16")

    if (root / "resume_straight").exists():
        resume = compare_traces(root / "resume_straight", root / "resume_killed")
        resume["resumes"] = read_jsonl(root / "resume_killed" / "resumes.jsonl")
        report["resume"] = resume

    loaders = {}
    for run in sorted(root.glob("loader_*")):
        if run.is_dir():
            loaders[run.name] = timing_summary(run, skip=30)
    report["loader"] = loaders

    train = root / "train_30m"
    if train.exists():
        evals = read_jsonl(train / "eval.jsonl")
        ckpts = read_jsonl(train / "ckpt.jsonl")
        below = next((e for e in evals if e["val_loss"] < 1.6), None)
        report["train_30m"] = {
            "summary": json.loads((train / "summary.json").read_text()),
            "timing": timing_summary(train),
            "first_eval_below_1.6": below,
            "final_eval": evals[-1] if evals else None,
            "evals": [(e["step"], round(e["val_loss"], 4)) for e in evals],
            "ckpt_seconds_median": med([c["seconds"] for c in ckpts]),
            "ckpt_count": len(ckpts),
        }

    (root / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
