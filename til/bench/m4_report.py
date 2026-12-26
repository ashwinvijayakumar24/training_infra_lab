"""Summarise a failure-drill session (M4) into one JSON file with a verdict per drill.

    python -m til.bench.m4_report results/m4/h200
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from til.bench.m1_report import read_jsonl

POINTS = ("ckpt_begin", "ckpt_after_model", "ckpt_before_manifest", "ckpt_before_rename", "ckpt_after_rename")


def losses(run: Path) -> dict[int, float]:
    return {r["step"]: r["loss"] for r in read_jsonl(run / "trace.jsonl")}


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def main(root: Path) -> dict:
    attempts: dict[str, list[dict]] = {}
    for rec in read_jsonl(root / "session.jsonl"):
        attempts.setdefault(rec["name"], []).append(rec)
    brief = lambda name: [{"exit_code": a["exit_code"], "seconds": a["seconds"], "timed_out": a.get("timed_out")}
                          for a in attempts.get(name, [])]
    report: dict = {"root": str(root)}

    d1 = {name: {"attempts": brief(name), "last_step_logged": max(losses(root / name), default=None)}
          for name in ("d1_srun_no_kill_flag", "d1_srun_kill_flag", "d1_torchrun")}
    report["drill1_kill_one_rank"] = d1

    d2 = {}
    straight = losses(root / "d2_straight")
    for sig in ("sigusr1", "sigterm"):
        run = root / f"d2_{sig}"
        got = losses(run)
        resumes = read_jsonl(run / "resumes.jsonl")
        d2[sig] = {"attempts": brief(f"d2_{sig}"), "resumed_from_step": resumes[0]["step"] if resumes else None,
                   "lost_steps": resumes[0]["lost_steps"] if resumes else None,
                   "downtime_s": resumes[0]["downtime_s"] if resumes else None,
                   "every_step_once": sorted(got) == list(range(1, len(got) + 1)) and len(got) == len(straight),
                   "identical_to_straight": got == straight,
                   "max_rel_diff_to_straight": max((abs(got[s] - straight[s]) / abs(straight[s])
                                                    for s in got if s in straight), default=None)}
    report["drill2_stop_signal"] = d2

    d3 = {}
    for point in POINTS:
        found = load(root / f"d3_{point}_found" / "result.json")
        got = losses(root / f"d3_{point}")
        resumes = read_jsonl(root / f"d3_{point}" / "resumes.jsonl")
        d3[point] = {"find_latest": found.get("find_latest"), "tmp_dirs_left": found.get("tmp_dirs"),
                     "rejected": found.get("rejected"), "resumed_from": [r["step"] for r in resumes],
                     "every_step_once": sorted(got) == list(range(1, 61))}
    report["drill3_kill_inside_checkpoint"] = d3

    d4 = {}
    for kind in ("ddp", "fsdp"):
        flip = load(root / f"d4_{kind}_flip" / "result.json")
        resumes = read_jsonl(root / f"d4_{kind}" / "resumes.jsonl")
        got = losses(root / f"d4_{kind}")
        d4[kind] = {"flipped": flip.get("flipped"), "find_latest_after_flip": flip.get("find_latest"),
                    "rejected": resumes[0]["rejected"] if resumes else None,
                    "resumed_from_step": resumes[0]["step"] if resumes else None,
                    "lost_steps": resumes[0]["lost_steps"] if resumes else None,
                    "every_step_once": sorted(got) == list(range(1, 61))}
    report["drill4_corruption"] = d4

    d5 = {}
    for kind in ("ddp", "fsdp"):
        a, b = losses(root / f"d5_{kind}_straight"), losses(root / f"d5_{kind}_killed")
        diff = [s for s in sorted(a) if s in b and a[s] != b[s]]
        d5[kind] = {"steps": len(a), "steps_resumed_run": len(b), "identical": a == b and bool(a),
                    "first_differing_step": diff[0] if diff else None,
                    "attempts": brief(f"d5_{kind}_killed"), "final_loss": a.get(max(a, default=0))}
    report["drill5_exact_resume"] = d5

    (root / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
