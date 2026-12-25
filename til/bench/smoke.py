"""GPU smoke test and node survey: the job the queue race submits.

    srun -n 4 python -m til.bench.smoke out=results/m0/queue_race/h100

Rank 0 first records what the node is (``node.json``): GPUs, driver, CPU count, memory,
and how the GPUs are connected (``nvidia-smi topo -m``, which shows whether pairs of GPUs
are linked directly by NVLink or only through the host's PCIe bus). Then all ranks run a
short DDP training run of the 30M model on synthetic tokens, with one checkpoint and an
evaluation, so every code path a real run needs has executed on real GPUs.

Synthetic tokens are generated under the run directory if no dataset exists yet, so this
job has no dependency on the data preparation job.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from til.config import load_config
from til.train import train


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, check=False, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"failed: {e}"


def survey() -> dict:
    return {
        "time_unix": time.time(), "host": os.uname().nodename,
        "slurm": {k: v for k, v in os.environ.items()
                  if k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_QOS", "SLURM_NTASKS",
                           "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_JOB_NODELIST",
                           "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES")},
        "gpus": sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id --format=csv,noheader"),
        "topology": sh("nvidia-smi topo -m"),
        "nvlink": sh("nvidia-smi nvlink --status | head -40"),
        "cpu": sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|Socket|NUMA node\\(s\\)'"),
        "mem": sh("free -g | head -2"),
        "node_gres": sh("scontrol show node $(hostname -s) | grep -E 'Gres|CfgTRES|AllocTRES'"),
    }


def main() -> int:
    overrides = sys.argv[1:]
    out = next((o.split("=", 1)[1] for o in overrides if o.startswith("out=")), "results/m0/smoke")
    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))
    data_dir = Path(out) / "synthetic_data"
    if rank == 0:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "node.json").write_text(json.dumps(survey(), indent=1) + "\n")
        if not (data_dir / "manifest.json").exists():
            subprocess.run([sys.executable, "scripts/prepare_data.py", "--out", str(data_dir),
                            "--synthetic", "4000000"], check=True)
    else:  # wait for rank 0 to finish writing the synthetic shards
        for _ in range(600):
            if (data_dir / "manifest.json").exists():
                break
            time.sleep(0.5)
    defaults = ["model=30m", f"data_dir={data_dir}", "batch_size=32", "max_steps=300", "warmup_steps=20",
                "log_every=10", "eval_every=150", "eval_batches=5", "ckpt_every=150", "parallel=ddp"]
    return train(load_config(None, defaults + overrides))


if __name__ == "__main__":
    sys.exit(main())
