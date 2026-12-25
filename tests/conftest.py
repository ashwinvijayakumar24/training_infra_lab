from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def toy_data(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("toy")
    subprocess.run([sys.executable, str(REPO / "scripts/prepare_data.py"), "--out", str(out),
                    "--synthetic", "200000", "--vocab", "512"], check=True, capture_output=True)
    return out


@pytest.fixture
def run(toy_data):
    """run(out, n=1, env=None, **overrides) -> CompletedProcess of a toy training run."""

    def _run(out: Path, n: int = 1, env: dict | None = None, timeout: int = 120, launcher_args=(), **over):
        cfg = {"data_dir": toy_data, "out": out, "log_every": 1, "eval_every": 0, "ckpt_every_s": 0,
               "parallel": "ddp" if n > 1 else "none", **over}
        args = ["-m", "til.train", "--config", str(REPO / "configs/toy.yaml")] + [f"{k}={v}" for k, v in cfg.items()]
        if n > 1:
            cmd = [sys.executable, str(REPO / "scripts/launch_local.py"), "-n", str(n), "--timeout", str(timeout),
                   "--grace", "1", *launcher_args, "--"] + args
        else:
            cmd = [sys.executable] + args
        return subprocess.run(cmd, cwd=REPO, env={**os.environ, "OMP_NUM_THREADS": "1", **(env or {})}, capture_output=True,
                              text=True, timeout=timeout + 30, check=False)

    return _run


def losses(out: Path) -> dict[int, float]:
    return {r["step"]: r["loss"] for r in map(json.loads, (Path(out) / "trace.jsonl").read_text().splitlines())}
