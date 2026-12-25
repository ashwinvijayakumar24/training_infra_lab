#!/bin/bash
# Build the project's Python environment on the cluster. Run on the login node, from the
# checkout, after creating scripts/slurm/site.env:
#
#   bash scripts/slurm/setup_env.sh 2>&1 | tee logs/setup_env.log
#
# Creates a fresh virtual environment at the directory of TIL_PY (never modifies an
# existing one: another job may be using it) and installs the pinned dependencies.
# TORCH_INDEX picks the CUDA build of PyTorch, e.g.
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/slurm/setup_env.sh
# Leave it unset to take the default wheel from PyPI. The GPU smoke job is the real test
# of whether the chosen build matches the node's driver.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$HERE/site.env"
ENV_DIR=$(dirname "$(dirname "$TIL_PY")")
if [ -e "$ENV_DIR" ]; then
  echo "$ENV_DIR already exists; refusing to modify it. Remove it by hand to rebuild." >&2
  exit 1
fi
BASE_PY=${BASE_PY:-python3.12}
command -v "$BASE_PY" >/dev/null || BASE_PY=python3
"$BASE_PY" --version
"$BASE_PY" -m venv "$ENV_DIR"
"$TIL_PY" -m pip install --upgrade pip
# pip's cache defaults to the home folder, which has a small quota
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$(dirname "$ENV_DIR")/.pip_cache}
"$TIL_PY" -m pip install "torch==2.15.0" ${TORCH_INDEX:+--index-url "$TORCH_INDEX"}
"$TIL_PY" -m pip install numpy pyyaml tiktoken pytest
"$TIL_PY" -m compileall -q "$ENV_DIR/lib" >/dev/null || true   # see docs/FINDINGS.md F0.4
"$TIL_PY" -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
"$TIL_PY" -m pip freeze > "$TIL_REPO/results/m0/pip_freeze.txt" 2>/dev/null || true
echo SETUP_DONE
