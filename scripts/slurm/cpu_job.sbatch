#!/bin/bash
# Run a command on a CPU node (data preparation, the CPU test suite). Submit with:
#   source scripts/slurm/site.env
#   sbatch --account=$TIL_ACCOUNT --qos=embers --export=ALL,TIL_REPO=$TIL_REPO,TIL_PY=$TIL_PY \
#       scripts/slurm/cpu_job.sbatch scripts/prepare_data.py --out data/tinystories --raw data/raw
#SBATCH --job-name=til-cpu
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${TIL_REPO:?}" "${TIL_PY:?}"
cd "$TIL_REPO"
export PYTHONPATH="$TIL_REPO" PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is), code $(git rev-parse HEAD)"
"$TIL_PY" "$@"
echo JOB_DONE
