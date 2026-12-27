#!/bin/bash
# Submit job.sbatch with the right account, queue and resources.
#
#   scripts/slurm/submit.sh GPU_TYPE NGPUS TIME MODULE [args...]
#   scripts/slurm/submit.sh h100 4 02:00:00 til.train --config configs/x.yaml out=results/m2/x
#
# GPU_TYPE is h100, h200, a100 or l40s. One rank per GPU. Prints the job ID and appends a
# line to results/jobs.jsonl (job ID, submit time, request), which is how queue waits are
# measured later.
#
# Site settings come from scripts/slurm/site.env (not committed; see site.env.example).
# The QOS is fixed to the free one here and cannot be overridden: a paid QOS would spend
# a shared budget.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$HERE/site.env"
: "${TIL_ACCOUNT:?}" "${TIL_REPO:?}" "${TIL_PY:?}"
QOS=embers

GPU=${1:?GPU_TYPE}; N=${2:?NGPUS}; TIME=${3:?TIME}; shift 3
case "$GPU" in
  h100|h200|a100) CPUS=${TIL_CPUS:-8} ;;
  l40s) CPUS=${TIL_CPUS:-4} ;;  # the most this partition allows per GPU
  *) echo "unknown GPU type $GPU" >&2; exit 2 ;;
esac
MEM=$(( N * ${TIL_MEM_PER_GPU_G:-48} ))G
RES="--job-name=${TIL_JOB_NAME:-til} --account=$TIL_ACCOUNT --qos=$QOS --partition=gpu-$GPU --gres=gpu:$GPU:$N"
# Several nodes: NGPUS is per node (that is what --gres means); TIL_NTASKS is the total rank count.
RES="$RES --nodes=${TIL_NODES:-1} --ntasks=${TIL_NTASKS:-$N} --cpus-per-task=$CPUS --mem=$MEM --time=$TIME"
# Several nodes: fix the ranks per node. Without this Slurm gave 3 ranks' worth of CPUs to
# one node and 1 to the other, and no step could place 2 ranks on each (docs/FINDINGS.md F5.5).
if [ "${TIL_NODES:-1}" -gt 1 ]; then RES="$RES --ntasks-per-node=$(( ${TIL_NTASKS:-$N} / TIL_NODES ))"; fi
export TIL_SBATCH_ARGS="$RES" TIL_REPO TIL_PY TIL_MODULES="${TIL_MODULES:-}"

cd "$TIL_REPO"
mkdir -p logs results
# shellcheck disable=SC2086
JOB=$(sbatch --parsable $RES --signal="${TIL_SIGNAL_SPEC:-B:USR1@600}" --export=ALL ${TIL_EXTRA_SBATCH:-} \
      "$HERE/job.sbatch" "$@")
JOB=${JOB%%;*}
printf '{"job_id": "%s", "submit_unix": %s, "gpu": "%s", "ngpus": %s, "time": "%s", "args": "%s"}\n' \
  "$JOB" "$(date +%s)" "$GPU" "$N" "$TIME" "$*" >> results/jobs.jsonl
echo "$JOB"
