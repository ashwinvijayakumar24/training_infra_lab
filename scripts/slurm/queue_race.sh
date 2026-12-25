#!/bin/bash
# Queue race: submit the same short 4-GPU smoke job to every GPU type and see which
# starts first. Answers "which GPU type can this project actually get in fours?"
#
#   scripts/slurm/queue_race.sh [NGPUS=4] [TIME=00:30:00]
#   scripts/slurm/queue_race.sh report        # wait times of the race jobs so far
#
# RACE_TYPES picks the GPU types (default: h200 l40s h100; A100 nodes have 2 GPUs each, so
# they cannot host a 4-GPU single-node job: docs/FINDINGS.md F0.8).
#
# Each job runs a 2-minute DDP smoke run on synthetic data and records the node's GPUs.
# Job IDs go to results/m0/queue_race/jobs.txt. Cancel the losers by hand, by ID, once
# enough have started: `scancel ID`. Never `scancel -u $USER`.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$HERE/site.env"
DIR="$TIL_REPO/results/m0/queue_race"
mkdir -p "$DIR"

if [ "${1:-}" = report ]; then
  # Submit, Start and the wait between them, straight from Slurm's accounting.
  while read -r gpu job; do
    sacct -j "$job" -X -n -P -o JobID,State,Submit,Start,Elapsed,NodeList | sed "s/^/$gpu|/"
  done < "$DIR/jobs.txt"
  exit 0
fi

N=${1:-4}; TIME=${2:-00:30:00}
for gpu in ${RACE_TYPES:-h200 l40s h100}; do
  job=$(TIL_JOB_NAME="til-race-$gpu" TIL_RESUBMIT=0 bash "$HERE/submit.sh" "$gpu" "$N" "$TIME" \
        til.bench.smoke "out=results/m0/queue_race/$gpu") || { echo "$gpu: submit failed"; continue; }
  echo "$gpu $job" | tee -a "$DIR/jobs.txt"
done
