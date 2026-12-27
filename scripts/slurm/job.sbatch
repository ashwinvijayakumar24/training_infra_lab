#!/bin/bash
# Run one Python module as N ranks (one per GPU) on a cluster GPU node.
#
# Submit through scripts/slurm/submit.sh, which adds the account, the preemptible QOS and the
# resources:
#   scripts/slurm/submit.sh h100 4 02:00:00 til.train --config configs/x.yaml out=results/m2/x
#
# Adapted from rl-post-training-systems/scripts/slurm/job.sbatch. What changed for
# several ranks (docs/DECISIONS.md D3):
#   - The ranks are started by `srun`, one task per rank, not by `python &`. Slurm sets
#     SLURM_PROCID / SLURM_NTASKS in each task; til/dist.py reads them.
#   - `--kill-on-bad-exit=1`: if one rank dies, Slurm kills the others. Without it the
#     survivors wait forever in a collective for the dead rank (drill 1).
#   - Stop signals are forwarded to the srun process, which passes them to every rank.
#
# Surviving preemption and the time limit by SELF-RESUBMISSION (the queue cancels a
# preempted job; it never requeues it):
#   - Preemption: SIGTERM, then up to an hour before SIGKILL.
#   - Time limit: only 30 s between SIGTERM and SIGKILL, so submit.sh asks for an early
#     warning with --signal=B:USR1@<lead>. "B:" sends it to this batch shell only.
# On either signal this script (1) submits a continuation job with the same arguments and
# resources, held until this job ends, and (2) forwards the signal to the ranks, which
# agree on a stop step, checkpoint, and exit with code 75. The continuation resumes.
# It is skipped, and a pending continuation is cancelled, when <out>/DONE or
# <out>/NO_RESUBMIT exists, when the ranks exit with 0 or with a real error, or when
# TIL_RESTART has reached TIL_MAX_RESTARTS. To stop a run for good:
#   touch <out>/NO_RESUBMIT, then scancel.
#
# Environment (set by submit.sh from scripts/slurm/site.env):
#   TIL_REPO  the checkout to run from        TIL_PY    the Python interpreter
#   TIL_SBATCH_ARGS  the exact resource flags, reused by continuations
#   TIL_RESUBMIT=1|0 (default 1 when the run directory is known: out=... or TIL_OUT)
#   TIL_LAUNCH=direct  run the module in the batch shell instead of under srun; for
#                      til.bench.session, which starts one srun step per benchmark point
#SBATCH --job-name=til
#SBATCH --nodes=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
MODULE=${1:?usage: job.sbatch MODULE [args]}
shift
ARGS=("$@")
: "${TIL_REPO:?set by submit.sh}" "${TIL_PY:?set by submit.sh}"
NRANKS=${SLURM_NTASKS:-1}

export PYTHONPATH="$TIL_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
[ -n "${TIL_MODULES:-}" ] && module load $TIL_MODULES

cd "$TIL_REPO"
RESTART=${TIL_RESTART:-0}
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is) qos=${SLURM_JOB_QOS:-} ranks=$NRANKS restart=$RESTART prev=${TIL_PREV_JOB:-}"
echo "git sha: $(git rev-parse HEAD) dirty: $(git status --porcelain --untracked-files=no | wc -l)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv || true

EXIT_REQUEUE=75
MAX_RESTARTS=${TIL_MAX_RESTARTS:-20}
OUT=${TIL_OUT:-}
for a in ${ARGS[@]+"${ARGS[@]}"}; do
  case "$a" in out=*) OUT=${a#out=} ;; esac
done
RESUBMIT=${TIL_RESUBMIT:-1}
[ -n "$OUT" ] || RESUBMIT=0
NEXT_JOB=""
GOT_SIGNAL=""
PID=""

to_seconds() {  # Slurm time limit ([D-]HH:MM:SS, MM:SS or MM) -> seconds
  local t=$1 d=0 h=0 m=0 sec=0 a b c
  case "$t" in ""|UNLIMITED|INVALID|N/A) return ;; esac
  case "$t" in *-*) d=${t%%-*}; t=${t#*-} ;; esac
  IFS=: read -r a b c <<< "$t"
  if [ -n "${c:-}" ]; then h=$a; m=$b; sec=$c; elif [ -n "${b:-}" ]; then m=$a; sec=$b; else m=$a; fi
  echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$sec ))
}

continuation_signal() {
  # The warning lead is capped at a quarter of the time limit: a 900 s lead on a
  # 15-minute job would warn the moment it starts.
  local sig=${TIL_SIGNAL_SPEC:-B:USR1@600} lead limit
  lead=${sig##*@}
  limit=$(to_seconds "$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null || true)")
  if [ -n "$limit" ] && [ "$lead" -gt $((limit / 4)) ]; then lead=$((limit / 4)); fi
  echo "${sig%@*}@$lead"
}

submit_continuation() {  # $1: why
  local why=$1 next
  [ "$RESUBMIT" = 1 ] && [ -z "$NEXT_JOB" ] || return 0
  if [ -e "$OUT/DONE" ] || [ -e "$OUT/NO_RESUBMIT" ]; then
    echo "[job] not resubmitting: $OUT has DONE or NO_RESUBMIT"; return 0
  fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then
    echo "[job] not resubmitting: restart $RESTART reached TIL_MAX_RESTARTS=$MAX_RESTARTS"; return 0
  fi
  if [ -z "${TIL_SBATCH_ARGS:-}" ]; then
    echo "[job] not resubmitting: TIL_SBATCH_ARGS is not set (submit with submit.sh)"; return 0
  fi
  # A clean environment for sbatch: this job's SLURM_* variables must not leak into the
  # new job. TIL_* variables are carried by --export=ALL.
  # shellcheck disable=SC2046,SC2086
  next=$(env $(env | grep -o '^SLURM_[A-Za-z0-9_]*' | grep -v '^SLURM_CONF$' | sed 's/^/-u /') \
         TIL_RESTART=$((RESTART + 1)) TIL_PREV_JOB="$SLURM_JOB_ID" \
         sbatch --parsable $TIL_SBATCH_ARGS --signal="$(continuation_signal)" \
         --dependency="afterany:$SLURM_JOB_ID" --export=ALL \
         "$TIL_REPO/scripts/slurm/job.sbatch" "$MODULE" ${ARGS[@]+"${ARGS[@]}"} 2>&1) || {
    echo "[job] resubmission FAILED: $next"; return 0; }
  NEXT_JOB=${next%%;*}
  mkdir -p "$OUT"
  printf '{"time_unix": %s, "job_id": "%s", "next_job_id": "%s", "reason": "%s", "restart": %s}\n' \
    "$(date +%s)" "$SLURM_JOB_ID" "$NEXT_JOB" "$why" "$((RESTART + 1))" >> "$OUT/resubmits.jsonl"
  echo "[job] submitted continuation $NEXT_JOB (restart $((RESTART + 1)))"
}

on_signal() {  # $1: USR1 (time-limit warning) or TERM (preemption, time limit, scancel)
  echo "[job] SIG$1 at $(date -Is)"
  GOT_SIGNAL=${GOT_SIGNAL:-$1}
  submit_continuation "SIG$1"
  # srun passes the signal on to every task of its step. The ranks tolerate receiving
  # it twice (Slurm may also deliver SIGTERM to the step directly).
  [ -n "$PID" ] && kill -"$1" "$PID" 2>/dev/null || true
}
trap 'on_signal USR1' USR1
trap 'on_signal TERM' TERM

# In the background, so the traps can run while the ranks work (bash defers a trap until
# a foreground child exits).
if [ "${TIL_LAUNCH:-srun}" = direct ]; then
  # The module starts its own srun steps (til.bench.session) and forwards signals to them.
  "$TIL_PY" -m "$MODULE" ${ARGS[@]+"${ARGS[@]}"} &
else
  # No --gpus-per-task: every rank must see all of the job's GPUs and pick its own by
  # local rank (til/dist.py). Giving each task one private GPU broke NCCL (FINDINGS F0.16).
  srun --ntasks="$NRANKS" --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
       --kill-on-bad-exit="${TIL_KILL_ON_BAD_EXIT:-1}" --label \
       "$TIL_PY" -m "$MODULE" ${ARGS[@]+"${ARGS[@]}"} &
fi
PID=$!
while true; do
  set +e
  wait "$PID"
  RC=$?
  set -e
  kill -0 "$PID" 2>/dev/null || break  # still alive: wait was interrupted by a trap
done
echo "[job] $MODULE exited with $RC at $(date -Is)"

# Preemption can break the ranks before this shell gets any signal (the job's private
# /tmp is removed first). If Slurm no longer says RUNNING, treat the failure as teardown.
if [ "$RC" -ne 0 ] && [ "$RC" -ne "$EXIT_REQUEUE" ] && [ "$RC" -ne 3 ] && [ -z "$GOT_SIGNAL" ]; then
  sleep 5
  ST=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -oE "JobState=[A-Z_]+" | head -1 | cut -d= -f2)
  echo "[job] after exit $RC: job state ${ST:-unknown}"
  if [ -n "$GOT_SIGNAL" ] || { [ -n "$ST" ] && [ "$ST" != RUNNING ]; }; then
    GOT_SIGNAL=${GOT_SIGNAL:-PREEMPTED}
    RC=$EXIT_REQUEUE
  fi
fi

if [ "$RC" -eq "$EXIT_REQUEUE" ] || { [ -n "$GOT_SIGNAL" ] && [ "$RC" -gt 128 ]; }; then
  submit_continuation "exit $RC"  # no-op if already submitted in the trap
  if [ -n "$NEXT_JOB" ]; then
    echo "[job] handed off to job $NEXT_JOB"
    exit 0
  fi
  exit "$RC"
fi
if [ -n "$NEXT_JOB" ]; then  # finished, refused by the guard, or a real error
  echo "[job] cancelling continuation $NEXT_JOB (exit $RC)"
  scancel "$NEXT_JOB" || true
fi
[ "$RC" -eq 0 ] && echo JOB_DONE
exit "$RC"
