# Design

How the trainer is put together and why. Decisions with a rejected alternative are in
[DECISIONS.md](DECISIONS.md); this file describes the result.

## Vocabulary

- **Rank**: one training process. A 4-GPU job has ranks 0 to 3, one per GPU, all running
  the same script.
- **World size**: the number of ranks.
- **Collective**: an operation all ranks take part in. **All-reduce** combines one tensor
  from every rank (sum, max) and gives every rank the result. A **barrier** just waits
  until every rank has arrived.
- **DDP** (`DistributedDataParallel`): every rank holds a full copy of the model and
  computes gradients on its own slice of the batch; an all-reduce inside the backward
  pass averages the gradients, so every rank applies the same update.
- **FSDP2** (`fully_shard`): every rank holds only a 1/N slice of each parameter, its
  gradient and its optimizer state, and gathers the full parameter just before it is used.

## One step, in order

`til/train.py` is the only loop. For each optimizer step:

1. **Data.** `til/data.py` computes the global batch for this step from
   `(seed, step, micro-batch)` and takes this rank's slice. Nothing is remembered between
   steps.
2. **Forward and backward**, `accum` times. Gradients add up across micro-batches. With
   DDP the gradient all-reduce happens inside `backward()`.
3. **Update.** Clip the gradient norm, set the learning rate (a pure function of the step),
   AdamW step, clear gradients.
4. **Agree.** One all-reduce carries two numbers: this rank's loss (summed into the global
   mean) and whether this rank has been told to stop (summed into "did anyone?").
5. **Log, evaluate, checkpoint** when due. All ranks reach these at the same step.

## Checkpoints

`<out>/ckpt/step_00000500/` holds the model weights, the optimizer state, one RNG file per
rank, `state.json` and `MANIFEST.json`. `til/checkpoint.py` documents the write protocol.
In short: write into `step_00000500.tmp/`, fsync every file, write the manifest of
SHA-256 checksums last, rename the directory into place, fsync the parent. Two
checkpoints are kept. On start, the newest one whose files all match its manifest is
loaded; newer ones that fail are reported in `resumes.jsonl`.

## Stopping and resuming

A stop request (SIGTERM or SIGUSR1) sets a flag on whichever ranks receive it. Step 4
above turns that into a decision every rank sees at the same step. They checkpoint
together and exit with code 75. On the cluster, `scripts/slurm/job.sbatch` has by then
submitted a continuation job, which resumes from that checkpoint. A restart guard stops
a run that keeps resuming from the same step.

## Launching

| Where | Launcher | Rank and world size come from |
|---|---|---|
| Laptop, tests | `scripts/launch_local.py -n N` | `RANK`, `WORLD_SIZE` |
| Cluster | `srun --ntasks=N --gpus-per-task=1` in `job.sbatch` | `SLURM_PROCID`, `SLURM_NTASKS` |

Rank 0 listens on a port derived from the job ID; the others connect to it.

## What every run leaves behind

| File | Contents |
|---|---|
| `config.json` | Every knob, as resolved |
| `env.json` | PyTorch version, GPU, host, git commit, job ID, parameter counts |
| `trace.jsonl` | One line per logged step: loss, tokens per second, seconds per section |
| `eval.jsonl`, `ckpt.jsonl` | Validation losses; checkpoint write times |
| `resumes.jsonl` | One line per resume: step, lost steps, rejected checkpoints |
| `summary.json`, `DONE` | Written only when the run finishes |

## Testing without GPUs

The tests run the real trainer with a 137,000-parameter model on CPU. Two ranks
communicate over the `gloo` backend (plain TCP) in place of NCCL. Fault injection
(`til/fault.py`) kills a chosen rank at a chosen point with SIGKILL, or delivers a stop
signal to exactly one rank, so the failure drills are rehearsed before any GPU time is
spent.
