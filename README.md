# Training infrastructure lab

A GPT trained from scratch, built to learn distributed training infrastructure by
measuring it. The trainer runs on one GPU, on several with data-parallel training
(PyTorch DDP), and on several with sharded training (FSDP2). It is then killed on
purpose, in several ways, to see what a failure costs.

Every experiment had a prediction written before the run
([docs/PREDICTIONS.md](docs/PREDICTIONS.md)). Every result, including failed runs and
my own mistakes, is in the append-only log [docs/FINDINGS.md](docs/FINDINGS.md), under
the finding numbers (F1.1, F2.7 and so on) quoted below. Raw files for every run are
in `results/`.

All runs used NVIDIA H200 GPUs on a shared Slurm cluster, PyTorch 2.15, and the
TinyStories dataset. Sequences are 1,024 tokens. "124M", "355M" and so on are the
models' parameter counts.

## The six questions, answered

### 1. How do you time GPU code correctly?

A call to the GPU returns as soon as the work is queued, not when it is done. A plain
wall clock therefore measures queueing, and the real time lands on whichever line first
needs a result back (F1.1, `results/m1/h200/timing_*`).

| Section | Plain wall clock | Waiting for the GPU at each edge |
|---|---|---|
| Forward | 2.4 ms | 26.4 ms |
| Backward | 4.0 ms | 39.3 ms |
| Reading the loss value | 58.3 ms | 0.04 ms |

Read naively, the left column says "reading the loss is 85% of the step", which is
false. Two methods are correct and agree to 0.3 ms: wait for the GPU at each section
edge (costs 1.5% of throughput), or place timing markers in the GPU's own queue.

Three more lessons came from getting it wrong first:

- **Check the hardware before trusting a number.** One GPU on one node was thermally
  throttled and ran 22% slower. It made 4-GPU scaling look like 65% when it was 92%
  (F2.4, F2.7). Every run now records each GPU's temperature, clock and throttle
  reason.
- **Two identical GPU runs do not agree** bit for bit with default settings (F1.9), so
  "the resumed run matches" needs a fully repeatable model, which costs 25% of
  throughput (F1.12).
- **Warm-up matters outside the GPU too.** Data loading was slow for the first minutes
  of a job because the file cache was cold (F1.2, F1.10).

### 2. Why does data-parallel training match one large batch, and when does it not?

The loss is a mean over sequences, so its gradient is the mean of the per-sequence
gradients. A mean of 64 equals the mean of four means of 16, if the four groups are the
same size. DDP computes each group's mean gradient on its own GPU and averages them.

Measured element by element against one GPU holding all 64 sequences (F2.1,
`results/m2/h200`): the 4-GPU gradient differs by 1.0e-5 relative for the 124M model.
Splitting the batch into four pieces on a single GPU, with no DDP at all, gives the
same 1.0e-5. The difference is floating-point summation order, not communication.

It stops matching when the "equal groups" condition is broken (F2.2). Each of these
gave an error of about 5%, roughly 5,000 times larger, with no warning:

| Break | Why |
|---|---|
| Unequal batch sizes per GPU | Each GPU's mean gets equal weight, so sequences on small GPUs count for more |
| Different numbers of counted tokens per GPU | The same, per token; typical with padding |
| Dropout | Each GPU draws its own random mask (not a bug, but not the same sample) |

### 3. Strong scaling against weak scaling

Weak scaling keeps the batch per GPU fixed, so N GPUs do N times the work per step.
Strong scaling keeps the total batch fixed, so each GPU gets 1/N of it. Efficiency is
tokens per second on N GPUs divided by N times the 1-GPU figure. On a node with four
healthy GPUs (F2.7, F2.11; `results/m2/h200c`, `results/m2/h200d`):

| Efficiency at 4 GPUs | Weak | Strong |
|---|---|---|
| 30M model | 95% | not run |
| 124M model | 92% | 84% |
| 355M model | 88% | 76% |

- **Efficiency is set by gradient-exchange time divided by step time.** The exchange
  costs 4.1 ms of an 84 ms step for 124M (5%) and 9.5 ms of a 94 ms step for 355M
  (10%), measured by running the same 4-GPU job with the exchange switched off (F2.8).
- **Strong scaling is lower because the work per GPU shrinks.** A GPU given a quarter
  of the batch does not finish in a quarter of the time, and the exchange is a larger
  share of the shorter step (F2.9).
- I predicted the small model would scale worst and the large one best. Both were
  wrong, for the reason in the first bullet (F2.10, F2.12).

### 4. What does FSDP shard, and what does the saving cost?

FSDP2 cuts the weights, the gradients and the optimizer's running averages into N
parts, one per GPU. It does not shard activations. Before a block runs, its weights
are gathered whole from all GPUs, used, and released. Between steps (F3.2,
`results/m3/h200`):

| | Bytes per parameter held on each GPU |
|---|---|
| One GPU | 16 (4 weight + 4 gradient + 8 AdamW averages) |
| DDP, default | 20 (plus a gradient-sized communication buffer) |
| DDP, `gradient_as_bucket_view=True` | 16 |
| FSDP2, N GPUs | 16 / N |

- **Saving:** for GPT-2 XL (1.56 billion parameters) on 4 GPUs, peak memory per GPU
  fell by 19.80 GB. The formula that fits to 0.01 GB is 16P - 12P/N minus the
  weights that are whole at the peak (F3.3). My predicted formula was wrong.
- **The saving does not depend on batch size** (F3.4). FSDP2 helps when the model is
  too large for the GPU, not when the batch is.
- **Cost:** on two cool GPUs FSDP2 was 3 to 8% slower than DDP at 8 sequences per GPU
  and 11 to 34% slower at 4, because its extra gathers are a fixed cost per step
  (F3.7).
- **Checkpoints** are the same size either way, 9.3 GB for 774M parameters. FSDP2
  writes one file per rank (F3.8).

### 5. What must a checkpoint contain for an exact resume?

Weights, optimizer state, the learning-rate schedule's position, the step counter, the
random-number state of every rank, and the configuration. The data position needs no
saving here because each batch is chosen from (seed, step). With all of that, a run
killed at step 150 and resumed from step 100 matched an uninterrupted run to the last
bit on all 200 steps, on one GPU (F1.12) and on two with DDP and with FSDP2 (F4.5).

Two more things make a checkpoint trustworthy (`results/m4/h200`):

- **Atomic writes.** Files go into a temporary directory that is renamed at the end. A
  process killed at any of five points inside the write left the previous checkpoint
  as the newest valid one (F4.3).
- **Checksums.** One flipped bit in a 181 MB shard file was caught, and the loader
  fell back to the previous checkpoint. PyTorch's distributed checkpoint format has no
  checksum of its own (F4.4).

A checkpoint saved on 4 GPUs also resumed on 2. The first step after it agreed with
the 4-GPU run to 2.7e-8 (F5.1, `results/m5/h200`).

### 6. Why does one dead process end the whole job?

The gradient exchange is a collective operation: it returns only when every process
has contributed. A dead process never does, and the survivors are not told. They wait
inside a C library call, where they cannot even handle a polite stop signal (F4.1).

| Launcher | What happened after one of two processes was killed |
|---|---|
| `srun`, cluster default | The survivor hung, holding its GPU, until a 119 s limit I had set |
| `srun --kill-on-bad-exit=1` | Slurm killed the survivor after 30.7 s |
| `torchrun` | Killed the survivor after 31.1 s |

So the job has to die, because the alternative is a job that never ends. Recovery is
a restart from a checkpoint. A crash cost 39 to 49 s plus the steps since the last
checkpoint. A planned stop, where the processes agree on a stop step through a flag
carried in an all-reduce they already do, cost 9 to 10 s and no steps (F4.2, F4.6).

End to end on the real preemptible queue: a job received the warning signal, stopped
both processes at step 2,547, resubmitted itself, resumed on a different node 48
minutes later with no steps lost, and finished all 12,000 steps (F4.8,
`results/m4/preempt`).

## Stretch results

- **`torch.compile`** gave 1.88 times the throughput (390,000 against 207,000 tokens
  per second for the 124M model) and 38% lower peak memory, for about 33 s of
  compilation, repaid after about 900 steps (F5.2).
- **Two nodes** (F5.8, `results/m5/nodes5`). Training across two nodes works, and the
  network between them decides the speed. For the 124M model on 2 GPUs:

  | Link between the two GPUs | Step | Tokens per second |
  |---|---|---|
  | NVLink, same node | 83 ms | 396,888 |
  | InfiniBand, two nodes | 152 to 200 ms | 164,000 to 215,000 |
  | TCP sockets over 1-gigabit Ethernet, two nodes | 4,127 ms | 7,940 |

  Over Ethernet, 99% of each step was the gradient exchange. The InfiniBand rows
  include a thermally throttled GPU on one node, so they bracket the cost and do not
  measure it; my estimate is about 50 ms per exchange against 5 ms over NVLink.

## What went wrong

The findings log records every mishap. The ones that taught the most:

- Two scaling jobs produced plausible, wrong numbers because of one throttled GPU, and
  the wrong numbers agreed with a wrong prediction (F2.3, F2.4, F2.10).
- The first resume test "failed" because GPU arithmetic is not repeatable by default,
  not because the checkpoint lost anything (F1.6, F1.9).
- Running across two nodes took five submissions: an unreachable network interface, a
  wrong GPU assignment, an uneven process placement, a wrong meeting address (twice),
  and mismatched network cards (F5.4 to F5.8). None could be reproduced on one node.

## Layout

| Path | Contents |
|---|---|
| `til/` | The trainer: model, data, checkpointing, distributed setup, timing |
| `til/bench/` | Benchmark and drill runners, and the report scripts |
| `configs/` | One YAML file per experiment; `configs/sessions/` holds the job plans |
| `scripts/` | Data preparation, local multi-process launcher, Slurm job scripts |
| `tests/` | CPU tests, including 2-process data-parallel runs and kill drills |
| `results/` | One directory per run: config, environment, raw trace, summary |
| `docs/` | Design, decisions, predictions, findings |

## Quick start (CPU, no downloads)

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python scripts/prepare_data.py --out data/toy --synthetic 200000 --vocab 512
.venv/bin/python scripts/launch_local.py -n 2 -- -m til.train --config configs/toy.yaml
.venv/bin/python -m pytest -q
```
