# Training a GPT on one to four GPUs and two nodes: what was built and what it showed

This is the write-up of a project built to learn training infrastructure by
measuring it. It trains a GPT from scratch and asks six questions, one or two
per stage:

1. **Timing (Stage 1).** How do you time GPU code correctly, and where does a
   training step's time go?
2. **Data-parallel training (Stage 2).** Why does training on several GPUs match
   one large batch, and when does it not?
3. **Scaling (Stage 2).** What is the difference between strong and weak
   scaling, and what decides the efficiency of each?
4. **Sharded training (Stage 3).** What does FSDP shard, what does it leave
   whole, and what does the memory saving cost?
5. **Checkpoints (Stages 1 and 4).** What must a checkpoint contain for an exact
   resume?
6. **Failure (Stage 4).** Why does one dead process end the whole job?

Stage 5 is stretch work: resuming on a different number of GPUs,
`torch.compile`, and training across two nodes.

Each section below states the result first, then the evidence, then its limits.
Before each stage I wrote predictions in [PREDICTIONS.md](PREDICTIONS.md) and did
not edit them afterwards. Every number here comes from
[FINDINGS.md](FINDINGS.md), an append-only log that names the Slurm job, the
node and the result files, and is cited by finding number (F1.1, F2.7 and so on).

---

## Read this first: what the numbers are and are not

* **Hardware.** A shared Slurm GPU cluster. Nodes have 8 NVIDIA H200 GPUs (144
  GB each) joined by NVLink, with InfiniBand and 1-gigabit Ethernet between
  nodes. PyTorch 2.15.
* **Queue.** Every run used a free queue that can preempt a job. Waits ran from
  38 seconds to 26 hours.
* **Repeats.** Most configurations ran once. The final scaling runs are medians
  over every pair and triple of GPUs on the node and agreed within 2%, so
  differences smaller than that are not findings.
* **Models.** GPT-2 shapes: 30M, 124M, 355M, 774M and 1.56B parameters. Only the
  30M model was trained to a useful loss (validation 1.265 after 20,000 steps).
  The others ran for 150 to 400 steps to measure speed and memory.
* **Data.** TinyStories, GPT-2 tokenizer, sequences of 1,024 tokens. Mixed
  precision (bfloat16) unless a section says 32-bit.
* **Terms.** A *rank* is one training process; a 4-GPU job has ranks 0 to 3. A
  *collective* is an operation every rank takes part in. An *all-reduce*
  combines one tensor from every rank and gives every rank the result.
  *Efficiency* is tokens per second on N GPUs divided by N times the 1-GPU
  figure.

---

## Stage 1: a single-GPU trainer, and how to time it

### Timing: a plain timer measures the wrong thing

**Result.** Timed with an ordinary wall clock, the forward and backward passes
of a 124M model appear to take 6.4 ms between them, and the line that reads the
loss value appears to take 58.3 ms. Timed correctly, the forward pass is 26.4
ms, the backward pass 39.3 ms, and reading the loss 0.04 ms (F1.1).

**Cause.** A call to the GPU returns when the work is queued, not when it is
done. The timer measures queueing, and the wait lands on the first line that
needs a result back from the GPU.

Two methods are correct and agree within 0.3 ms per section:

| Method | How | Cost |
|---|---|---|
| Synchronise | Wait for the GPU at the edge of each section | 1.5% of throughput |
| GPU events | Put timing markers into the GPU's own queue | None measured |

The event method also separates GPU time from CPU time. The optimizer step is
1.2 ms of wall time but 0.35 ms of GPU time; the rest is Python.

### Data loading: one worker was enough

Loading prepared token files took 0.6 ms of a 68 ms step (F1.3). Tokenising raw
text inside the training process took 42.6 ms per step, 39% of it. One worker
process removed that entirely, and more workers changed nothing (F1.4). The
reason is a rate comparison: one worker produces 769,000 tokens per second and
the GPU consumes 485,000, so the GPU is the limit from one worker up. I had
predicted throughput would climb with workers before flattening.

One mishap belongs here. Data loading was slow for the first minutes of the
first job, and I first suspected the loader. It was the file cache: the files
had not been read on that node before (F1.2, F1.10). Every job now reads the
data files once before the first run.

### Exact resume: the test was wrong before the checkpoint was

**Result.** A run killed at step 150 and resumed from the step-100 checkpoint
matches an uninterrupted run to the last bit on all 200 steps (F1.12).

**How it got there.** The first attempt failed: the two runs differed from step
9, long before the kill (F1.6). Two identical runs that were never interrupted
also differed, from step 3 (F1.9). GPU routines that add many values in parallel
do not fix the order of the additions, and floating-point addition depends on
order. Asking PyTorch for deterministic algorithms did not help, because the
fused attention routine has no deterministic version and my setting let it warn
and carry on. The fix was a second attention path written out with matrix
multiply and softmax, used only when repeatability is requested.

| | Default | Repeatable |
|---|---|---|
| Step time | 69.6 ms | 92.2 ms |
| Tokens per second | 470,707 | 355,251 |

So exact resume is a property of the checkpoint *and* the arithmetic. With
default settings nothing about a checkpoint can make two GPU runs agree.

What the checkpoint holds: weights, optimizer state, the step counter (the
learning rate is a function of it), one random-number state per rank, and the
configuration. It holds no data position, because each batch is computed from
the seed and the step number.

---

## Stage 2: data-parallel training on 1, 2 and 4 GPUs

### Why the gradients match, and three ways they stop matching

**Result.** With DDP on 4 GPUs holding 16 sequences each, the gradient differs
from that of one GPU holding all 64 by a relative error of 1.0e-5 for the 124M
model in 32-bit floats (F2.1).

**Cause.** The loss is a mean over sequences, so its gradient is the mean of
per-sequence gradients. A mean of 64 is the mean of four means of 16, provided
the four groups are the same size. DDP computes each group's mean on its own GPU
and averages them with an all-reduce inside the backward pass.

The most useful comparison used no DDP at all. Splitting the batch into four
pieces on one GPU gave the same 1.0e-5. The difference is the order of
floating-point additions, not communication. In bfloat16 the error is 2e-3 to
5e-3, because every intermediate value keeps about three digits.

Breaking the "equal groups" condition breaks the match (F2.2):

| Break | Relative error | Why |
|---|---|---|
| Batch sizes of 40, 8, 8, 8 | 5.3e-2 | Each rank's mean gets equal weight, so sequences on the small ranks count for more |
| Different numbers of counted tokens per rank | 5.9e-2 | The same, per token; this is what padding does |
| Dropout 0.1 | 5.4e-2 | Each rank draws its own random mask |

All three are about 5%, some 5,000 times the normal difference, and point
almost the same way as the true gradient. Training would still work and nothing
would announce the error. The dropout case is not a bug; the gradient is still
an unbiased estimate, only a different sample.

### Scaling: one rule explains every number

**Result**, on a node with four healthy GPUs (F2.7, F2.11):

| Model | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
|---|---|---|---|---|
| 30M, weak (64 sequences per GPU) | 482,490 | 97% | 96% | 95% |
| 124M, weak (16 per GPU) | 211,193 | 94% | 93% | 92% |
| 124M, strong (48 in total) | 223,568 | 92% | 88% | 84% |
| 355M, weak (8 per GPU) | 99,173 | 90% | 88% | 88% |
| 355M, strong (24 in total) | 107,535 | 88% | 82% | 76% |

The first column is tokens per second. *Weak* scaling keeps the batch per GPU
fixed, so N GPUs do N times the work per step. *Strong* scaling keeps the total
fixed, so each GPU gets 1/N of it.

**Cause.** Efficiency is set by the time to exchange gradients divided by the
time of a step. I measured the exchange by running the same 4-GPU job with it
switched off (F2.8):

| Model | Step on 1 GPU | 4 GPUs, exchange off | 4 GPUs, DDP | Exchange |
|---|---|---|---|---|
| 124M | 77.4 ms | 79.9 ms | 84.0 ms | 4.1 ms, 5% |
| 355M | 82.6 ms | 84.1 ms | 93.6 ms | 9.5 ms, 10% |

The 355M model's gradients are 1.42 GB against 0.50 GB, and its step at 8
sequences is no longer than the 124M model's at 16, so the exchange is a larger
share. Strong scaling is lower for a related reason: a GPU given a quarter of
the batch does not finish in a quarter of the time, so the fixed exchange is a
larger share of a shorter step (F2.9).

I predicted the 30M model would be below 70% and the 355M model would scale
best. Both were wrong. I had reasoned only about step length and not about
gradient size.

### The throttled GPU

The first two scaling jobs gave 65 to 67% for the 124M model and 50 to 69% for
the 30M model, which appeared to confirm the prediction for the small model.
Per-rank timing showed one rank's forward pass taking far longer than the
others', and the other ranks' backward passes absorbing the wait. That GPU was
at 87 °C with its clock at 1,350 MHz against 1,980, and the driver reported a
thermal slowdown. Alone, it ran 22% slower than its neighbours (F2.4).

A synchronous group runs at the speed of its slowest member, so one throttled
GPU cost all four. The fix was not in the code. It was a third job on a node
where all four GPUs were healthy, with every run recording each GPU's
temperature, clock, power and throttle reason, and a report that marks any run
with a throttled GPU as not clean.

**Limits.** One node, one GPU type, NVLink between GPUs. The exchange cost
would differ on hardware without it.

---

## Stage 3: sharded training with FSDP2

### What is sharded

**Result.** Between steps, each GPU holds exactly this many bytes per model
parameter (F3.2):

| | Bytes per parameter | 1.56B model |
|---|---|---|
| One GPU | 16 | 24.92 GB |
| DDP, default | 20 | 31.15 GB |
| DDP, `gradient_as_bucket_view=True` | 16 | 24.92 GB |
| FSDP2, 2 GPUs | 8 | 12.46 GB |
| FSDP2, 4 GPUs | 4 | 6.23 GB |

16 is 4 for the weight, 4 for the gradient and 8 for AdamW's two running
averages. DDP by default keeps a second copy of the gradients in its
communication buffers. FSDP2 cuts all four into N parts and keeps nothing whole
between steps. Before a block of the model runs, its weights are gathered whole
from every GPU, used, and released.

### What the saving is, and where my formula was wrong

**Result.** For the 1.56B model on 4 GPUs, peak memory per GPU fell by 19.80 GB.
I had predicted 17.67 GB, and all four predictions were low by 12 to 36% (F3.3).

**Cause.** I assumed the peak includes gradients. It does not: the peak is at
the start of the backward pass, when every activation is still held and no
gradient exists yet. At that moment FSDP2 holds 12 bytes per parameter over N,
while DDP holds 16, because its gradient-sized buffers are permanent. The
corrected formula,

    saving at the peak = 16P - 12P/N - (weights that are whole at that moment)

fits all four measurements to 0.01 GB. It was fitted after seeing the data, so
it is an explanation and not a passed prediction.

**The saving does not depend on batch size** (F3.4): 7.40 GB at 4 sequences per
GPU and 7.40 GB at 8. Activations grow with the batch and FSDP2 does not shard
them. It helps when the model is too large for the GPU, not when the batch is.

### What it costs

On two cool GPUs (F3.7), in tokens per second:

| Model, sequences per GPU | DDP | FSDP2 | FSDP2 / DDP |
|---|---|---|---|
| 774M, 8 | 95,236 | 87,794 | 0.92 |
| 1.56B, 8 | 53,728 | 51,867 | 0.97 |
| 774M, 4 | 80,240 | 53,119 | 0.66 |
| 1.56B, 4 | 44,779 | 39,940 | 0.89 |

FSDP2's extra work per step is fixed: gather every block's weights twice and
scatter every gradient once. It is a larger share of a shorter step.

Checkpoints are the same size either way, 9.3 GB for 774M parameters. FSDP2
writes one file per rank in parallel and was only 8% faster, so the shared file
system set the speed (F3.8).

**Limits.** The 4-GPU speeds came from a node with a hot GPU and are not quoted.
Each speed is one run; the 0.66 in particular needs a repeat.

---

## Stage 4: failure drills

### One dead process

**Result.** With one of two ranks killed (F4.1):

| Launcher | What the survivor did | Time to end |
|---|---|---|
| `srun`, cluster default | Hung, holding its GPU | Never; stopped by my 119 s limit |
| `srun --kill-on-bad-exit=1` | Was killed by Slurm | 30.7 s |
| `torchrun` | Was killed by torchrun | 31.1 s |

**Cause.** The gradient all-reduce returns only when every rank has
contributed. The dead rank never will, and nothing tells the survivor. So the
job has to be killed as a whole; the alternative is a job that never ends.

The 31 seconds were a failed prediction ("within seconds"). Both launchers
first send a polite stop signal. A Python signal handler runs only between
Python instructions, and the survivor is blocked inside a C call, so it never
runs. The launchers wait 30 seconds and then kill outright.

### A planned stop

A stop signal sets a flag. Every step already ends with one small all-reduce
that carries the loss, and the flag travels with it. One step later every rank
knows, all stop at the same step, rank 0 writes one checkpoint, and every rank
exits with a code the job script reads as "resubmit me" (F4.2).

| | Downtime | Steps lost |
|---|---|---|
| Crash | 39 to 49 s | Everything since the last checkpoint |
| Planned stop | 9 to 10 s | 0 |

End to end on the real queue (F4.8): a 12,000-step job received the warning
signal, stopped both ranks at step 2,547 within 2 seconds, submitted its own
continuation, resumed 48 minutes later on a different node with no steps lost,
and finished. Nothing was done by hand.

### Checkpoints that can be trusted

* **Atomic.** Files are written into a temporary directory, which is renamed at
  the end. A process killed at each of five points inside the write left the
  previous checkpoint as the newest valid one, four times, and the new one once
  (after the rename). None was ever half-visible (F4.3).
* **Checked.** Every file has a SHA-256 in a manifest. One flipped bit in a 181
  MB shard file was caught on restart and the loader fell back to the previous
  checkpoint. PyTorch's distributed checkpoint format has no checksum of its
  own, so without the manifest the run would have loaded a damaged weight
  (F4.4).
* **Exact.** With the repeatable model, kill-and-resume on two GPUs is
  bit-identical for DDP and for FSDP2 (F4.5).

---

## Stage 5: stretch work

### Resuming on a different number of GPUs

A checkpoint written by 4 ranks with FSDP2 resumed on 2. The first step after
the resume agreed with the 4-GPU run to 2.7e-8, which is the rounding
difference between averaging four partial means and two. The difference then
grew about tenfold every 20 steps, the same amplification seen between any two
runs, reaching 5e-3 by step 200 (F5.1). The per-rank random-number states are
not reused when the rank count changes. That is harmless here only because
batches come from the seed and step, and dropout is off.

### `torch.compile`

1.88 times the tokens per second (390,000 against 207,000 for the 124M model)
and 38% less peak memory. Compiling took 33 seconds the first time and 4 once
cached, repaid after about 900 steps (F5.2). I had predicted 10 to 30%. The
model's step has many small operations, and merging them is where compilation
pays. I did not profile which operations, so that is an explanation and not a
measurement.

### Two nodes

**Result** (F5.8), 124M model, DDP:

| Run | Step | Tokens per second |
|---|---|---|
| 2 GPUs, one node, NVLink | 83 ms | 396,888 |
| 2 GPUs, one per node, InfiniBand | 152 and 200 ms | 215,318 and 164,266 |
| 2 GPUs, one per node, sockets over Ethernet | 4,127 ms | 7,940 |
| 4 GPUs, one node, NVLink | 84 ms | 780,212 |
| 4 GPUs, two per node, InfiniBand | 197 ms | 341,867 |

Over Ethernet, 4,095 ms of each 4,127 ms step was the gradient exchange: 498 MB
each way at about one gigabit per second. This is the scaling rule from Stage 2
with the exchange time multiplied by a thousand.

**Limits.** The InfiniBand rows are not clean. That job's first node was the
one with the throttled GPU from Stage 2, and it was in every two-node run. From
the throttled GPU's speed alone I estimate the exchange at about 50 ms over
InfiniBand against 5 ms over NVLink, but that is an estimate from two runs. The
Ethernet rows are clean, because with multi-second steps the GPU cooled.

**Getting there took five submissions.** Before ranks can exchange gradients,
five things must happen, and each failed at least once:

| Stage | Failure | Fix |
|---|---|---|
| NCCL opens control connections | It chose an InfiniBand address the other node could not reach (F5.4) | Name the interface that carries the node's own host address |
| Each rank is bound to a GPU | The library assumed GPU number equals rank number, which is false on a second node (F5.5) | Tell the process group its GPU |
| Ranks are placed on nodes | Slurm put three on one node and one on the other (F5.5) | Ask for tasks per node at submission |
| Every rank finds rank 0 | I guessed where Slurm runs rank 0, twice, and both guesses were wrong (F5.6, F5.7) | Rank 0 writes its host name to a shared file |
| NCCL pairs network cards | An InfiniBand card was paired with an Ethernet card (F5.7) | Offer NCCL only the InfiniBand cards |

None of these can happen on one node, which is why Stages 2 to 4 never showed
them.

---

## What the bugs taught

| Bug | How it showed up | Lesson |
|---|---|---|
| Wall-clock timing of GPU code | The loss read "took" 85% of the step | Time GPU work at a point where the GPU has finished |
| One thermally throttled GPU | Scaling of 65% that matched a wrong prediction | Record hardware state with every run; distrust data that agrees with you |
| Non-repeatable GPU arithmetic | A resume test that failed before the kill | Test the test: run the reference twice first |
| A setting that warned instead of failing | "Deterministic" runs that were not | A warning nobody reads is not a safeguard |
| Cold file cache | Slow data loading, on one node and then on a second | Warm every node a job will use |
| `--gpus-per-task=1` | NCCL failure 25 s into the first multi-GPU job | Every rank must see all the job's GPUs |
| Guessing where rank 0 runs | Ranks waiting 19 minutes at an address where nothing listened | Do not infer what you can be told |
| No time limit on a step | One hang used a whole allocation | Bound every step, and log where each rank is connecting |
| Self-resubmission after a hang | The job requeued itself to hang again | A restart should require progress since the last one |

---

## What is left

* **A clean InfiniBand measurement**, on two nodes with healthy GPUs.
* **A GPU health check before a job starts**, not only a record of it.
* **Repeats** of the FSDP2 speed comparison, and 4-GPU FSDP2 on a healthy node.
* **Scaling at larger batches per GPU** for the 355M model, to test the
  prediction that it would then scale better.
* **A restart cap** in the job script, so a hang cannot requeue forever.
* **Compiled DDP scaling** on a healthy node; the one run had a hot GPU.

---

## Reproducing

Each stage is one or more plans in `configs/sessions/`, run by
`til.bench.session` inside one Slurm job:

```bash
bash scripts/slurm/submit.sh h200 4 00:30:00 til.bench.session configs/sessions/m2c.yaml
python -m til.bench.m2c_report results/m2/h200c
```

The report scripts in `til/bench/` rebuild each `report.json` from the raw
traces. `python scripts/make_figures.py` redraws the README's figures. The CPU
tests (`pytest -q`) cover the trainer, 2-process DDP and FSDP2, the kill drills
and exact resume, and need no GPU.
