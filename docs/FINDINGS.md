# Findings log

Append-only. Newest entries at the bottom. Each entry has a date, what was run, where the
raw files are, and what was learned. Failed runs, mistakes and dead ends are recorded here
too: a wrong turn that is written down is not repeated.

---

## 2026-12-25: research before any code

**F0.1 The live cluster could not be checked.** The campus VPN was down, so queue waits,
GPUs per node and the GPU driver version are unknown. The first GPU job is a queue race
that measures them (prediction P0.1).

**F0.2 torchrun does not pass USR1 to the ranks.** Read from PyTorch's source
(`torch/distributed/elastic/multiprocessing/api.py`, main branch, 2026-12-25): torchrun
installs handlers only for SIGTERM, SIGINT, SIGHUP and SIGQUIT. The ranks run in their own
sessions (`start_new_session=True`), so a USR1 sent to torchrun kills torchrun and never
reaches them. For the signals it does handle, it forwards the same signal and then kills
any rank still alive after 30 s. Decision D3 follows from this.

**F0.3 The 2.16 documentation could not be read.** PyTorch 2.16.0 was released on
2026-12-17, but its documentation pages returned empty bodies. The FSDP2 and distributed
checkpoint facts in DESIGN.md were read from the 2.15 pages. Decision D1 follows.

## 2026-12-25: local build and CPU tests

**F0.4 Mishap: an 11-minute test suite, caused by a missing bytecode cache.** The first
full test run took 649 s for 18 tests. Every test starts fresh Python processes, and each
took about 10 s to start. A profile showed 6.3 s inside `builtins.compile`: the virtual
environment had no `__pycache__` directories, so Python recompiled all of PyTorch's
source on every start. Running `python -m compileall` over the environment once cut
`import torch` from 10.2 s to 2.8 s and the suite to 170 s. `setup_env.sh` now does this
on the cluster too, where 4 ranks would otherwise each pay it at every job start.

**F0.5 Bug found by the first run: `view` on a sliced tensor.** The loader returned the
targets as a slice `t[:, 1:]`, which shares memory with the inputs and is not contiguous,
so `targets.view(-1)` in the loss raised an error. Fixed by making the loader return
contiguous tensors and by using `reshape` in the model.

**F0.6 CPU rehearsal results (18 tests, all passing, commit `ede0a38`).** Tiny model
(137k parameters), 1 or 2 ranks over the `gloo` backend:

| Check | Result |
|---|---|
| 40 steps straight against 20 + SIGKILL at step 25 + resume, 1 rank and 2 ranks | Losses identical bit for bit at all 40 steps |
| 1 rank with batch 8 against 2 ranks with batch 4, same 8 sequences, 32-bit floats | Losses agree within 2e-5 relative at every one of 10 steps |
| Same comparison with dropout 0.2 | Losses differ by more than 1e-4 relative at step 1 |
| SIGKILL at each of 5 points inside a checkpoint write | A valid checkpoint is always found; no `.tmp` directory is read |
| One flipped bit in `model.pt` | Detected by checksum; the previous checkpoint is used |
| USR1 delivered to rank 1 only, at step 30 | Both ranks stop at step 31, one checkpoint, exit code 75, and the resumed run matches an uninterrupted one bit for bit |
| SIGKILL on rank 1 with the survivors left alone | Rank 0 never finishes; the launcher's 12 s timeout ends the run |

These are rehearsals on CPU, not the GPU drills. They show the logic is right before GPU
time is spent; the GPU runs can still differ (NCCL instead of gloo, non-deterministic
GPU kernels).

**F0.7 Observation from the rehearsal: a rank blocked in a collective ignores SIGTERM.**
When one rank was killed, the launcher sent SIGTERM to the survivor. The survivor's
SIGTERM handler only sets a flag, and the flag is read between steps, but the survivor
was stuck inside the gradient all-reduce and never reached that point. It only went away
when the launcher sent SIGKILL after its grace period. This is the mechanism behind
"one dead process kills the whole job": the survivors cannot make progress and cannot
even shut down politely, so the launcher has to kill them.

## 2026-12-25: first look at the live cluster (login node, about 16:10 EST)

**F0.8 GPUs per node decide which types can run a 4-GPU job.** From `sinfo`:

| Partition | Nodes | GPUs per node | State at the time |
|---|---|---|---|
| gpu-h200 | 12 | 8 | 2 allocated, 9 mixed, 1 draining |
| gpu-l40s | 10 | 8 | 4 allocated, 4 mixed, 2 drained |
| gpu-h100 | 4 | 8 | 1 allocated, 3 drained or draining |
| gpu-a100 | 12 with 2 GPUs, 1 with 8 | 2 (one node: 8) | the only 8-GPU node is drained |

A single-node 4-GPU job is therefore possible on H200, L40S and H100, and on A100 only
if its one 8-GPU node returns. The provisional fallback order in the plan (H100 first)
was wrong: H100 has the fewest nodes and most were draining. The queue race covers H200,
L40S and H100.

**F0.9 The preemptible queue's limits, from `sacctmgr`:** priority 0, 8-hour time limit, at most
50 submitted jobs per user, preemptible with a 1-hour grace time.

**F0.10 Mishap: `git push` to the cluster over SSH hung.** Pushing to a non-bare checkout
on the cluster (with `receive.denyCurrentBranch updateInstead`) stalled in
`git-receive-pack` for two minutes with no output and was killed. Cause not investigated.
The code is copied with `rsync` instead, including `.git`, so the cluster checkout still
reports the commit it runs.

## 2026-12-25: cluster setup and first submissions

**F0.11 Environment.** `$STORE/envs/til`, Python 3.12.5 (from the cluster's
`python/3.12.5` module), PyTorch 2.15.0 built for CUDA 13.2 (the default wheel). Whether
that build works with the GPU driver is not known until a GPU job runs.

**F0.12 Dataset (CPU job 17657765, 4 min 42 s including the 2.1 GB download).**
TinyStories V2 tokenises to **541,469,395** training tokens and 5,469,024 validation
tokens: 6 training shards and 1 validation shard, 1.1 GB on disk. Prediction P0.2 said
450 to 600 million: it holds. The plan's figure of "about 470 million" was for the
smaller V1 file.

**F0.13 Mishap: the first queue race submitted nothing.** `queue_race.sh` called
`submit.sh` directly, and the file had lost its executable bit on the way to the cluster
("Permission denied" three times). Fixed by committing the executable mode and calling it
through `bash`. Lesson: check each submission's output for a job ID before assuming it
is queued.

**F0.14 Jobs submitted at about 16:25 to 16:35 EST, all on the preemptible queue.**

| Job | Request | Purpose |
|---|---|---|
| 17657773 | 4 x H200, 20 min | queue race |
| 17657774 | 4 x L40S, 20 min | queue race |
| 17657775 | 4 x H100, 20 min | queue race |
| 17658006, 17658023, 17658030 | 2 x H200, 2 x L40S, 2 x A100, 15 min | wait time against GPU count |
| 17658060, 17658103 | 1 x H200, 1 x L40S, 15 min | wait time against GPU count |

Before submitting, `sbatch --test-only` estimated that a 4 x H200 job would start on
2027-01-08, two weeks away. Slurm's estimates assume every running job uses its full
time limit, so they are usually too late; the race measures the real wait.

**F0.15 Mishap: the login node stalls.** Several times an SSH session authenticated and
then produced nothing for one to three minutes; other sessions on the same node were
stuck at the same time. Commands now carry keep-alive options and a timeout, and are
retried.

## 2026-12-25: first GPU runs

**F0.16 Bug: `srun --gpus-per-task=1` breaks NCCL.** Job 17658006 (2 x H200) failed 25 s
after starting. Both ranks raised, while constructing `DistributedDataParallel`:
`NCCL GroupEnd failed ... Cuda failure 101 'invalid device ordinal'`. With
`--gpus-per-task=1`, Slurm shows each rank a different single GPU, which every rank calls
`cuda:0`. Each rank could put its model on its GPU, but NCCL, the library that moves
tensors between GPUs, failed when the ranks connected. The exact reason inside NCCL was
not investigated. The fix is the arrangement `torchrun` uses: every rank sees all of the
job's GPUs and takes the one whose index equals its local rank. `job.sbatch` and the
session driver no longer pass `--gpus-per-task`. This could not have been caught on the
laptop, which is why the first multi-GPU job was a 15-minute probe and not a long run.

The three pending 4-GPU race jobs and the two pending 2-GPU probes had been submitted with
the faulty script (Slurm stores the script at submission), so they were cancelled by job
ID and resubmitted. Their queue wait is counted from the resubmission.

**F0.17 First GPU run (job 17658060, 1 x H200, 32 s).** The PyTorch 2.15.0 CUDA 13.2
build works with the node's driver (620.70.10). The 30M model at batch 32 x 512 tokens
with bfloat16 ran at about **445,000 tokens per second** on synthetic tokens. An H200 has
144 GB of memory.

**F0.18 Queue waits so far (preemptible queue, Christmas afternoon).**

| Request | Submitted | Started | Wait |
|---|---|---|---|
| 1 x H200, 15 min | 16:29:23 | 16:35:14 | 5 min 51 s |
| 2 x H200, 15 min | 16:27:37 | 16:37:03 | 9 min 26 s |

**F0.19 The fix for F0.16 is confirmed (job 17658937, 2 x H200, 41 s).** DDP with two
ranks ran 200 steps, an evaluation and a checkpoint. Files:
`results/m0/queue_probe/h200_x1/` and `h200_x2/`. Both runs use the 30M model, batch 32
x 512 tokens per GPU, bfloat16, synthetic tokens.

| | 1 x H200 | 2 x H200 |
|---|---|---|
| Tokens per second (last 10 steps) | 448,248 | 881,900 |
| Step time | 36.5 ms | 37.2 ms |
| Forward | 13.6 ms | 13.7 ms |
| Backward (includes DDP's gradient all-reduce) | 20.9 ms | 21.4 ms |
| Optimizer | 1.2 ms | 1.2 ms |
| Data | 0.33 ms | 0.32 ms |
| Stop-flag and loss all-reduce | 0.18 ms | 0.21 ms |
| Peak GPU memory | 11.8 GB | 11.8 GB |

What this shows, with the caveat that it is one short run of each:

- Two GPUs gave 1.97 times the throughput at the same per-GPU batch, a weak-scaling
  efficiency of 98%. Prediction P2.5 expects the 30M model to fall below 70% at 4 GPUs;
  this 2-GPU point is not that test, but it makes P2.5 look doubtful.
- DDP's gradient exchange added about 0.5 ms to a 21 ms backward pass.
- Data loading from memory-mapped shards is 0.9% of a step, consistent with P1.2.
- The per-step agreement all-reduce (decision D6) costs about 0.2 ms, 0.5% of a step.
- Writing a checkpoint of the 30M model took 1.3 s.

**F0.20 The H200 node (`node.json`).** 8 x H200 with 144 GB each, 64 cores of Xeon
Platinum 8562Y+ on 2 sockets, 2 TB of memory. `nvidia-smi topo -m` reports `NV18`
between the two GPUs: they are joined directly by 18 NVLink lanes, so GPU-to-GPU traffic
does not go through the host's PCIe bus.

**F0.21 Queue waits, updated.** The resubmitted 2 x H200 probe waited 34 min 50 s
(submitted 17:01:22, started 17:36:12), against 9 min 26 s for the same request half an
hour earlier. Waits for an identical request vary several-fold. After 35 minutes no
4-GPU job, no L40S job and no A100 job had started.

## 2026-12-25 (evening): the first 4-GPU run, and M0 closed

**F0.22 A 4-GPU job started after 1 h 28 min (job 17658934, 4 x H200).** Submitted
17:01:22, started 18:29:18, ran 1 min 58 s. Prediction P0.1 (some GPU type starts a
4-GPU job within 2 hours) holds, on the H200. The identical requests on the L40S (job
17658935) and the H100 (job 17658936) were still pending more than two hours after
submission, as were the 1 x L40S, 2 x L40S and 2 x A100 probes. The scheduler's own
estimate for 4 x H200 had been 2027-01-08 (F0.14), so that estimate was wrong by two
weeks in the pessimistic direction.

Measured fallback order for this project, replacing the provisional one in the plan:
H200 first for every size. Nothing else has started a job of any size today. Waits on
the H200 so far: 6 to 35 minutes for 1 or 2 GPUs, 88 minutes for 4.

**F0.23 Four ranks on four H200s (same job).** Files: `results/m0/queue_race/h200/`.
The 30M model, 32 x 512 tokens per GPU, bfloat16, synthetic tokens, 300 steps. Medians
over steps 101 to 300.

| | 1 x H200 | 2 x H200 | 4 x H200 |
|---|---|---|---|
| Tokens per second | 448,248 | 881,900 | 1,737,685 |
| Step time | 36.5 ms | 37.2 ms | 37.7 ms |
| Backward (includes the gradient all-reduce) | 20.9 ms | 21.4 ms | 21.7 ms |
| Stop-flag and loss all-reduce | 0.18 ms | 0.21 ms | 0.44 ms |

Four GPUs gave 3.88 times the throughput of one at the same per-GPU batch, a
weak-scaling efficiency of 97%. The gradient all-reduce for 30 million parameters costs
under 1 ms on NVLink. Prediction P2.5 (the 30M model falls below 70% at 4 GPUs) now looks
wrong, and the reason is visible: the prediction assumed communication would be a large
share of a 37 ms step and it is about 2%. This is still a 300-step smoke run with
synthetic data; M2 is the real test. The 1-GPU and 2-GPU columns use the last 10 steps
(F0.19) and the 4-GPU column a median, which does not change the picture.

**M0 is closed** with tag `m0-setup`. Done criteria met: repository and environment
exist, the dataset is prepared, DDP runs on 1, 2 and 4 GPUs, the 4-GPU wait is measured.

## 2026-12-25 (evening): M1, the single-GPU trainer (job 17660206)

One job on 1 x H200 ran the whole M1 plan (`configs/sessions/m1.yaml`) in 29 min 46 s
after waiting 8 min 43 s. All 14 steps exited 0 (the kill drill exited 137 on its first
attempt, as intended). Files: `results/m1/h200/`; `report.json` there is the summary
written by `python -m til.bench.m1_report results/m1/h200`. Every run uses the 30M model,
64 x 512 = 32,768 tokens per step, bfloat16 unless stated. Numbers are medians over
steps after the first 100.

**F1.1 Timing a step three ways (P1.1 holds).** The same 400 steps, timed with a plain
wall clock (`none`), with a wait for the GPU at each section edge (`sync`), and with
markers placed in the GPU's own queue (`event`).

| Section | `none` | `sync` | `event`, GPU side |
|---|---|---|---|
| Forward | 2.4 ms | 26.4 ms | 26.4 ms |
| Backward | 4.0 ms | 39.3 ms | 39.0 ms |
| Optimizer | 1.2 ms | 1.2 ms | 0.35 ms |
| Loss read and agreement | 58.3 ms | 0.04 ms | 0.04 ms |
| Whole step | see F1.2 | 67.9 ms | 66.9 ms |

- With the plain wall clock, forward and backward appear to take 6.4 ms between them and
  the line that reads the loss value appears to take 58.3 ms. The work is the same; the
  wall clock measured how long it took to queue it, and the wait landed on the first line
  that needed a result back from the GPU. A profile read this way would say "the loss
  read is 85% of the step", which is false.
- `sync` and `event` agree to within 0.3 ms per section, so either is trustworthy.
- Synchronising costs about 1 ms per step (67.9 against 66.9 ms, 1.5%), because the CPU
  can no longer queue the next piece of work while the GPU is busy.
- The optimizer shows the difference between the two correct methods: 1.2 ms of wall
  time but 0.35 ms of GPU time. The other 0.8 ms is Python and CPU overhead in the
  optimizer step, which only the event method separates out.
- The backward pass takes 1.5 times the forward pass.

**F1.2 Surprise: data loading was slow for the first minutes of the session.** The
`none` run was the first step of the session, and its data section started at 93 ms per
step and fell steadily to 8.5 ms by step 370; its whole step fell from 132 ms to 75 ms.
The `sync` run straight after it measured 0.6 ms for data. The likely cause is that the
token shards had never been read on that node: they are memory-mapped (the file is
mapped into the process and read from disk only when touched), each batch touches 64
random places in a 1.1 GB file on network storage, and each first touch is a real read.
Once the operating system has the file in memory, a batch is a memory copy. This is not
confirmed; a follow-up run of the same `none` step on a warm node is in job 17664831.
It means the `none` column's whole-step time is not comparable with the other two, and
that P1.2 below is a statement about a warm cache only.

**F1.3 Data loading from prepared shards (P1.2 holds, when warm).** 0.60 ms of a 67.9 ms
step (0.9%) in the `sync` run and 0.50 ms of 67.5 ms (0.7%) over the 20,000-step run.
The prediction was under 2%.

**F1.4 Tokenising inside the loader (P1.3 half holds).** The loader reads raw text and
tokenises every sample when it is asked for it.

| Worker processes | Tokens per second | Data time per step | Share of step |
|---|---|---|---|
| 0 | 297,773 | 42.6 ms | 38.7% |
| 1 | 480,536 | 0.31 ms | 0.5% |
| 2 | 479,987 | 0.32 ms | 0.5% |
| 4 | 485,150 | 0.26 ms | 0.4% |
| 7 | 485,703 | 0.26 ms | 0.4% |
| 7, no pinned memory | 483,611 | 0.73 ms | 1.1% |

- With 0 workers the training process tokenises between steps, and data is 38.7% of the
  step. The prediction said over 30%.
- The prediction also said throughput would rise linearly with workers and then go
  flat. It is flat from one worker. The reason is in the 0-worker row: one process
  produces a 32,768-token batch in 42.6 ms, which is 769,000 tokens per second, already
  more than the 485,000 the GPU consumes. So min(GPU rate, workers x per-worker rate) is
  the GPU rate for every worker count from 1 up. The model in the prediction was right
  and the guess about the per-worker rate was wrong. A linear region would need a model
  that consumes more than 769,000 tokens per second, or a slower tokeniser.
- The 0-worker number checks the model another way: tokenising and training in series
  should give 1 / (1/769k + 1/485k) = 297,400 tokens per second. Measured: 297,773.
- Pinned memory (host memory locked in place so the copy to the GPU can run without an
  intermediate copy) saves 0.47 ms per step, 0.7%.

**F1.5 Accumulation matches one large batch (P1.4 holds).** In 32-bit floats, 4
micro-batches of 16 against one batch of 64 over 50 steps: the gradient norm differs by
5.5e-7 relative on the first step and at most 1.7e-6 over 50 steps; the loss by at most
1.8e-7. The prediction was within 1e-5. Caveat: this compares the gradient's norm and
the loss at every step, not the gradient element by element.

**F1.6 The killed-and-resumed run did NOT match the straight run (P1.6 fails as run).**
200 straight steps against 150 steps, SIGKILL, resume from the step-100 checkpoint, and
on to 200. The resume itself worked: `resumes.jsonl` records the step-100 checkpoint
loaded, 50 steps lost, 11.4 s of downtime. But the two loss curves are not identical.
The losses first differ at step 9, and by step 200 they are 3.6113 and 3.5908.

Step 9 is long before the kill and before any checkpoint exists, so the checkpoint
cannot be the cause: two runs of the same code from the same seed on the same GPU already
disagree with each other. On a CPU the same drill is bit-identical (F0.7). The design of
the drill was wrong for a GPU, because it cannot tell "the resume lost state" apart from
"the GPU does not repeat itself". Follow-up job 17664831 (`configs/sessions/m1b.yaml`)
separates them: two identical straight runs with default settings, the same pair with
PyTorch's deterministic algorithms requested, and the kill drill with deterministic
algorithms.

**F1.7 The 30M model trains (P1.5 holds, by a wide margin).** 20,000 steps, 655 million
tokens (1.2 passes over TinyStories), 22 min 33 s of training.

| Step | Training time | Validation loss |
|---|---|---|
| 1,000 | 70 s | 1.984 |
| 3,000 | 205 s | 1.591 |
| 5,000 | 340 s | 1.487 |
| 10,000 | 680 s | 1.369 |
| 20,000 | 1,353 s | 1.265 |

- Validation loss went below 1.6 at step 3,000, after 205 seconds. The prediction allowed
  2 GPU-hours, so it was about 35 times too cautious and tested nothing.
- Final training loss 1.231 against validation 1.265: a small gap, no sign of
  overfitting at 1.2 passes.
- Throughput 485,205 tokens per second, steady for the whole run; peak GPU memory
  23.0 GB. At batch 32 in M0 the same model did 448,248 (F0.19), so doubling the batch
  gave 8% more tokens per second.
- 9 checkpoints, median 1.15 s each, one every 2,000 steps: 10 s of a 1,353 s run (0.8%).

**F1.8 Mishap: the session was sized too generously.** The plan estimated 75 minutes and
asked for 2 hours; it took 30 minutes. A shorter request might have started sooner.

## 2026-12-25 (night): M1 follow-up, is a GPU run repeatable? (job 17664831)

1 x H200, waited 14 min 7 s, ran 4 min 44 s. Plan: `configs/sessions/m1b.yaml`. Files:
`results/m1/h200_repeat/`. Every run is 200 steps of the 30M model from the same seed.

**F1.9 Two identical GPU runs do not agree, and "deterministic" mode did not fix it.**

| Pair | First step that differs | Loss at step 200 |
|---|---|---|
| Two straight runs, default settings | 3 | 3.5910 and 3.5848 |
| Two straight runs, `deterministic=true` | 12 | 3.5957 and 3.5842 |
| Straight against killed-and-resumed, `deterministic=true` | 2 | 3.5974 and 3.5946 |

- The first row settles F1.6: with default settings the same code, seed and GPU give
  different numbers from step 3. The mismatch in the kill drill came from the GPU
  arithmetic and says nothing about the checkpoint, in either direction.
- The second row is the surprise. `torch.use_deterministic_algorithms(True,
  warn_only=True)` did not make the runs repeat. The job log has the reason, printed
  once per run: "cuDNN Attention defaults to a non-deterministic algorithm", raised from
  the backward pass of `F.scaled_dot_product_attention`. With `warn_only=True` PyTorch
  prints that warning and carries on using the non-repeatable routine.
- Why a GPU routine can be non-repeatable at all: when many values are added into the
  same place in parallel, the order of the additions can change from run to run, and
  floating-point addition gives slightly different results in a different order. The
  difference starts at one part in ten million and training amplifies it.
- Mistake in the code: `warn_only=True` was chosen so a run would not crash, and it hid
  the problem. Only the log showed it.

Fix: `deterministic=true` now also switches the model to an attention written out with
matrix multiply and softmax (`til/model.py`), which a unit test shows computes the same
function as the fused routine. Rerun submitted as job 17665604
(`configs/sessions/m1c.yaml`). P1.6 stays unresolved on a GPU until that returns.

**F1.10 The cold-cache explanation in F1.2 is confirmed.** Two independent signs:

- `timing_none_warm` (400 steps, run last in this job) had 0.7 ms of data time up to step
  200 and 10 to 22 ms from step 250 on. Every earlier run in this job was 200 steps from
  the same seed, and sampling is a function of (seed, step), so steps 1 to 200 re-read
  places in the file that were already in memory and steps 201 on touched new ones.
- The 20,000-step run in job 17660206 shows the same edge: 0.55 ms up to step 400 (the
  timing runs before it were 400 steps long), 5.9 ms at step 450, falling back under
  1 ms as the whole file was read in.

So "warm" in F1.3 means "these exact parts of the file have been read on this node". The
`sync` run's 0.6 ms was fast only because the `none` run before it had read the same
positions. A fresh node pays 10 to 90 ms per step until the file is in memory, which for
this 1.1 GB dataset takes a few thousand steps. For M2 this matters: scaling runs must
either read the dataset once first or discard the cold steps, or the first run on a node
looks slow for a reason that has nothing to do with GPU count.

**F1.11 Unexplained: this node's GPU ran slower, and got slower during the job.** Same
code and GPU model as job 17660206, different node (`atl1-1-02-014-9-0` against
`atl1-1-02-012-2-0`).

| Run (in order) | Forward | Backward |
|---|---|---|
| Job 17660206, `timing_sync` | 26.4 ms | 39.3 ms |
| `repeat_a` | 28.4 ms | 47.6 ms |
| `repeat_b` (identical to `repeat_a`) | 42.9 ms | 67.0 ms |
| `det_a` | 47.7 ms | 77.4 ms |
| `det_straight` | 49.0 ms | 88.2 ms |

`repeat_a` and `repeat_b` are the same command and differ by 40%. I do not know the
cause; candidates are the GPU lowering its clock under heat or a power cap, or load from
other jobs on the same node. Because of this the cost of deterministic mode cannot be
read from this job. Consequence for M2: every scaling comparison must come from one
allocation on one node, and each run should record GPU temperature, power and clock
speed so a slow GPU can be recognised.

**F1.12 With a fully repeatable model, resume is exact on a GPU (P1.6 holds, job
17665604).** 1 x H200, waited 6 min 1 s, ran 2 min 28 s. Plan:
`configs/sessions/m1c.yaml`. Files: `results/m1/h200_exact/`. `deterministic=true` with
the written-out attention; the log has no non-determinism warning.

| Pair | Steps that differ, of 200 | Loss at step 200 |
|---|---|---|
| Two straight runs | 0 | 3.599705219268799, both |
| Straight against killed at 150 and resumed from 100 | 0 | 3.599705219268799, both |

Loss and gradient norm are equal to the last bit at every one of the 200 steps. The
resumed run lost 50 steps and 12.6 s. So the checkpoint (weights, optimizer state,
random-number state, step counter) restores everything the run depends on, and the
step-indexed sampling replays the same batches. P1.6 as written ("bit for bit on one
GPU") is true only with the repeatable model; with default settings it is false, and
nothing about a checkpoint can make it true (F1.9).

What repeatability costs, measured on the same node in the same job:

| | Default (fused attention) | Repeatable |
|---|---|---|
| Step time | 69.6 ms | 92.2 ms |
| Tokens per second | 470,707 | 355,251 |
| Peak GPU memory | 23.0 GB | 26.6 GB |

32% more time and 16% more memory, most of it from the written-out attention, which
builds the full 512 x 512 attention matrix that the fused routine avoids. Decision:
deterministic mode is for drills that compare runs bit for bit; scaling runs use the
default. This node was `atl1-1-02-012-2-0`, the same one as job 17660206, and the
default model's step time matches that job (69.6 against 67.9 ms), unlike the slow node
in F1.11.

**M1 is closed** with tag `m1-single-gpu`.

| Prediction | Result |
|---|---|
| P1.1 unsynchronised timing blames the loss read | Holds (F1.1) |
| P1.2 shard loading under 2% of a step | Holds once the file is in memory (F1.3, F1.10) |
| P1.3 tokenising in the loader: over 30% at 0 workers; linear then flat | First half holds; flat from 1 worker (F1.4) |
| P1.4 accumulation matches one batch to 1e-5 | Holds, 5.5e-7 (F1.5) |
| P1.5 validation loss below 1.6 within 2 GPU-hours | Holds, in 205 s; too loose to be a test (F1.7) |
| P1.6 kill and resume is bit-exact on a GPU | Fails by default, holds with a repeatable model (F1.6, F1.9, F1.12) |

GPU time used by M1: about 37 minutes of one H200 across three jobs.

## 2026-12-26: building M2, M3 and M4 while the queue is slow

**F2.0 Queue: the M2 job has waited over five hours.** Job 17665936 (4 x H200, 2-hour
limit) was submitted at 20:41 on 2026-12-25 and was still pending at 01:45. The earlier
4-GPU job that started after 88 minutes (F0.22) had a 20-minute limit. A short job can be
fitted into a gap before a larger job's reserved start; a 2-hour job cannot. Since queue
time now dominates, the code for M3 and M4 was written and rehearsed on the Mac's CPU
during the wait, and their jobs were queued at once (17673085 FSDP2 probe on 2 GPUs,
17673487 drills on 2 GPUs, 17673489 FSDP2 on 4 GPUs).

**F3.0 Three things learned while building the FSDP2 path on two CPU processes.**

- *The default device mesh fails on a Mac.* `fully_shard` without a `mesh` argument
  builds one for the "best" device, picks Apple's `mps`, and raises
  `AttributeError: module 'torch.mps' has no attribute 'is_initialized'`. Passing
  `init_device_mesh("cpu" or "cuda", (world,))` explicitly avoids it.
- *A distributed-checkpoint load silently skips the optimizer state of a new optimizer.*
  DCP (`torch.distributed.checkpoint`) loads into the tensors of the state dict it is
  given. A newly built AdamW has no per-parameter state yet, so its state dict has
  nothing to load into, and `dcp.load` returns without error having restored none of
  the running averages. Measured in a probe: 0 optimizer state entries before the load
  and 0 after. The model weights load correctly, so the run continues with a plausible
  loss and a reset optimizer. Fix (`checkpoint.prime_optimizer`): take one optimizer
  step on zero gradients first, which allocates the state, then load over it. The test
  that proves it is a bit-identical loss curve after a kill and resume
  (`test_fsdp_matches_one_rank_and_resumes_exactly`); a reset optimizer would not pass.
- *What worked without changes:* fused AdamW on sharded parameters,
  `clip_grad_norm_` (it returns the global norm), and loading a checkpoint saved on two
  ranks into one rank.

**F4.0 CPU rehearsal of the five drills (tiny model, two processes).** All behaved as
predicted: with `--kill-on-bad-exit` off the survivor hung until the 15 s limit; with it
the step ended in 3.7 s; torchrun sent SIGTERM to the survivor at once and the survivor,
blocked in a collective, ignored it; USR1 and TERM to one rank stopped both at the same
step with exit 75 and the resumed curve was bit-identical to an uninterrupted one; a
kill at each of five points inside a checkpoint write left `step_00000020` valid, with
`step_00000040.tmp` on disk and never read, for the four points before the rename; one
flipped bit in a DCP shard file was rejected ("dcp/__1_0.distcp fails its checksum") and
the older checkpoint was used; kill-and-resume was bit-identical for DDP and FSDP2.

Mishap found by the rehearsal: the hung survivor outlived its drill step, and a test
then waited forever on a pipe the orphan still held. The session now kills every
process whose command line names the step's output directory after a step that was
timed out, used torchrun, or ran without `--kill-on-bad-exit`.

## 2026-12-26: M3 probe and M4, the failure drills on two H200s

**F3.1 FSDP2 works on real GPUs (job 17673085, 2 x H200, waited 45 min, ran 2 min 52 s).**
Files: `results/m3/probe/`. The 30M model, 32 x 512 tokens per GPU, 60 steps each.
This job shared its node with other jobs and is too short for speed claims; the memory
column is the point.

| Run | Tokens per second | Memory held after the optimizer step |
|---|---|---|
| DDP | 839,687 | 0.603 GB = 20.0 bytes per parameter |
| FSDP2 | 657,202 | 0.241 GB = 8.0 bytes per parameter |

- DDP holds 20 bytes per parameter, as P3.3 predicted: 4 for the weight, 4 for the
  gradient, 8 for AdamW's two running averages, and 4 for DDP's own copy of the
  gradients in its communication buffer.
- FSDP2 on 2 GPUs holds 8 bytes per parameter, which is 16 / 2 exactly: every kind of
  state is cut in half.
- A checkpoint, a SIGKILL of rank 1 and a resume all worked with sharded state. The
  checkpoint was 363 MB in 7 files and took 1.57 s.
- Mishap: two gradient-check steps in the probe plan failed in 3 s with
  `KeyError: "bad argument 'batch_size=32'"`. The plan's `common` list of trainer
  options is added to every step, and the gradient check does not accept trainer
  options. A mistake in the plan file, not in the trainer; the M2 plan has no `common`
  list.

**M4: job 17673487 (2 x H200, waited 35 min, ran 19 min 3 s).** Plan:
`configs/sessions/m4.yaml` (40 step attempts). Files: `results/m4/h200/`, summary in
`report.json` from `python -m til.bench.m4_report results/m4/h200`. The 30M model with
DDP on two ranks unless stated.

**F4.1 Drill 1, one rank killed with SIGKILL at step 40 (P4.1 holds in two parts of
three).**

| Launcher | What the surviving rank did | Time from the death to the end of the step |
|---|---|---|
| `srun` without `--kill-on-bad-exit` | Hung. Slurm logged "task 1: Killed" and did nothing else | Never ended; stopped by the drill's own limit after 119 s |
| `srun --kill-on-bad-exit=1` | Killed by Slurm | 30.7 s |
| `torchrun` | Sent SIGTERM at once, then SIGKILL | 31.1 s |

- *Why the survivor hangs.* It is inside the gradient all-reduce, a collective that
  returns only when every rank has contributed. The dead rank never will. Nothing in the
  survivor notices that its peer is gone, so it waits. This cluster's default is
  `KillOnBadExit = 0`, so without the flag a job with one dead rank sits there holding
  its GPUs until the time limit. That is the answer to "why does one dead process end
  the whole job": it has to, because the alternative is a job that never ends.
- *The prediction said "within seconds" for the flag; it took 31 s.* Slurm first sends
  SIGTERM to the surviving rank. A Python signal handler runs only between Python
  instructions, and the survivor is blocked inside a C call, so the handler never runs
  (F0.7). Slurm then waits `KillWait`, which is 30 s here, and sends SIGKILL. torchrun
  does the same with its own 30 s. Both launchers end the job; neither can do it
  faster than their kill delay, because the survivor cannot be asked nicely.

**F4.2 Drill 2, a stop signal delivered to rank 1 only (P4.2 holds).** USR1, then
separately TERM, at step 60 of 120. In both cases only rank 1 logged the signal; both
ranks agreed to stop at step 61, wrote one checkpoint (`step_00000061`), and exited with
code 75. The retry resumed from step 61 with 0 lost steps after 9.3 s and 9.7 s of
downtime, and every step from 1 to 120 appears exactly once in the trace. The loss
curve differs from an uninterrupted run by 0.28% at most, which is the ordinary
run-to-run difference of the default (non-repeatable) GPU arithmetic (F1.9); the
bit-exact version of this check is drill 5. The mechanism: each step ends with one
all-reduce that carries a "stop requested" flag, so a signal seen by one rank is known
to all of them one step later.

**F4.3 Drill 3, SIGKILL at five points inside the step-40 checkpoint write (P4.3
holds).**

| Kill point | Newest checkpoint a restart finds | Left on disk |
|---|---|---|
| Directory created | step 20 | `step_00000040.tmp` |
| Model file written | step 20 | `step_00000040.tmp` |
| Before the manifest | step 20 | `step_00000040.tmp` |
| Before the rename | step 20 | `step_00000040.tmp` |
| After the rename | step 40 | nothing |

No checkpoint was ever rejected: an incomplete one is invisible because it does not have
its final name yet. All five runs then finished with every step exactly once.

**F4.4 Drill 4, one flipped bit (P4.4 holds).** One bit was changed in the middle of the
newest checkpoint's largest file: `model.pt` (121 MB) for DDP and `dcp/__1_0.distcp`
(181 MB, rank 1's shards) for FSDP2. On restart the loader rejected `step_00000040`
with "model.pt fails its checksum" and "dcp/__1_0.distcp fails its checksum", loaded
`step_00000020`, logged the rejection in `resumes.jsonl`, and finished, having lost 25
steps instead of 5. PyTorch's distributed checkpoint has no checksum of its own, so
without the manifest the FSDP2 run would have loaded a damaged weight.

**F4.5 Drill 5, bit-exact resume on two GPUs (P4.5 holds, with the repeatable model).**
200 steps straight against SIGKILL of rank 1 at step 150 and a resume from step 100,
with `deterministic=true`. DDP: all 200 losses identical. FSDP2: all 200 losses
identical. So the per-rank random-number files, the optimizer state and, for FSDP2, the
shards written by different ranks all come back exactly. As in M1, this holds only with
the repeatable model (F1.9, F1.12).

**F4.6 What a crash costs.** Downtime from the kill to the first step after the resume
was 39 to 49 s in every kill drill, against 9 to 10 s for a signalled stop. About 31 s
of that is Slurm's kill delay from F4.1, and the rest is process start-up. Work lost
was the steps since the last checkpoint.

**F4.7 The GPU snapshot works.** Each step record now has every GPU's temperature,
power draw and clock speed before and after (for example GPU 0 idle: 59 C, 90 W,
345 MHz of a 1,980 MHz maximum), so a slow run can be matched to a slow or hot GPU.

Still open in M4: the end-to-end version of drill 2, where the signal goes to the job's
batch shell and the job resubmits itself (job 17675339).

## 2026-12-26: M2, DDP on 1, 2 and 4 GPUs (job 17665936)

4 x H200 on node `atl1-1-02-012-2-0`. Waited 5 h 37 min (submitted 20:41, started
02:18), ran 33 min 14 s; all 61 steps exited 0. Plan: `configs/sessions/m2.yaml`. Files:
`results/m2/h200/`, summary in `report.json` from `python -m til.bench.m2_report`.

**F2.1 The DDP gradient equals the large-batch gradient (P2.1 holds in outline; my
numbers were too optimistic).** One gradient, from the same weights, on the same 64
sequences, compared element by element with the gradient from one GPU holding all 64.
The figure is the relative error: the length of the difference divided by the length of
the reference gradient.

| Compared with one GPU, batch 64, 32-bit | 30M model | 124M model |
|---|---|---|
| The same run a second time | 5.7e-8 | 1.2e-7 |
| One GPU, 4 micro-batches of 16 | 5.2e-6 | 1.0e-5 |
| DDP, 2 GPUs x 32 | 4.1e-6 | 7.3e-6 |
| DDP, 4 GPUs x 16 | 5.2e-6 | 1.0e-5 |

| bfloat16 autocast | 30M model | 124M model |
|---|---|---|
| One GPU bf16, a second time, against itself | 2.5e-4 | 4.2e-4 |
| DDP 4 GPUs bf16 against one GPU bf16 | 4.6e-3 | 1.9e-3 |
| One GPU bf16 against one GPU 32-bit | 4.5e-3 | 5.1e-3 |

- In 32-bit floats DDP on 4 GPUs differs from the single large batch by 5e-6 to 1e-5.
  The prediction said about 1e-6, so it was 5 to 10 times too small, but the claim
  stands: the two gradients agree to five digits.
- The most useful row is the second one. Splitting the batch into 4 pieces on ONE GPU,
  with no DDP at all, gives the same error as DDP on 4 GPUs (5.2e-6 and 5.2e-6; 1.0e-5
  and 1.0e-5). So the difference has nothing to do with communication. It is what
  happens when 64 numbers are summed as four groups of 16 and the four sums are then
  averaged: floating-point addition gives a slightly different answer in a different
  grouping.
- Why they match at all: the loss is a mean over sequences, so its gradient is the
  mean of the per-sequence gradients. A mean of 64 is the mean of four means of 16,
  provided the four groups are the same size. DDP computes each group's mean gradient
  on its own GPU and averages them. That proviso is exactly what the three breaks
  below violate.
- With bfloat16 the error is 2e-3 to 5e-3 (prediction: about 1e-3). bfloat16 keeps
  about 3 significant digits, so every intermediate value is rounded far more coarsely.
  Even an identical rerun differs from itself by 3e-4.
- The first row is the noise floor from F1.9, now measured on a single gradient: two
  identical default runs differ by 1e-7.

**F2.2 Three ways to break the equivalence (P2.2 holds).** 124M model, 32-bit floats,
4 GPUs, each against its own one-GPU reference.

| Break | Relative error | Against 1e-5 when nothing is broken |
|---|---|---|
| Unequal batch sizes per rank (40, 8, 8, 8) | 5.3e-2 | about 5,000 times larger |
| Different counted-token numbers per rank | 5.9e-2 | about 5,900 times larger |
| Dropout 0.1 | 5.4e-2 | about 5,400 times larger |

*Unequal batch sizes.* DDP averages the ranks' gradients with equal weight: each rank
counts for one quarter. Rank 0's gradient is a mean over 40 sequences, so each of those
has weight 1/160. Each other rank's is a mean over 8, so each of those has weight 1/32.
In the single large batch every sequence has weight 1/64. The 24 sequences on the small
ranks are therefore counted twice as heavily as they should be and the 40 on rank 0 at
0.4 times. Real-world version: the last, short batch of an epoch split unevenly.

*Different token counts.* Every rank had 16 sequences, but part of each sequence's
targets was ignored by the loss, so the ranks averaged over 16,384, 12,288, 8,192 and
4,096 tokens. Each rank's loss is a mean over its own counted tokens, and DDP averages
those four means equally. The single large batch takes one mean over all 40,960
counted tokens. A token on the rank with 4,096 gets four times the weight of a token
on the rank with 16,384. Real-world version: padded batches where one rank happens to
get shorter sequences. The fix is to sum on each rank and divide by the global count.

*Dropout.* Dropout zeroes a random set of activations. Each rank draws from its own
random stream (seeded by rank), so the four ranks apply different masks from the one
mask the single GPU drew for the same sequences. The gradients differ because the
functions being differentiated differ. The same one-GPU run with the same seed twice
agreed to 1.3e-7, so dropout itself is repeatable; it is the split that changes the
masks. Unlike the other two this is not a bug: the DDP gradient is still an unbiased
estimate, it is only not the same sample.

All three errors are about 5%, with a cosine of 0.998 to the reference: the direction
is nearly the same, so training would still work, and nothing would announce the
difference. That is why these are worth knowing in advance.

**F2.3 The first scaling run is not usable, and why.** The medians, for the record:

| Model | 1 GPU | 2 GPUs | 4 GPUs | Efficiency at 4 |
|---|---|---|---|---|
| 124M, strong scaling (64 sequences in total) | 86,647 | 144,218 | 252,660 | 73% |
| 124M, weak scaling (16 per GPU) | 94,270 | 150,511 | 252,660 | 67% |
| 355M, strong scaling (32 in total) | 36,272 | 58,357 | 107,870 | 74% |
| 355M, weak scaling (8 per GPU) | 45,878 | 56,629 | 107,870 | 59% |
| 30M, weak scaling (64 per GPU) | 356,211 | 449,201 | 712,019 | 50% |

(tokens per second). Read naively, this says DDP scales badly. Four observations say
the numbers measure something else:

1. *The exchange is not where the time went.* With DDP's gradient all-reduce switched
   off, 4 GPUs gave 319,037 tokens per second for the 124M model, still only 85% of
   four times one GPU, and the 30M model reached 895,300, 63%. In M0 the same 30M model
   on 4 GPUs of this GPU type scaled at 97% (F0.23).
2. *One GPU alone was slower than six hours earlier.* The 30M model at batch 64 took
   92 ms per step on GPU 0; in M1, on this same node, it took 67.5 ms (F1.7).
3. *Forward and backward on rank 0 got slower as more GPUs were busy*, in runs where the
   work per GPU was identical: 36.6 ms forward with 1 GPU busy, 51.7 with 2, 69.6 with 4.
4. *Two of the four GPUs were hot.* The snapshot after each step shows GPUs 0 and 1 at
   80 to 86 C and GPUs 2 and 3 at 28 to 38 C, after the same work. One snapshot caught
   GPU 0 with throttle reason `0x20` and its clock at 1,680 of 1,980 MHz; by nvidia-smi's
   list of reasons, `0x20` is a thermal slowdown.

The likely explanation is that GPUs 0 and 1 were being slowed to stay within their
temperature limit, more so when their neighbours were also working. This is not proven:
the snapshots are taken after a step ends, when the GPUs are idle, so they caught the
throttling once in 61 steps. And the design made it worse in two ways. The one-GPU
baseline always ran on GPU 0, the hottest. And only rank 0 (GPU 0) recorded its timing,
while a DDP step runs at the pace of the slowest rank.

So P2.3 and P2.4 are not judged from this run. Rerun as job 17675711
(`configs/sessions/m2b.yaml`) with three changes: every GPU's temperature, power, clock
and throttle reason sampled once a second during each run; timing logged on every rank;
and the 1-GPU and 2-GPU points taken on GPUs 0 and 1 and again on GPUs 2 and 3.

This is the same lesson as F1.11 one level down. A scaling efficiency compares two
measurements, and it is only as good as the assumption that the hardware was in the
same state for both.

## 2026-12-26: M3, FSDP2 against DDP (job 17673489)

4 x H200 on node `atl1-1-02-014-9-0`. Waited 57 min, ran 16 min 33 s; all 26 runs exited
0. Plan: `configs/sessions/m3.yaml`. Files: `results/m3/h200/`, summary in `report.json`
from `python -m til.bench.m3_report`. GPT-2 large (774.0M parameters) and GPT-2 XL
(1,557.6M), 1,024 tokens per sequence, bfloat16 autocast, 30 steps each. Memory is read
on rank 0: "state" is what is allocated right after the optimizer step (weights,
gradients, optimizer state, and nothing from the forward pass); "peak" is the maximum
during the run.

**F3.2 What each method holds between steps, in bytes per parameter (P3.3 holds
exactly).**

| | Bytes per parameter | GPT-2 large | GPT-2 XL |
|---|---|---|---|
| One GPU, no DDP | 16.00 | 12.38 GB | 24.92 GB |
| DDP, default | 20.00 | 15.48 GB | 31.15 GB |
| DDP, `gradient_as_bucket_view=True` | 16.00 | 12.38 GB | 24.92 GB |
| FSDP2, 2 GPUs | 8.00 | 6.19 GB | 12.46 GB |
| FSDP2, 4 GPUs | 4.00 | 3.10 GB | 6.23 GB |

- 16 is 4 (weight) + 4 (gradient) + 8 (AdamW's two running averages).
- Default DDP adds 4: it copies the gradients into its own communication buffers
  ("buckets") and keeps both. With the bucket-view option the gradients live inside
  the buckets, and the extra copy is gone.
- FSDP2 holds exactly 16 / N. Weights, gradients and both running averages are all cut
  into N parts. Nothing is left whole between steps.

**F3.3 The peak-memory saving, predicted against measured (P3.1 fails; the formula was
wrong and the corrected one fits to 0.01 GB).**

| Model | GPUs | Predicted saving | Measured saving | Measured / predicted |
|---|---|---|---|---|
| Large | 2 | 5.43 GB | 7.40 GB | 1.36 |
| Large | 4 | 8.53 GB | 9.72 GB | 1.14 |
| XL | 2 | 11.44 GB | 15.12 GB | 1.32 |
| XL | 4 | 17.67 GB | 19.80 GB | 1.12 |

Two of four are outside the 15% I allowed, and all four err the same way: FSDP2 saved
more than predicted. The prediction was 16P(1 - 1/N) - T, with T "one or two whole
blocks of weights plus gradients, and the root". Two things in it were wrong.

1. *The peak is not where I assumed.* Peak memory is reached at the start of the
   backward pass, when every activation of the forward pass is still held. At that
   moment no gradient exists yet. So at the peak FSDP2 holds 12 bytes per parameter
   over N (weights and running averages, sharded), not 16 over N.
2. *DDP's buckets are permanent.* At that same moment DDP holds 16 bytes per parameter:
   12 for weights and running averages, plus its buckets, which are gradient-sized and
   never freed. (This is also why default DDP and bucket-view DDP have the same peak,
   32.55 GB for large, although they differ by 3.1 GB between steps.)

Corrected: **saving at the peak = 16P - 12P/N - T'**, where T' is what FSDP2 has whole
at that moment: the root group's weights (4 bytes x 65.6M = 0.26 GB for large) and one
block's weights (4 bytes x 19.7M = 0.08 GB), 0.34 GB in total; 0.45 GB for XL.

| Model | GPUs | Corrected formula | Measured |
|---|---|---|---|
| Large | 2 | 12.38 - 4.64 - 0.34 = 7.40 GB | 7.40 GB |
| Large | 4 | 12.38 - 2.32 - 0.34 = 9.72 GB | 9.72 GB |
| XL | 2 | 24.92 - 9.35 - 0.45 = 15.12 GB | 15.12 GB |
| XL | 4 | 24.92 - 4.67 - 0.45 = 19.80 GB | 19.80 GB |

The corrected formula was fitted after seeing the data, so its agreement is an
explanation, not a passed prediction. What it says about FSDP2: the transient cost of
making weights whole is small (0.3 to 0.5 GB here), because only one block is whole at a
time and the root is only embeddings.

**F3.4 The saving does not depend on batch size (P3.2 holds exactly).** Large on 2
GPUs: 7.40 GB at 4 sequences per GPU and 7.40 GB at 8. XL on 4 GPUs: 19.80 and 19.80.
Activations are the part of memory that grows with the batch (about 20 GB for large at
8 x 1,024 tokens), and FSDP2 does not shard them. So FSDP2 helps when the model is
large relative to the GPU, and does nothing for a batch that is too large.

**F3.5 Keeping weights whole after the forward pass (`reshard_after_forward=False`;
P3.5 fails on both counts).** Peak memory rose by 2.75 GB for large and 5.78 GB for XL
on 4 GPUs. The prediction was 4P(1 - 1/N), 2.32 and 4.67 GB. The measured numbers are
4P minus what was already whole (3.10 - 0.34 = 2.76; 6.23 - 0.45 = 5.78): a whole copy
of every weight is kept in addition to the shards, which are not released. And it was
not faster in this run: 125,389 against 128,217 tokens per second for large, 42,850
against 51,266 for XL. See F3.7 before trusting either speed.

**F3.6 The mixed-precision policy.** Making the weights whole as bfloat16 instead of
32-bit lowered the peak by 1.7 GB for large and 3.3 GB for XL on 4 GPUs, because the
whole copies and the activations computed from them are half the size.

**F3.7 Speed: only the 2-GPU comparisons are clean (P3.4 partly holds).** On this node
GPU 2 ran hot (82 to 84 C after 4-GPU runs, against 36 to 48 C for the others), and the
per-rank timing added during this job shows what that does. GPT-2 large with DDP on 4
GPUs, forward pass per rank: 46.2, 46.7, 96.6 and 46.5 ms. Rank 2 took twice as long as
the others for the same work, and the other three then waited for it inside the
backward pass's gradient exchange (their backward is 232 ms against its 183 ms). Every
4-GPU step ran at the pace of the hot GPU. So 4-GPU speeds from this job are not
comparable with each other or with the 2-GPU ones.

On GPUs 0 and 1, which stayed cool:

| Model, sequences per GPU | DDP, 2 GPUs | FSDP2, 2 GPUs | FSDP2 / DDP |
|---|---|---|---|
| Large, 8 | 95,236 | 87,794 | 0.92 |
| XL, 8 | 53,728 | 51,867 | 0.97 |
| Large, 4 | 80,240 | 53,119 | 0.66 |
| XL, 4 | 44,779 | 39,940 | 0.89 |

(tokens per second). At 8 sequences per GPU FSDP2 is 3 to 8% slower, inside or better
than the predicted 5 to 20%. At 4 it is 11% and 34% slower. FSDP2's extra work per step
is fixed (gather every block's weights twice, scatter every gradient once), so it is a
larger share of a shorter step: the forward pass of large takes 55 ms under FSDP2
against 24 ms under DDP at 4 sequences. One run of each, so the 34% in particular needs
a repeat before it is quoted.

Also clean, from the same two GPUs: DDP on 2 GPUs gave 1.78 times the single-GPU
throughput for large (95,236 against 53,509) and 1.77 times for XL, 89% efficiency.

**F3.8 Checkpoints of a 774M-parameter model.**

| | Size | Files | Write time |
|---|---|---|---|
| DDP (rank 0 writes the whole model) | 9.29 GB | 8 | 23.7 s |
| FSDP2 (each rank writes its shards) | 9.30 GB | 11 | 21.9 s |

Both are 12 bytes per parameter: weights and two running averages, no gradients. The
FSDP2 checkpoint is four files of 2.32 GB, one per rank, plus a 1 MB index. Writing in
parallel from four ranks was only 8% faster than one rank writing everything, so the
shared file system, not the writer, sets the speed here (about 400 MB per second,
including the checksum pass over every file).

**F4.8 Drill 2 end to end: the job script stops, resubmits and resumes on its own
(jobs 17675339 and 17675620; P4.2 holds).** A 12,000-step run of the 30M model on 2
GPUs. After 2,500 steps a helper sent USR1 to the job's batch shell, which is what
Slurm does 10 minutes before a time limit. Files: `results/m4/preempt/`.

| Time | Event |
|---|---|
| 02:52:40 | Job 17675339 starts on node `atl1-1-02-012-2-0` |
| 02:54:25 | Batch shell receives USR1; submits continuation 17675620; forwards the signal |
| 02:54:25 | Both ranks log the signal; they agree to stop at step 2,547 and save |
| 02:54:27 | Ranks exit with code 75; the job script logs "handed off to job 17675620" |
| 03:42:27 | Continuation starts, on a different node (`atl1-1-02-014-9-0`) |
| 03:42:27 | "resumed from step_00002547", nothing rejected, 0 steps lost |
| 03:48:36 | Step 12,000 reached; exit 0; no further resubmission |

- From signal to exit took 2 seconds: one step to spread the stop flag, 1.1 s to write
  the checkpoint.
- Nothing was done by hand between 02:54 and 03:48. The 48 minutes in between are queue
  wait, which is what preemption on a low-priority queue really costs.
- The trace has every logged step exactly once, with an extra entry at 2,547 where the
  run stopped. Final loss 1.262 after 12,000 steps.
- The continuation ran on a different node from the original. Nothing in a checkpoint
  refers to a node, so that needed no handling.

**M4 is closed** with tag `m4-drills`.

| Prediction | Result |
|---|---|
| P4.1 one dead rank: hang without the flag; quick end with it; torchrun TERM then KILL after 30 s | Hang and torchrun hold; "within seconds" was wrong, it is 31 s (F4.1) |
| P4.2 stop signal: same step on all ranks, one checkpoint, exit 75, continuation resumes | Holds, in the allocation and end to end (F4.2, F4.8) |
| P4.3 a kill inside a checkpoint write leaves a complete earlier one | Holds at all five points (F4.3) |
| P4.4 a flipped byte is detected and the previous checkpoint is loaded | Holds, for DDP and FSDP2 files (F4.4) |
| P4.5 kill and resume is bit-identical | Holds with the repeatable model, DDP and FSDP2 (F4.5) |

GPU time used by M4: 19 minutes of two H200s for the drills, 8 minutes of two for F4.8.

## 2026-12-26: M5 part 1, resume on fewer GPUs and `torch.compile` (job 17675461)

4 x H200 on node `atl1-1-02-012-23-0`. Submitted 02:48, started 18:38: a wait of 15 h
50 min for a 45-minute request, the longest of the project. Ran 7 min 27 s; all 11 runs
ended as expected. Plan: `configs/sessions/m5.yaml`. Files: `results/m5/h200/`.

**F5.1 A checkpoint saved on 4 GPUs resumes on 2, and the first step after it agrees
with the 4-GPU run to 3e-8 (P5.1 holds).** 30M model, FSDP2, repeatable settings, 64
sequences per step in both layouts (16 x 4 and 32 x 2), so every step sees the same
sequences. The 4-GPU run was killed at step 150 and resumed on 2 GPUs from the step-100
checkpoint (`resumes.jsonl`: `saved_world` 4, `world` 2, nothing rejected, 50 steps
lost, 44.6 s of downtime).

| Steps after the resume | Largest relative loss difference from the straight 4-GPU run |
|---|---|
| 101 (the first) | 2.7e-8 |
| 101 to 110 | 1.9e-5 |
| 101 to 150 | 6.3e-4 |
| 151 to 200 | 5.1e-3 |

- Step 101 shows the load was exact: weights and optimizer state arrived whole from
  four shard files into two shards. The 2.7e-8 is the rounding difference between
  averaging four partial means and two.
- The difference then grows about tenfold every 20 steps. That is training amplifying
  rounding noise, the same growth as in F1.9, not an error in the resume.
- A reference: two runs that never stop, one on 4 GPUs and one on 2, differ by 7e-7 at
  step 1 and 3.7e-3 over 200 steps. The resumed run is no further from the 4-GPU run
  than that.
- `rng_restored` is false. The saved random-generator states are per rank and are not
  reused when the rank count changes. It has no effect here because batches are chosen
  from (seed, step) and dropout is 0. With dropout on, the masks after the resume would
  differ from a straight run.
- DDP: the same drill loaded and continued (step 100 to 101 without a jump in the
  loss). I did not run a straight 4-GPU DDP reference, so there is no number for it.
  DDP and FSDP2 runs with the same seed are themselves 1.3e-3 apart by step 99.

**F5.2 `torch.compile` gave 88% more tokens per second, not 10 to 30% (P5.2 fails, in
the good direction).** GPT-2 (124M), one H200, 16 x 1,024 tokens, bfloat16, two runs
each, alternating.

| | Tokens per second | Step | Forward | Backward | Peak memory |
|---|---|---|---|---|---|
| Not compiled | 206,908 and 207,184 | 79.1 ms | 28.6 ms | 47.4 ms | 17.15 GB |
| Compiled | 388,791 and 390,267 | 42.0 ms | 12.8 ms | 26.2 ms | 10.62 GB |

- The two runs of each kind agree to 0.4%, so the 1.88x is not noise.
- Peak memory fell by 38% as well. Both effects point the same way: the compiler merges
  chains of small operations into single kernels, so fewer intermediate tensors are
  written and kept for the backward pass. I did not profile which operations, so that
  is an explanation, not a measurement.
- Cost: the first compiled run spent about 33 s compiling (45.8 s of training time
  against 12.6 s of steps). The second spent about 4 s, because the generated code was
  cached on disk. At 37 ms saved per step, 33 s is repaid after about 900 steps.
- Final losses after 300 steps: 3.196 and 3.194 without, 3.194 and 3.190 with. The
  spread within each pair is as large as the difference between pairs.
- Why my prediction was low: I took the usual figure quoted for models already running
  near the hardware's limit. This model's step at 16 sequences has a large share of
  small operations (LayerNorm, GELU, residual adds), which is where merging pays.

**F5.3 Compiled, with DDP on 4 GPUs: it works, and one hot GPU again set the pace.**
918,779 tokens per second, 59% of four times the compiled single-GPU rate. Forward pass
per rank: 11.6, 19.6, 11.6 and 11.4 ms. GPU 1 was at 73 to 82 C before the runs of this
job while idle (the others 28 to 55 C), and is the slow rank. So this is not a scaling
number for compiled DDP; the instrumented M2 rerun (job 17675711, same node) is the
place to separate heat from communication.

## 2026-12-26: M2 scaling, instrumented rerun (job 17675711)

4 x H200 on node `atl1-1-02-012-23-0`. Submitted 02:58, started 18:46 (15 h 48 min in
the queue), ran 18 min 35 s. 38 of 46 runs exited 0; 8 failed on a bug of mine (F2.5),
so Slurm records the job as FAILED. Plan: `configs/sessions/m2b.yaml`. Files:
`results/m2/h200b/`, summary in `report.json` from `python -m til.bench.m2b_report`.
Every run has `gpu_telemetry.csv` (each GPU's temperature, power, clock and throttle
flags once a second) and a timing file per rank.

**F2.4 One GPU of the node was thermally throttled, and it sets the speed of every
group it is in.** The 30M model, 64 sequences, each GPU alone:

| GPU | Tokens per second | Temperature | Clock | Power | Thermal-slowdown flag |
|---|---|---|---|---|---|
| 0 | 478,631 | 43 C | 1,965 MHz | 551 W | no |
| 1 | 374,659 | 87 C | 1,350 MHz | 344 W | yes |
| 2 | 477,550 | 66 C | 1,942 MHz | 552 W | no |
| 3 | 482,343 | 43 C | 1,980 MHz | 530 W | no |

- GPU 1 is 22% slower than the other three, which agree with each other to 1%. The
  driver reports "software thermal slowdown" (flag 0x20) for it and holds its clock and
  power down. It was already at 58 to 82 C while idle at the start of jobs on this
  node, so this is the node's cooling, not my load.
- 66 C (GPU 2) costs nothing. The slowdown starts somewhere between 66 and 87 C.
- The throttling is not steady. Across the runs of this job GPU 1's clock was anywhere
  from 840 to 1,350 MHz, so the same 4-GPU configuration gave 553,628 and 725,989
  tokens per second in two runs minutes apart.

What it does to DDP, GPT-2 124M at 16 sequences per GPU, GPUs 0 and 1:

| | GPU 0 (cool) | GPU 1 (hot) |
|---|---|---|
| Forward | 27 ms | 39 ms |
| Backward, including the gradient exchange | 76 ms | 64 ms |
| Whole step | 105 ms | 105 ms |

GPU 0 finishes its own work in about 75 ms (it takes 79 ms per step alone) and then
waits inside the gradient exchange for GPU 1. The step is as long as the hot GPU needs.
So the "75% efficiency at 2 GPUs" of this job, and the 59 to 74% of the first M2 job,
measure a slow GPU, not DDP.

Numbers from this job, all of which include GPU 1 and are therefore lower bounds:

| Configuration | 1 GPU | 2 GPUs (0, 1) | 4 GPUs |
|---|---|---|---|
| 124M, weak (16 per GPU) | 207,214 | 311,777 (75%) | 540,941 (65%) |
| 124M, strong (64 in total) | 222,581 | 313,842 (71%) | 540,941 (61%) |
| 355M, weak (8 per GPU) | 96,872 | 156,672 (81%) | 268,448 (69%) |
| 355M, strong (32 in total) | 105,668 | 152,211 (72%) | 268,448 (64%) |
| 30M, weak (64 per GPU) | 478,631 | | 1,330,632 (69%) |

The 1-GPU baseline is the same on GPU 0 and GPU 2 to 0.2%, and repeats to 0.2%, so the
baselines are sound. A clean measurement exists from the M3 job (F3.7): on two cool
GPUs, DDP gave 89% for GPT-2 large and XL.

**F2.5 Mistake: 2-rank runs on GPUs 2 and 3 crashed.** To avoid whichever GPUs were
hot, the plan placed 2-rank runs on GPUs 2 and 3 with `TIL_GPU_OFFSET=2`. All 8 failed
when DDP was created: `RuntimeError: Expected tensor on cuda:1 but found tensor on
cuda:3`. The communication library had bound rank 1 to GPU 1 (GPU = local rank) while
the model was on GPU 3. One-rank runs with an offset worked, because they create no
process group, and that was the only case I had tried; the Mac cannot test it. Two
fixes: the process group is now told its GPU when an offset is used, and a new option
`TIL_VISIBLE_GPUS` narrows the GPU list before CUDA starts, which needs no co-operation
from the library. Cost: the clean 2-GPU numbers this job was submitted for, after a
16-hour wait.

**F2.6 Third run submitted (job 17704009, `configs/sessions/m2c.yaml`).** It runs every
pair and every triple of the four GPUs, so whichever GPU is hot, there are 2-GPU and
3-GPU runs without it, and the telemetry says which those are. P2.3 to P2.5 stay open
until it finishes.

## 2026-12-26: M5 part 2, two nodes, first attempt (job 17675462): failed

2 nodes x 2 H200 (`atl1-1-02-012-2-0` and `atl1-1-03-019-14-0`). Submitted 02:48,
started 22:00 (19 h 12 min in the queue), ran 13 min 23 s. Files: `results/m5/nodes/`.

**F5.4 Mistake: every run that spanned both nodes failed while the ranks were
connecting.** The three one-node runs worked. All five two-node runs ended after about
145 s with:

    RuntimeError: Failed to initialize NCCL communicator ...
    NCCL Last Error: ncclOsSocketPollConnect: connect to 172.27.71.174<33139>
    returned No route to host, exceeded error retry count after 35 attempts

What happened, in order:

1. The first contact between ranks (the "rendezvous": rank 0 listens on an address, the
   others connect) worked. It uses the address Slurm gives for the launching node.
2. NCCL, the library that then carries the gradients, opens its own connections, and
   chooses a network interface for them itself. It chose an InfiniBand address
   (172.27.71.174). The nodes' host names resolve to a different network
   (172.27.150.121 and 172.27.150.137).
3. The other node could not reach that address, and NCCL gave up after 35 tries.

So two networks connect these nodes, and only one of them was usable for this. I had
never run across two nodes (M0 to M4 are all single-node), and nothing on one node
exercises this path: on one node NCCL does not use the network at all.

Fix: on a multi-node step, `til/dist.py` now finds the interface that carries the
node's own host address and names it in `NCCL_SOCKET_IFNAME` before the process group
is created, and prints every interface it saw. It is untested until the next job. The
plan was resubmitted to `results/m5/nodes2`, with NCCL's own log switched on and a
150 s limit on the two-node runs.

What this job did measure, on one node: GPT-2 124M, 207k tokens per second on one GPU
and DDP on two GPUs as listed in `results/m5/nodes/`.

## 2026-12-26: M2 scaling, third run, on a healthy node (job 17704009)

4 x H200 on node `atl1-1-03-019-14-0`. Waited 2 h 58 min, ran 25 min 17 s; all 63 runs
exited 0. Plan: `configs/sessions/m2c.yaml`. Files: `results/m2/h200c/`, summary in
`report.json` from `python -m til.bench.m2c_report`. No GPU reported thermal slowdown
in any run (45 to 65 C, clocks 1,770 to 1,980 MHz), so every run counts as clean. Each
2-GPU number is the median over all six pairs of GPUs, each 3-GPU number over all four
triples, each 4-GPU number over two runs.

**F2.7 DDP scaling on GPUs that are all healthy.** Tokens per second, with efficiency
(tokens per second over N times the 1-GPU figure):

| Configuration | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
|---|---|---|---|---|
| 124M, weak (16 sequences per GPU) | 211,193 | 397,362 (94%) | 589,839 (93%) | 780,212 (92%) |
| 124M, strong (48 sequences in total) | 223,568 | 409,677 (92%) | 589,798 (88%) | 753,304 (84%) |
| 30M, weak (64 sequences per GPU) | 482,490 | 932,512 (97%) | 1,387,484 (96%) | 1,841,357 (95%) |

- Spread: the six pairs differ by at most 1.8% and the two 4-GPU runs by 0.2%. Which
  GPUs are used does not matter on this node.
- Against the earlier jobs: the same 124M weak configuration gave 65% on the node with
  the throttled GPU (F2.4) and 67% in the first job (F2.3). The method did not change;
  the node did.

**F2.8 Where the missing 8% goes (124M, weak, 4 GPUs).** A step takes 77.4 ms on one
GPU and 84.0 ms on four.

| Run | Step | Tokens per second |
|---|---|---|
| 1 GPU | 77.4 ms | 211,193 |
| 4 GPUs, gradient exchange off | 79.9 ms | 820,113 |
| 4 GPUs, DDP | 84.0 ms | 780,212 |

- The gradient exchange costs 4.1 ms per step, 5% (it shows up in the backward pass:
  52 ms against 47 ms). For 124M parameters that is 498 MB of 32-bit gradients reduced
  across four GPUs over NVLink.
- Another 2.5 ms, 3%, is there even with the exchange off. Four processes share one
  node's CPUs, memory and power, and each step still does one small all-reduce for the
  loss and stop flag.
- For the 30M model the exchange costs 1.4 ms of a 71 ms step, 2%.

**F2.9 Strong scaling is lower because the work per GPU shrinks, not because DDP costs
more.** At 4 GPUs each GPU gets 12 sequences and the step is 65.2 ms; at 1 GPU, 48
sequences take 220 ms, which is 55 ms per 12 sequences. So a GPU given a quarter of the
batch does not finish in a quarter of the time (fixed costs per step, and a large batch
uses the GPU better: 223,568 tokens per second at 48 sequences against 211,193 at 16),
and the 4 ms exchange is a larger share of a 65 ms step than of an 84 ms one.

**F2.10 Verdicts.**

| Prediction | Result |
|---|---|
| P2.3 weak efficiency at 4 GPUs is 90 to 97% for 124M and 355M | Holds for 124M (92%). 355M: only measured with a throttled GPU; job 17711382 is the clean run |
| P2.4 strong efficiency at 4 GPUs is 75 to 90% for 124M, higher for 355M | Holds for 124M (84%). 355M: same |
| P2.5 the 30M model is below 70% at 4 GPUs | Fails: 95%. See below |

Why P2.5 was wrong: I reasoned that a small model has a short step, so fixed
communication costs dominate. But at 64 sequences of 1,024 tokens the 30M model's step
is 68 ms, nearly as long as the 124M model's at 16 sequences, and its gradients are a
quarter the size, so the exchange is cheaper (1.4 ms). What decides efficiency is the
ratio of exchange time to step time, and I had only thought about the denominator.
The first two jobs "confirmed" the prediction with 50% and 69%, both artefacts of a
throttled GPU. A wrong prediction that bad data agrees with is the most dangerous kind.

The offset fix of F2.5 is confirmed: `fix_offset2_n2` (2 ranks on GPUs 2 and 3 by
`TIL_GPU_OFFSET=2`) ran and matched the other pairs (393,117 tokens per second).

## 2026-12-26: M5 part 2, two nodes, second attempt (job 17710658): failed differently

2 nodes x 2 H200 (`atl1-1-02-012-2-0`, `atl1-1-02-012-23-0`). Started 38 s after
submission, ran 2 min. Files: `results/m5/nodes2/`.

**F5.5 The interface fix worked; two more mistakes were behind it.** NCCL's log shows
it connecting over the Ethernet interface as intended (`Bootstrap: Using
eno12399np0:172.27.150.121`) and then choosing InfiniBand for the data (`Using network
IB`, five `mlx5` devices). So F5.4 is fixed. Each node has one Ethernet interface, four
InfiniBand ones and a Docker bridge.

1. *2 ranks, one per node:* `RuntimeError: Expected tensor on cuda:1 but found tensor on
   cuda:0`. The same error as F2.5, from the same cause: the process group assumes that
   rank r uses GPU r. Rank 1 is alone on the second node and uses that node's GPU 0. I
   had fixed this only for the GPU-offset case. The process group is now always told
   its GPU.
2. *4 ranks:* `Multiple Ranks are using the same GPU`. Slurm had placed three ranks on
   one node and one on the other, although the step asked for two per node. The job was
   submitted with 4 tasks over 2 nodes and no tasks-per-node, and Slurm allocated CPUs
   for 3 + 1 (24 and 8 CPUs). `submit.sh` now passes `--ntasks-per-node` for multi-node
   jobs.

Third attempt: job 17711375, to `results/m5/nodes3`. Three failures for one experiment
is the cost of having no way to test multi-node code except in the queue.

## 2026-12-27: M2 scaling for the 355M model (job 17711382), and M2 closed

4 x H200 on node `atl1-1-03-019-14-0`, the same healthy node as job 17704009. Ran
10 min 10 s; all 23 runs exited 0 and no GPU reported thermal slowdown. Plan:
`configs/sessions/m2d.yaml`. Files: `results/m2/h200d/`, summary in `report.json` from
`python -m til.bench.m2c_report results/m2/h200d`. 2-GPU numbers are medians over three
pairs, 3-GPU over two triples, 4-GPU over two runs.

**F2.11 The 355M model scales a little worse than the 124M model, not better.**

| Configuration | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
|---|---|---|---|---|
| 355M, weak (8 sequences per GPU) | 99,173 | 178,297 (90%) | 263,195 (88%) | 350,157 (88%) |
| 355M, strong (24 sequences in total) | 107,535 | 190,292 (88%) | 263,774 (82%) | 326,110 (76%) |

Where the time goes at 4 GPUs, weak:

| Run | Step | Tokens per second |
|---|---|---|
| 1 GPU | 82.6 ms | 99,173 |
| 4 GPUs, gradient exchange off | 84.1 ms | 389,648 |
| 4 GPUs, DDP | 93.6 ms | 350,157 |

- The gradient exchange costs 9.5 ms per step, 10%, against 4.1 ms (5%) for the 124M
  model. The gradients are 1.42 GB against 0.50 GB, 2.85 times larger, and the exchange
  takes 2.3 times longer. The step, though, is about as long as the 124M model's (8
  sequences against 16), so the exchange is a larger share.
- This is the same rule as F2.10: efficiency is set by exchange time over step time.
  A bigger model raises the numerator. It only scales better if the batch per GPU is
  large enough to raise the denominator more, and at 8 sequences it is not.
- Strong scaling at 4 GPUs leaves 6 sequences per GPU. The step is 75.4 ms, where a
  quarter of the 1-GPU step would be 57 ms (F2.9 again, with a larger exchange).

**F2.12 Final M2 verdicts.**

| Prediction | Result |
|---|---|
| P2.3 weak efficiency at 4 GPUs is 90 to 97% for 124M and 355M | Holds for 124M (92%). Fails narrowly for 355M (88%) |
| P2.4 strong efficiency at 4 GPUs is 75 to 90% for 124M, higher for 355M | Holds for 124M (84%). The "higher for 355M" part fails: 76% |
| P2.5 the 30M model is below 70% at 4 GPUs | Fails: 95% (F2.10) |

I expected larger models to scale better because their steps are longer. On these
batch sizes they are not longer, and their gradients are bigger. M2 is closed.

## 2026-12-27: M5 part 2, two nodes, third attempt (job 17711375): hung

2 nodes x 2 H200 (`atl1-1-02-012-2-0`, `atl1-1-02-014-9-0`). Ran 19 min 55 s, of which
19 min 29 s was one hung step. Files: `results/m5/nodes3/`.

**F5.6 A one-node step hung because the ranks were told to meet on the wrong node.**
`n1_one_node` ran (212,047 tokens per second). `n2_one_node`, 2 ranks on one node, the
step that had worked in both earlier attempts, printed nothing for 1,169 s until the
job's time limit.

- Cause: the ranks find each other at an address where rank 0 listens. I had set that
  address to the node that ran `srun`, assuming rank 0 is always there. This time Slurm
  placed the one-node step on the *second* node of the job (the log names
  `atl1-1-02-014-9-0`), so rank 1 kept trying an address on the first node where
  nothing listened, with a 30-minute timeout. Earlier jobs had put such steps on the
  first node, which is why this never showed. The new `--ntasks-per-node` of F5.5 is
  the likely reason the placement changed.
- Fix: `til/dist.py` `rank0_host()` takes the first node of the step itself
  (`SLURM_STEP_NODELIST`), and every rank now prints where it is and where it will meet
  the others. Every step of the plan has a 150 s limit, so no single hang can use up
  the job again.
- Mishap: at the time limit the job script did what M4 built it to do. It caught the
  warning signal and submitted a continuation (17712706), which would have hung the
  same way. I cancelled it by ID before it started.

Fourth attempt: job 17717516, to `results/m5/nodes4`.

## 2026-12-27: M5 part 2, two nodes, fourth attempt (job 17717516): three new failures

2 nodes x 2 H200 (`atl1-1-02-014-9-0`, `atl1-1-03-018-14-0`, in different racks).
Waited 35 min, ran 7 min 45 s. Files: `results/m5/nodes4/`. Of eight steps one
succeeded.

**F5.7 The meeting-address fix was still a guess, the two nodes' network cards did not
match, and Slurm itself dropped five steps.**

1. *Five steps never started:* `srun: error: Unable to confirm allocation for job
   17717516: Socket timed out on send/recv operation`, each after 10 s. The Slurm
   controller did not answer. (My SSH connection to the cluster also dropped for over
   30 minutes around this time.) Not caused by the project, and nothing in it to fix.
2. *`n2_one_node_again` ran, at 312,710 tokens per second where 400,000 is normal.* The
   F5.6 fix worked here: both ranks print the same, correct meeting address. The low
   figure is data loading, 19 ms of a 101 ms step. The session warms the file cache
   only on the node its script runs on, and this step ran on the other node. This is
   F1.2 again, on a second node. The plan now starts with a step that reads the data
   files on both nodes (`til/bench/warm.py`).
3. *`n2_two_nodes_again`, one rank per node:* `NCCL WARN NET/IB : Remote RoCE device is
   incompatible with the local [2]mlx5_2:1/IB`. NCCL pairs network card i on one node
   with card i on the other. The third card is InfiniBand on one of these nodes and
   Ethernet carrying the same protocol (RoCE) on the other. The two nodes of attempt 2
   were in the same rack and had matching cards. Fix: `til/dist.py`
   `pick_ib_devices()` reads each card's link type from `/sys/class/infiniband` and
   offers NCCL only the active InfiniBand ones.
4. *`n4_two_nodes_30m` hung for the 150 s limit.* Ranks 0 and 1 were on the *second*
   node in the job's list, and my F5.6 fix had assumed rank 0 is on the first node of
   the step. So F5.6 replaced one guess about Slurm's placement with another. Fix:
   no guess at all. Rank 0 writes its host name to a file on the shared file system
   and the other ranks read it (`rank0_host`).

The 150 s limit from F5.6 did its job: the hang cost 195 s, not the whole allocation.

Fifth attempt: job 17738118, to `results/m5/nodes5`. Its plan adds two steps that make
NCCL use plain TCP sockets over Ethernet, as a fallback if InfiniBand fails again and
as a measurement of what InfiniBand is worth if it works.

## 2026-12-28: M5 part 2, two nodes, fifth attempt (job 17738118): it ran

2 nodes x 2 H200 (`atl1-1-02-012-23-0`, `atl1-1-03-019-14-0`, different racks). Waited
25 h 47 min, the longest wait of the project; ran 15 min 39 s. Files:
`results/m5/nodes5/`. All eleven steps started. Nine finished. The two that used plain
sockets were working but too slow for the 150 s limit, which is why Slurm lists the job
as failed. 124M model, 16 sequences per GPU, unless stated.

**F5.8 Training across two nodes works, and the kind of network decides everything.**
The three fixes of F5.7 held: the ranks met through the shared file wherever Slurm put
rank 0, and NCCL was offered five InfiniBand cards on one node and four on the other
and connected (`Using network IB`, channels `via NET/IB/0/GDRDMA`: data goes from GPU
memory to the network card directly).

| Run | Step | Tokens per second |
|---|---|---|
| 2 GPUs, one node, NVLink (healthy node) | 82.6 ms | 396,888 |
| 2 GPUs, one per node, InfiniBand | 152 and 200 ms | 215,318 and 164,266 |
| 2 GPUs, one per node, TCP sockets over Ethernet | 4,127 ms | 7,940 |
| 4 GPUs, one node, NVLink (F2.7, another job) | 84.0 ms | 780,212 |
| 4 GPUs, two per node, InfiniBand | 197 ms | 341,867 |
| 4 GPUs, two per node, TCP sockets over Ethernet | 5,883 ms | 11,140 |
| 4 GPUs, two per node, InfiniBand, 30M model, 64 sequences | 181 ms | 732,878 |
| 4 GPUs, two per node, InfiniBand, FSDP2 | 286 ms | 231,013 |

- *P5.3 holds:* 2 nodes x 2 GPUs took 197 ms per step against 84 ms for 4 GPUs on one
  node. But see the next point before quoting the size of the gap.
- *The InfiniBand numbers are not clean.* The job's first node is the one from F2.4,
  and its GPU 0 was thermally throttled again (86 to 89 C, clock down to 345 to 1,320
  MHz; alone it gave 160,392 tokens per second where 212,000 is normal). Rank 0 ran on
  it in every two-node step. Its forward pass took 36 to 56 ms where the healthy ranks
  took 27 ms, and they waited for it. So each InfiniBand step is network cost plus an
  unknown amount of throttling. A rough separation for the first 2-GPU run: the
  throttled GPU alone, at about the same clock, takes 102 ms per step, and the
  two-node step is 152 ms, so the exchange over InfiniBand costs on the order of 50
  ms for 498 MB of gradients, against about 5 ms over NVLink. That is an estimate from
  two runs with a drifting GPU, not a measurement.
- *The socket numbers are clean, and they are the finding.* With multi-second steps
  the GPU cooled and rank 0's forward pass was 27.3 ms, the healthy figure. The
  gradient exchange took 4,095 ms of a 4,127 ms step: 99% of the time is network.
  498 MB each way in about 4 s is roughly 1 gigabit per second, the speed of the
  nodes' Ethernet. Training was 50 times slower than on one node. The same code, same
  GPUs and same model differ by a factor of 27 between the two networks.
- *The 30M model* crosses nodes better, as F2.10 predicts: its gradients are a quarter
  the size, and it reached 732,878 tokens per second (one node: 1,841,357), even with
  the throttled GPU.
- *FSDP2 across nodes* was slower than DDP (286 against 197 ms). It moves weights as
  well as gradients over the network: each block's weights are gathered twice per step.
- The warm-up step worked: data loading was 0.4 ms on both nodes. One 2-GPU one-node
  run landed on the healthy node (396,888) and the repeat on the throttled one
  (162,831), which shows again that a session cannot assume where a step runs.

What I would do with another allocation: check GPU health first and put rank 0
elsewhere, to get a clean InfiniBand figure. I am not resubmitting. The wait was 26
hours, the question (is crossing nodes slower, and why) is answered, and the size of
the InfiniBand cost is bracketed.

**F5.9 M5 verdicts.**

| Prediction | Result |
|---|---|
| P5.1 resume on a different GPU count matches to about 1e-3, not bit for bit | Holds (F5.1) |
| P5.2 `torch.compile` gives 10 to 30% | Fails in the good direction: 88% (F5.2) |
| P5.3 2 nodes x 2 GPUs is slower per step than 4 GPUs on one node | Holds: 197 against 84 ms, part of it a throttled GPU (F5.8) |

M5 is closed, and with it the project. Two-node training took five submissions and
about 47 hours of queue time for under an hour of running. The causes, in order: an
unreachable network interface (F5.4), a wrong GPU assignment and an uneven task
placement (F5.5), a wrong meeting address (F5.6), the same again plus mismatched
network cards (F5.7). None could be reproduced on one node.

## 2026-12-28: after the project, continuous integration on Linux

The repository gained a CPU-only test run on GitHub's Linux machines
(`.github/workflows/ci.yml`). Until now the tests had only run on a Mac.

**F6.1 On Linux the CPU backend notices a dead peer; two tests had assumed it does
not.** 24 of 26 tests passed on the first run. The two failures both kill one of two
ranks and expect the survivor to hang in the next collective. On the Mac it does. On
Linux, gloo (the CPU backend, over local TCP) is told the connection was reset, the
survivor raises `Connection reset by peer`, and the run ends by itself with the dead
rank's exit code, 137.

- This does not change F4.1. On GPUs the backend is NCCL, and there the survivor hung
  for 119 s until the drill's own limit. Whether a survivor hangs or fails depends on
  the backend and the operating system, which is one more reason the launcher has to
  end the job and not rely on the ranks noticing.
- The tests were asserting the Mac's behaviour. The hang test now accepts both
  endings and asserts the run never finishes its steps. The session test expects its dead-peer step
  to hang on a Mac and to fail on Linux. (My first fix removed the kill and let a
  healthy run reach its time limit. That failed too: a healthy run handles the stop
  signal, saves, and exits with the "resubmit me" code, which is correct behaviour and
  not a hang.)
- Lesson: tests that had only ever run on one machine were describing that machine.
