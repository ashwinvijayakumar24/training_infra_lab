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

**F0.9 The free queue's limits, from `sacctmgr`:** priority 0, 8-hour time limit, at most
50 submitted jobs per user, preemptible with a 1-hour grace time.

**F0.10 Mishap: `git push` to the cluster over SSH hung.** Pushing to a non-bare checkout
on the cluster (with `receive.denyCurrentBranch updateInstead`) stalled in
`git-receive-pack` for two minutes with no output and was killed. Cause not investigated.
The code is copied with `rsync` instead, including `.git`, so the cluster checkout still
reports the commit it runs.
