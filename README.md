# Training Infrastructure Lab

[![CI](https://github.com/ashwinvijayakumar24/training_infra_lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/training_infra_lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

A GPT trained from scratch, built to learn how distributed training works and
where its time, memory and failures come from. It starts as a single-GPU
trainer and grows: data-parallel training on 1, 2 and 4 GPUs (PyTorch DDP),
sharded training (FSDP2), checkpoints that survive being killed mid-write, a
job that resubmits itself when the cluster preempts it, and training across two
nodes.

I ran it on NVIDIA H200 GPUs on a shared Slurm cluster. Every experiment had a
prediction written down before the run. Seven of the predictions were wrong, and
much of the work here is finding out why.

**Short on time?** Read the [results](#results), then [the bugs](#bugs-worth-reading-about).
**Want the full story?** Read the [write-up](docs/WRITEUP.md).

## Results

Each row links to its evidence. Most numbers are single runs on a preemptible
cluster queue; see [limits](#limits).

| What I built or measured | What it showed | Evidence |
|---|---|---|
| Three ways to time a step | A plain wall clock put 85% of the step on the line that reads the loss. The real split is 26 ms forward, 39 ms backward | [F1.1](docs/FINDINGS.md), [runs](results/m1/h200) |
| DDP gradient check | The 4-GPU gradient matches one large batch to 1e-5. Three ordinary mistakes each break it by 5%, silently | [F2.1, F2.2](docs/FINDINGS.md), [runs](results/m2/h200) |
| DDP scaling on 4 GPUs | 92% efficiency for a 124M model with a fixed batch per GPU, 84% with a fixed total batch | [F2.7](docs/FINDINGS.md), [report](results/m2/h200c/report.json) |
| FSDP2 against DDP | Memory held per GPU falls from 16 bytes per parameter to 16/N. For a 1.56B model on 4 GPUs, peak memory fell by 19.8 GB per GPU | [F3.2, F3.3](docs/FINDINGS.md), [report](results/m3/h200/report.json) |
| Atomic, checksummed checkpoints | Killed at five points inside a write, and with one bit flipped, a restart always found a valid checkpoint | [F4.3, F4.4](docs/FINDINGS.md), [runs](results/m4/h200) |
| Exact resume | Killed at step 150 and resumed from step 100, the run matched an uninterrupted one to the last bit over 200 steps, with DDP and with FSDP2 | [F1.12, F4.5](docs/FINDINGS.md) |
| Self-resubmitting job | Preempted at step 2,547 of 12,000, it stopped, requeued itself, resumed on another node and lost no steps | [F4.8](docs/FINDINGS.md), [runs](results/m4/preempt) |
| Resume on fewer GPUs | A checkpoint from 4 GPUs resumed on 2; the first step agreed to 2.7e-8 | [F5.1](docs/FINDINGS.md), [runs](results/m5/h200) |
| `torch.compile` | 1.88× the tokens per second and 38% less peak memory, for 33 s of compile time | [F5.2](docs/FINDINGS.md) |
| Two nodes | Works over InfiniBand. Over the nodes' 1-gigabit Ethernet the same job is 50× slower | [F5.8](docs/FINDINGS.md), [runs](results/m5/nodes5) |

*Efficiency* is tokens per second on N GPUs divided by N times the 1-GPU figure.
Sequences are 1,024 tokens of TinyStories. "124M", "355M" and so on are parameter
counts.

### Timing: the wall clock blames the wrong line

A call to the GPU returns as soon as the work is queued, not when it is done. A
plain timer therefore measures queueing, and the real time lands on whichever
line first needs a result back. Waiting for the GPU at the edge of each section
gives the true split, at a cost of 1.5% of throughput.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/timing_dark.svg">
  <img alt="Milliseconds per step by section. Forward: 2.4 by wall clock, 26.4 synchronised. Backward: 4.0 and 39.3. Loss read: 58.3 and 0.04." src="docs/figures/timing_light.svg">
</picture>

### Scaling: what decides DDP efficiency

Efficiency is set by the time to exchange gradients divided by the time of a
step. The exchange costs 4.1 ms of an 84 ms step for the 124M model (5%), and
9.5 ms of a 94 ms step for the 355M model (10%), because its gradients are 2.85
times larger. I had predicted the opposite order: that the small model would
scale worst and the large one best.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/scaling_dark.svg">
  <img alt="Scaling efficiency on 4 GPUs. 30M model weak 95%. 124M model weak 92%, strong 84%. 355M model weak 88%, strong 76%." src="docs/figures/scaling_light.svg">
</picture>

### One hot GPU sets the pace for all four

The first two scaling jobs gave 65 to 67%. One GPU on that node was thermally
throttled and ran 22% slower. Every step ends in an exchange that waits for the
slowest GPU, so all four ran at its speed. The same configuration on a healthy
node gave 92%. Every run now records each GPU's temperature, clock and throttle
reason.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/throttle_dark.svg">
  <img alt="Weak scaling efficiency on 4 GPUs for the 124M model. Node with one hot GPU 65%. Node with four healthy GPUs 92%." src="docs/figures/throttle_light.svg">
</picture>

### FSDP2: what it shards and what it does not

FSDP2 cuts the weights, the gradients and the optimizer's running averages into
N parts, one per GPU. It does not shard activations, so the saving is the same
at every batch size: it helps when the model is too large for the GPU, not when
the batch is. On two cool GPUs it was 3 to 8% slower than DDP at 8 sequences per
GPU and 11 to 34% slower at 4.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fsdp_memory_dark.svg">
  <img alt="Bytes per parameter held on each GPU between steps. One GPU 16. DDP default 20. DDP with bucket view 16. FSDP2 on 2 GPUs 8. FSDP2 on 4 GPUs 4." src="docs/figures/fsdp_memory_light.svg">
</picture>

### Two nodes: the link decides everything

Between nodes, the gradient exchange leaves NVLink for the network. Over the
nodes' Ethernet, 99% of every step was the exchange. The InfiniBand figure
includes a throttled GPU, so it brackets the cost and does not measure it; my
estimate is about 50 ms per exchange against 5 ms over NVLink.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/network_dark.svg">
  <img alt="Step time for DDP on 2 GPUs. NVLink on one node 83 ms. InfiniBand across two nodes 152 ms with one GPU throttled. Ethernet sockets across two nodes 4,127 ms." src="docs/figures/network_light.svg">
</picture>

### Failure: why one dead process ends the whole job

The gradient exchange returns only when every process has contributed. A dead
process never does, and the survivors are not told. They wait inside a C library
call, where they cannot even handle a polite stop signal.

| Launcher | After one of two processes was killed |
|---|---|
| `srun`, cluster default | The survivor hung, holding its GPU, until a 119 s limit I had set |
| `srun --kill-on-bad-exit=1` | Slurm killed the survivor after 30.7 s |
| `torchrun` | Killed the survivor after 31.1 s |

A crash cost 39 to 49 s plus the steps since the last checkpoint. A planned
stop, where the processes agree on a stop step through a flag carried in an
exchange they already do, cost 9 to 10 s and no steps
([F4.1, F4.2, F4.6](docs/FINDINGS.md)).

### What did not go as predicted

- **The small model scaled best, not worst.** Predicted under 70% for the 30M
  model on 4 GPUs; measured 95%. Two bad runs had appeared to confirm the
  prediction ([F2.10](docs/FINDINGS.md)).
- **The larger model scaled worse, not better.** 88% for 355M against 92% for
  124M ([F2.11](docs/FINDINGS.md)).
- **My formula for FSDP2's memory saving was wrong** by 12 to 36%. The peak is
  at the start of the backward pass, when no gradient exists yet
  ([F3.3](docs/FINDINGS.md)).
- **Keeping FSDP2's weights whole after the forward pass cost more memory than
  predicted and was not faster** ([F3.5](docs/FINDINGS.md)).
- **A killed job did not end "within seconds".** It took 31 s, because a blocked
  process cannot be asked to stop ([F4.1](docs/FINDINGS.md)).
- **The first exact-resume test failed.** Two identical GPU runs do not agree
  bit for bit by default, so the test could not tell a lossy checkpoint from
  ordinary GPU arithmetic. A fully repeatable model fixes it and costs 25% of
  throughput ([F1.6, F1.9, F1.12](docs/FINDINGS.md)).
- **`torch.compile` gave 88%, not 10 to 30%** ([F5.2](docs/FINDINGS.md)).

## Bugs worth reading about

- **Wrong numbers that agreed with a wrong prediction.** A throttled GPU made
  scaling look poor in exactly the way I had predicted for the small model.
  Finding it took per-GPU timing and temperature in every step record
  ([F2.3, F2.4](docs/FINDINGS.md)).
- **Five submissions to train across two nodes.** An unreachable network
  interface, a library that assumed GPU number equals process number, an uneven
  process placement, two wrong guesses about where the first process runs, and
  an InfiniBand card paired with an Ethernet card. None could be reproduced on
  one node ([F5.4 to F5.8](docs/FINDINGS.md)).
- **A job that hung for 19 minutes without an error,** then did what it was
  built to do at its time limit and resubmitted itself to hang again
  ([F5.6](docs/FINDINGS.md)).
- **A Slurm flag that broke the first multi-GPU job.** With
  `srun --gpus-per-task=1` every process sees one GPU and calls it `cuda:0`, and
  NCCL failed when the processes connected ([F0.16](docs/FINDINGS.md)).
- **Slow data loading that was the file cache,** first on one node and later,
  the same mistake again, on the second node of a two-node job
  ([F1.2, F5.7](docs/FINDINGS.md)).

## Architecture

```mermaid
flowchart TD
    J[Slurm job script<br/>traps the preemption signal, resubmits itself] --> S[Session runner<br/>runs a plan of steps, time limits, retries, GPU telemetry]
    S --> L[srun or torchrun<br/>one process per GPU]
    L --> R0[Rank 0]
    L --> RN[Rank N]
    subgraph one[Inside each process]
      D[Data<br/>batch chosen from seed and step] --> M[GPT model<br/>plain, DDP or FSDP2]
      M --> O[AdamW step]
      O --> A[Agree<br/>one all-reduce: loss and stop flag]
      A --> C[Checkpoint<br/>temporary directory, checksums, rename]
    end
    R0 -.- D
    R0 <-. gradient exchange over NVLink or InfiniBand .-> RN
```

There is one training loop, `til/train.py`, for all three modes. Batches are a
pure function of the seed and the step number, so a resumed run replays the
same data without saving a position, on any number of GPUs.

**What is built here and what is not.** The trainer, model, data pipeline,
checkpoint format, timing, fault injection, session runner and job scripts are
in this repo. DDP, FSDP2 and the distributed checkpoint format are PyTorch's;
NCCL moves the gradients. The dataset is TinyStories with the GPT-2 tokenizer.

| Path | Contents |
|---|---|
| [`til/train.py`](til/train.py), [`model.py`](til/model.py), [`data.py`](til/data.py) | The training loop, the GPT, step-indexed data loading |
| [`til/dist.py`](til/dist.py) | Process setup: GPU binding, how processes find each other, DDP and FSDP2 wrapping |
| [`til/checkpoint.py`](til/checkpoint.py), [`fault.py`](til/fault.py) | Atomic checksummed checkpoints, and the kill points used to test them |
| [`til/timing.py`](til/timing.py) | The three step timers |
| [`til/bench`](til/bench) | Session runner, gradient comparison, report scripts |
| [`configs`](configs) | One YAML file per experiment; `sessions/` holds the job plans |
| [`scripts`](scripts) | Data preparation, local launcher, Slurm job scripts, figures |
| [`results`](results) | One directory per run: config, environment, raw trace, summary |

## Try it

No GPU and no downloads are needed. The tests train a tiny model on synthetic
data with one and two processes.

```bash
git clone --depth 1 https://github.com/ashwinvijayakumar24/training_infra_lab.git
cd training_infra_lab
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                            # 26 tests, about 3 minutes
python scripts/prepare_data.py --out data/toy --synthetic 200000 --vocab 512
python scripts/launch_local.py -n 2 -- -m til.train --config configs/toy.yaml
```

The last command trains with DDP on two CPU processes. To run on GPUs under
Slurm, prepare TinyStories and submit a plan:

```bash
python scripts/prepare_data.py --out data/tinystories
bash scripts/slurm/submit.sh h200 4 00:30:00 til.bench.session configs/sessions/m2d.yaml
```

`submit.sh` reads the account and paths from `scripts/slurm/site.env`; copy
[`site.env.example`](scripts/slurm/site.env.example) and fill it in.

## Testing

26 tests run on CPU in CI. They include 2-process DDP and FSDP2 runs, the kill
drills (a process killed at each point inside a checkpoint write, a flipped
bit, a stop signal sent to one process), and bit-exact resume. The GPU
experiments are not tests; they are the plans in `configs/sessions/`, and their
outputs are in `results/`.

## Limits

- Every run used a queue that can preempt jobs, and most configurations ran
  once. Where runs were repeated they agreed within 2%, but small differences
  are not findings.
- One GPU type (H200) and one cluster. The scaling numbers depend on NVLink.
- The InfiniBand two-node numbers include a throttled GPU and bracket the cost
  without measuring it. The Ethernet numbers are clean.
- 4-GPU speeds for FSDP2 came from a node with a hot GPU and are not quoted.
  The FSDP2 against DDP speed comparison is from 2 GPUs.
- The largest model trained to a useful loss is 30M parameters. The larger
  models ran for hundreds of steps, to measure speed and memory.
- Exact resume holds only with the repeatable model settings. With defaults,
  nothing about a checkpoint can make two GPU runs agree.
- It is a learning project and is not meant for production use.

## Documentation

| Document | What it covers |
|---|---|
| [Write-up](docs/WRITEUP.md) | Each stage in turn: the result, the cause, the limits |
| [Findings log](docs/FINDINGS.md) | Every run, number, failure and mishap, in the order they happened |
| [Predictions](docs/PREDICTIONS.md) | What I expected before each stage, never edited afterwards |
| [Design](docs/DESIGN.md), [decision log](docs/DECISIONS.md) | How the trainer is put together, and the alternatives rejected |

## License

[MIT](LICENSE)
