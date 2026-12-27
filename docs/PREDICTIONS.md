# Predictions

Each prediction is written before its run and is never edited afterwards. The outcome is
recorded in [FINDINGS.md](FINDINGS.md) with a pointer back to the prediction's ID.

Written 2026-12-25, before any GPU run.

## M0: setup

- **P0.1** At least one GPU type starts a 4-GPU preemptible-queue job within 2 hours of submission.
- **P0.2** TinyStories (V2, GPT-4 subset) tokenises to between 450 and 600 million
  GPT-2 tokens for the training split.

## M1: single-GPU trainer

- **P1.1** Timing a step without synchronising the GPU puts most of the forward and
  backward time on whichever later line first forces a wait (reading the loss value).
- **P1.2** With memory-mapped shards, data loading takes under 2% of a step.
- **P1.3** With tokenising inside the loader and 0 worker processes, data takes over 30%
  of a step for the 30M model. Throughput follows min(GPU rate, workers x per-worker
  rate): linear in workers, then flat.
- **P1.4** Accumulating 4 micro-batches of 16 gives the same gradient as one batch of 64
  to within 1e-5 relative error in 32-bit floats.
- **P1.5** The 30M model's validation loss falls below 1.6 within 2 GPU-hours. (A rough
  guess.)
- **P1.6** 100 steps, kill, 100 steps reproduces 200 straight steps bit for bit on one GPU.

## M2: DDP

- **P2.1** One GPU with batch 64 and 4 GPUs with batch 16 each, on the same 64 sequences,
  give gradients equal to about 1e-6 relative error in 32-bit floats and about 1e-3 with
  bfloat16 autocast.
- **P2.2** Each of these breaks the equivalence visibly: dropout on; unequal per-rank
  batch sizes; a loss averaged over differing token counts per rank.
- **P2.3** Weak-scaling efficiency at 4 GPUs is 90 to 97% for the 124M and 355M models.
- **P2.4** Strong-scaling efficiency at 4 GPUs is 75 to 90% for 124M and higher for 355M.
- **P2.5** The 30M model's scaling efficiency at 4 GPUs is below 70%.

## M3: FSDP2

Training state costs 16 bytes per parameter in 32-bit floats with AdamW: 4 for the
weight, 4 for the gradient, 8 for AdamW's two running averages. DDP keeps all 16 on every
GPU. FSDP keeps 16/N on each of N GPUs plus a transient T that is whole at peak: the root
group (embeddings) as weight plus gradient, 8 bytes per root parameter, and about two
whole blocks of weights plus one whole block of gradients, 12 bytes per block parameter.

**Predicted saving per GPU = 16P(1 - 1/N) - T.**

| Config | P | Block | Root | DDP state | T | FSDP N=2 | FSDP N=4 | Saving N=2 | Saving N=4 |
|---|---|---|---|---|---|---|---|---|---|
| GPT-2 large | 774.0M | 19.68M | 65.6M | 12.4 GB | 0.76 GB | 7.0 GB | 3.9 GB | 5.4 GB | 8.5 GB |
| GPT-2 XL | 1557.6M | 30.74M | 82.0M | 24.9 GB | 1.02 GB | 13.5 GB | 7.2 GB | 11.4 GB | 17.7 GB |

- **P3.1** Measured savings match the table to within 15%.
- **P3.2** The saving in GB is the same at two different batch sizes, because activations
  are not sharded.
- **P3.3** DDP with default settings uses about 20 bytes per parameter, and 16 with
  `gradient_as_bucket_view=True`.
- **P3.4** FSDP2 is 5 to 20% slower than DDP at equal batch size.
- **P3.5** `reshard_after_forward=False` is faster and costs about 4P(1 - 1/N) more memory.

## M4: failure drills

- **P4.1** After `kill -9` on one rank: under `srun` without `--kill-on-bad-exit` the
  surviving ranks hang in the gradient exchange; with it the step ends within seconds;
  under `torchrun` the others get SIGTERM, then SIGKILL after 30 s.
- **P4.2** On USR1 or TERM, all ranks stop at the same step, one checkpoint is written,
  the exit code is 75, and the continuation resumes from it.
- **P4.3** A SIGKILL at any point inside a checkpoint write leaves a complete earlier
  checkpoint that the loader finds; a temporary directory is never read.
- **P4.4** A single flipped byte in any checkpoint file is detected by checksum and the
  previous checkpoint is loaded.
- **P4.5** 200 steps straight and 100 + kill + 100 give bit-identical losses at the same
  GPU type and count.

## M5: stretch

- **P5.1** Resuming on a different GPU count matches the loss to about 1e-3, not bit for bit.
- **P5.2** `torch.compile` gives 10 to 30% more tokens per second for the 124M model.
- **P5.3** 2 nodes with 2 GPUs each is slower per step than 4 GPUs on one node.
