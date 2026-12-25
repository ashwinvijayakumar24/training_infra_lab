# Decisions

One entry per decision that someone could reasonably have made differently: what was
chosen, what was rejected, and why.

## D1: PyTorch 2.15.0, pinned

2.16.0 is newer by eight days. Its documentation could not be read (F0.3) and its default
wheels target a newer CUDA whose driver requirement has not been checked against the
cluster. Rejected: 2.16.0 until a smoke test passes on the cluster.

## D2: Batches are a pure function of (seed, step, micro-batch, rank, world size)

Each step draws one global list of start positions; rank `r` of `W` takes every `W`-th
entry starting at `r`. Rejected: assigning whole shards to ranks, which is what large
jobs do. The global index gives three things shard assignment cannot: no loader state in
the checkpoint, the same global batch at any GPU count (needed to compare DDP with one
large batch), and a data stream that continues across a change of GPU count.

## D3: Ranks are launched by `srun`, not `torchrun`

See F0.2. Slurm delivers signals to each `srun` task directly and applies no 30-second
kill timer. The job script keeps `--signal=B:USR1@<lead>` so the batch shell hears the
warning first, submits the continuation job, then forwards the signal to the step.
`torchrun` is used once, in the dead-rank drill, to show the difference.

## D4: One 4-GPU allocation runs the 1-, 2- and 4-GPU points

Rejected: separate 1-, 2- and 4-GPU jobs. One allocation waits in the queue once and puts
the whole scaling curve on the same node and GPU type, so the points are comparable.

## D5: Checkpoints are step-named directories with a checksum manifest; two are kept

`ckpt/step_00000500/` is written as `step_00000500.tmp/`, every file and the directory
are flushed to disk (fsync), a manifest with a SHA-256 per file is written last, and the
directory is renamed into place. Rejected: one `resume/` directory swapped through
`resume.old/` (used in an earlier project). Keeping two step-named checkpoints gives a
fallback when the newest one fails its checksum, and the rename of a new name is a single
atomic operation instead of two renames.

## D6: All ranks agree on a stop step with one all-reduce per step

A signal reaches each rank at a slightly different moment. If each rank acted on its own
flag, one could leave the loop a step before the others, which would then wait forever in
the gradient exchange. Each step, ranks combine their flags with a MAX all-reduce, so
every rank sees the stop request at the same step. The cost is one 1-element all-reduce
per step.

## D7: Site-specific Slurm settings live in a gitignored file

The charge account, storage root and environment path are read from
`scripts/slurm/site.env`, which is not committed. `site.env.example` documents the keys.
