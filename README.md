# Training infrastructure lab

A GPT trained from scratch, built to learn distributed training infrastructure by
measuring it: a single-GPU trainer, data-parallel training on 1, 2 and 4 GPUs (PyTorch
DDP), sharded training (FSDP2), and failure drills.

**Status: M0 (setup) and M1 (single-GPU trainer) are done; M2 (DDP scaling) is next.**
Results so far are in [docs/FINDINGS.md](docs/FINDINGS.md). This README will be rewritten
around results at the end. Every number it reports will link to a file in `results/`.

## Questions the project answers

1. How do you time GPU code correctly, and where does a training step's time go?
2. Why does data-parallel training match one large batch, and when does it not?
3. What is the difference between strong scaling and weak scaling?
4. What does FSDP shard, what does it leave whole, and what does the memory saving cost?
5. What must a checkpoint contain for an exact resume?
6. Why does one dead process end the whole job?

Each question has a prediction written before the run, in
[docs/PREDICTIONS.md](docs/PREDICTIONS.md). Results, including failed runs and mistakes,
are appended to [docs/FINDINGS.md](docs/FINDINGS.md).

## Layout

| Path | Contents |
|---|---|
| `til/` | The trainer: model, data, checkpointing, distributed setup, timing |
| `til/bench/` | Benchmark and drill runners |
| `configs/` | One YAML file per experiment |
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
