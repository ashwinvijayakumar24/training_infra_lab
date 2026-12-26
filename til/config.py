"""Run configuration: one flat dataclass, loaded from YAML, overridable with key=value.

Flat on purpose: every knob of a run is visible in one place and is saved verbatim into
the run directory (``config.json``) and into every checkpoint.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    # ---- model (see til/model.py MODEL_SIZES)
    model: str = "30m"
    dropout: float = 0.0
    # ---- data
    data_dir: str = "data/tinystories"
    seq_len: int = 0  # 0 = the model's context length
    # loader: "shards" (pre-tokenised, til/data.py) or "tokenize" (til/slow_data.py: tokenise
    # raw text per sample; for the data-loading experiment only)
    loader: str = "shards"
    raw_text: str = "data/raw/TinyStoriesV2-GPT4-train.txt"
    loader_workers: int = 0
    loader_pin: bool = True
    # ---- batch. The GLOBAL batch per optimizer step is batch_size * world_size * accum.
    batch_size: int = 32  # sequences per rank per micro-batch
    accum: int = 1  # micro-batches accumulated before one optimizer step
    # ---- optimizer and schedule
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    max_steps: int = 2000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0  # 0 disables
    # ---- precision: "bf16" (autocast to bfloat16) or "fp32"
    precision: str = "bf16"
    # ---- distributed: "none" (plain module, even with one rank), "ddp" or "fsdp"
    parallel: str = "ddp"
    ddp_bucket_view: bool = False  # DDP gradient_as_bucket_view
    ddp_sync: bool = True  # False: skip DDP's gradient all-reduce (timing experiments only; ranks drift apart)
    fsdp_reshard: bool = True  # FSDP2 reshard_after_forward: free whole weights between forward and backward
    fsdp_mp: bool = False  # FSDP2 mixed-precision policy: all-gather weights as bfloat16, reduce gradients in float32
    fused_adamw: bool = True  # AdamW's single-kernel GPU implementation
    compile: bool = False  # torch.compile the model (M5); the first steps then include compilation
    # ---- run bookkeeping
    out: str = "results/dev/run"
    seed: int = 1337
    log_every: int = 10
    eval_every: int = 250  # 0 disables
    eval_batches: int = 20
    # ---- checkpointing
    ckpt_every: int = 500  # steps; 0 disables periodic checkpoints
    ckpt_every_s: float = 1200.0  # or this many seconds, whichever comes first; 0 disables
    ckpt_keep: int = 2
    resume: bool = True  # load the newest valid checkpoint in <out>/ckpt if there is one
    term_budget_s: float = 1800.0  # time to checkpoint after SIGTERM
    usr1_budget_s: float = 480.0  # time to checkpoint after SIGUSR1
    max_restarts: int = 30
    max_no_progress: int = 3
    # ---- timing: "sync" (torch.cuda.synchronize at section edges), "none" or "event"
    timing: str = "sync"
    # ---- reproducibility: ask PyTorch for deterministic algorithms
    deterministic: bool = False

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _coerce(value: str, target_type: type):
    if target_type is bool:
        if value.lower() in ("1", "true", "yes"):
            return True
        if value.lower() in ("0", "false", "no"):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    return target_type(value)


def load_config(path: str | None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the YAML file, then ``key=value`` overrides. Unknown keys are errors:
    a misspelled knob must not silently fall back to its default."""
    cfg = Config()
    fields = {f.name: f for f in dataclasses.fields(Config)}
    data = yaml.safe_load(Path(path).read_text()) if path else {}
    for key, value in (data or {}).items():
        if key not in fields:
            raise KeyError(f"unknown config key {key!r} in {path}")
        setattr(cfg, key, type(getattr(cfg, key))(value))
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep or key not in fields:
            raise KeyError(f"bad override {item!r} (want key=value with a known key)")
        setattr(cfg, key, _coerce(value, type(getattr(cfg, key))))
    return cfg
