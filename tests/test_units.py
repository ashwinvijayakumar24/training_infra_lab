"""Single-process tests: model sizes, the loader's partition property, checkpoint integrity."""
from __future__ import annotations

import numpy as np
import torch

from til import checkpoint as ckpt
from til.config import Config, load_config
from til.data import TokenData
from til.dist import Dist
from til.model import MODEL_SIZES, build_model
from til.train import lr_at, make_optimizer

SOLO = Dist(rank=0, world=1, device=torch.device("cpu"), active=False)


def test_gpt2_parameter_count_matches_the_published_one():
    assert build_model("gpt2").param_counts()["total"] == 124_439_808
    s = MODEL_SIZES["gpt2-xl"]  # too large to build in a test: use the closed form
    block = 12 * s.d_model**2 + 13 * s.d_model
    assert block * s.n_layer + (s.vocab + s.ctx) * s.d_model + 2 * s.d_model == 1_557_611_200


def test_rank_and_micro_batch_slices_partition_the_global_batch(toy_data):
    d = TokenData(toy_data, "train", 64, verify=True)
    whole, _ = d.gather(d.positions(seed=1, step=7, n=8))
    for world, accum in ((1, 1), (2, 1), (4, 1), (1, 4), (2, 2)):
        bs = 8 // world // accum
        rows = [tuple(r.tolist()) for m in range(accum) for k in range(world)
                for r in d.batch(1, 7, m, accum, k, world, bs)[0]]
        assert sorted(rows) == sorted(tuple(r.tolist()) for r in whole), (world, accum)
    x, y = d.batch(1, 7, 0, 1, 0, 1, 8)
    assert torch.equal(x, whole) and torch.equal(x[:, 1:], y[:, :-1])
    assert not np.array_equal(d.positions(1, 7, 8), d.positions(1, 8, 8))


def test_lr_schedule_and_config_overrides():
    cfg = load_config(None, ["lr=0.001", "min_lr=0.0001", "warmup_steps=10", "max_steps=110", "resume=false"])
    assert cfg.resume is False
    assert abs(lr_at(9, cfg) - 0.001) < 1e-12 and abs(lr_at(110, cfg) - 0.0001) < 1e-12
    assert lr_at(4, cfg) < lr_at(9, cfg) and lr_at(60, cfg) < lr_at(10, cfg)


def _save(root, step):
    model = build_model("tiny")
    opt = make_optimizer(model, Config(), SOLO.device)
    ckpt.save_checkpoint(root, step, SOLO, model, opt, {"train_s": 0.0}, keep=2)
    return model


def test_corruption_is_detected_and_the_previous_checkpoint_is_used(tmp_path):
    _save(tmp_path, 10)
    _save(tmp_path, 20)
    newest = ckpt.step_dir(tmp_path, 20)
    assert ckpt.find_latest(tmp_path)[0] == newest
    raw = bytearray((newest / "model.pt").read_bytes())
    raw[len(raw) // 2] ^= 0x01  # one flipped bit
    (newest / "model.pt").write_bytes(raw)
    found, rejected = ckpt.find_latest(tmp_path)
    assert found == ckpt.step_dir(tmp_path, 10)
    assert rejected == [{"checkpoint": "step_00000020", "reason": "model.pt fails its checksum"}]


def test_truncation_and_missing_manifest_are_detected(tmp_path):
    _save(tmp_path, 10)
    d = ckpt.step_dir(tmp_path, 10)
    (d / "optim.pt").write_bytes((d / "optim.pt").read_bytes()[:-5])
    assert "bytes" in ckpt.verify(d)
    (d / ckpt.MANIFEST).unlink()
    assert "manifest unreadable" in ckpt.verify(d)
    assert ckpt.find_latest(tmp_path)[0] is None


def test_only_the_newest_checkpoints_are_kept_and_tmp_is_never_listed(tmp_path):
    for step in (10, 20, 30):
        _save(tmp_path, step)
    (tmp_path / "step_00000040.tmp").mkdir()
    assert [p.name for p in ckpt.list_checkpoints(tmp_path)] == ["step_00000030", "step_00000020"]


def test_save_then_load_restores_weights_optimizer_and_rng(tmp_path):
    model = _save(tmp_path, 10)
    expected = torch.rand(3)  # the next draws after the saved RNG state
    other = build_model("tiny")
    with torch.no_grad():
        for p in other.parameters():
            p.add_(1.0)
    opt = make_optimizer(other, Config(), SOLO.device)
    state = ckpt.load_checkpoint(ckpt.step_dir(tmp_path, 10), SOLO, other, opt)
    assert state["step"] == 10 and state["rng_restored"]
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), other.state_dict().values()))
    assert torch.equal(torch.rand(3), expected)


def test_manual_attention_matches_fused():
    """The written-out attention used in deterministic mode computes the same function."""
    torch.manual_seed(0)
    fused = build_model("tiny")
    manual = build_model("tiny", manual_attn=True)
    manual.load_state_dict(fused.state_dict())
    idx = torch.randint(0, MODEL_SIZES["tiny"].vocab, (3, 32))
    assert torch.allclose(fused(idx), manual(idx), atol=1e-5)


def test_report_parameter_arithmetic_matches_the_model():
    from til.bench.m3_report import params

    for name in ("tiny", "30m", "gpt2"):
        assert params(name) == build_model(name).param_counts()
    assert params("gpt2-xl")["total"] == 1_557_611_200
