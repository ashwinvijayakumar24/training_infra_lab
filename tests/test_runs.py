"""End-to-end runs on CPU with a tiny model: exact resume, DDP against one large batch,
and rehearsals of the failure drills. Two ranks talk over the ``gloo`` backend (TCP), the
CPU stand-in for NCCL on GPUs; the trainer code is the same."""
from __future__ import annotations

import json
import sys

import pytest
from conftest import losses

from til import checkpoint as ckpt
from til.preempt import EXIT_REQUEUE


def _ok(proc):
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]


@pytest.mark.parametrize("n", [1, 2])
def test_resume_after_a_kill_reproduces_the_uninterrupted_run_exactly(run, tmp_path, n):
    _ok(run(tmp_path / "straight", n=n, max_steps=40, ckpt_every=20))
    env = {"TIL_FAULT": f"step_25@{n - 1}", "TIL_FAULT_ONCE": str(tmp_path / "fired")}
    killed = run(tmp_path / "resumed", n=n, env=env, max_steps=40, ckpt_every=20)
    assert killed.returncode != 0 and (tmp_path / "fired").exists()
    assert not (tmp_path / "resumed" / "DONE").exists()
    _ok(run(tmp_path / "resumed", n=n, env=env, max_steps=40, ckpt_every=20))
    a, b = losses(tmp_path / "straight"), losses(tmp_path / "resumed")
    assert sorted(b) == list(range(1, 41))  # every step exactly once
    assert a == b  # bit-identical losses, including the 15 steps after the resume
    resume = json.loads((tmp_path / "resumed" / "resumes.jsonl").read_text().splitlines()[0])
    assert resume["step"] == 20 and resume["lost_steps"] == 5 and resume["rng_restored"]


def test_two_ranks_match_one_rank_with_the_same_global_batch(run, tmp_path):
    _ok(run(tmp_path / "one", n=1, batch_size=8, max_steps=10, ckpt_every=0))
    _ok(run(tmp_path / "two", n=2, batch_size=4, max_steps=10, ckpt_every=0))
    a, b = losses(tmp_path / "one"), losses(tmp_path / "two")
    for step in a:  # equal up to float rounding: the sums are taken in a different order
        assert abs(a[step] - b[step]) < 2e-5 * abs(a[step]), (step, a[step], b[step])


def test_accumulated_micro_batches_match_one_large_batch(run, tmp_path):
    _ok(run(tmp_path / "one", n=1, batch_size=8, accum=1, max_steps=10, ckpt_every=0))
    _ok(run(tmp_path / "acc", n=1, batch_size=2, accum=4, max_steps=10, ckpt_every=0))
    a, b = losses(tmp_path / "one"), losses(tmp_path / "acc")
    for step in a:
        assert abs(a[step] - b[step]) < 2e-5 * abs(a[step]), (step, a[step], b[step])


def test_dropout_breaks_the_match_with_one_large_batch(run, tmp_path):
    _ok(run(tmp_path / "one", n=1, batch_size=8, max_steps=5, ckpt_every=0, dropout=0.2))
    _ok(run(tmp_path / "two", n=2, batch_size=4, max_steps=5, ckpt_every=0, dropout=0.2))
    a, b = losses(tmp_path / "one"), losses(tmp_path / "two")
    assert abs(a[1] - b[1]) > 1e-4 * abs(a[1])  # each rank draws its own dropout mask


@pytest.mark.parametrize("point,expect", [("ckpt_begin", 20), ("ckpt_after_model", 20),
                                          ("ckpt_before_manifest", 20), ("ckpt_before_rename", 20),
                                          ("ckpt_after_rename", 40)])
def test_a_kill_inside_a_checkpoint_write_leaves_a_valid_checkpoint(run, tmp_path, point, expect):
    out = tmp_path / "run"
    first = run(out, n=2, env={"TIL_FAULT": "step_25@0"}, max_steps=60, ckpt_every=20)
    assert first.returncode != 0  # leaves a checkpoint at step 20
    second = run(out, n=2, env={"TIL_FAULT": point}, max_steps=60, ckpt_every=20)
    assert second.returncode != 0  # dies inside the step-40 checkpoint
    found, rejected = ckpt.find_latest(out / "ckpt")
    assert found is not None and int(found.name[5:]) == expect and rejected == []
    _ok(run(out, n=2, max_steps=60, ckpt_every=20))
    assert sorted(losses(out)) == list(range(1, 61))
    assert not list((out / "ckpt").glob("*.tmp"))


def test_a_stop_signal_to_one_rank_stops_all_ranks_at_the_same_step(run, tmp_path):
    out = tmp_path / "run"
    proc = run(out, n=2, env={"TIL_SIGNAL": "SIGUSR1:step_30@1"}, max_steps=60, ckpt_every=0)
    assert proc.returncode == EXIT_REQUEUE, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert proc.stdout.count("received SIGUSR1") == 1  # only rank 1 got the signal
    found, _ = ckpt.find_latest(out / "ckpt")
    assert found.name == "step_00000031" and max(losses(out)) == 31
    assert {p.name for p in found.glob("rng_rank*.pt")} == {"rng_rank0.pt", "rng_rank1.pt"}
    _ok(run(out, n=2, max_steps=60, ckpt_every=0))
    _ok(run(tmp_path / "straight", n=2, max_steps=60, ckpt_every=0))
    assert losses(out) == losses(tmp_path / "straight")


def test_without_kill_on_bad_exit_the_surviving_rank_hangs(run, tmp_path):
    """Why one dead process ends the job: the survivor waits in a collective for a peer
    that will never answer. Only the launcher's timeout ends this run (exit code 124).

    That is what NCCL does on GPUs (docs/FINDINGS.md F4.1) and what this CPU run does on
    macOS. On Linux the CPU backend, gloo over local TCP, is told that the connection was
    reset, so the survivor raises and the run ends with the dead rank's code, 137 (F6.1).
    Either way the run must not finish its steps."""
    proc = run(tmp_path / "run", n=2, env={"TIL_FAULT": "step_10@1"}, max_steps=100000, ckpt_every=0,
               timeout=12, launcher_args=("--no-kill-on-bad-exit",))
    assert proc.returncode in (124, 1, 134, 137), proc.stdout[-2000:]
    assert "[train] done" not in proc.stdout
    (tmp_path / "outcome.txt").write_text(f"{proc.returncode}\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")


def _session(plan_path, env=None, timeout=200):
    import os
    import subprocess
    import sys

    from conftest import REPO
    return subprocess.run([sys.executable, "-m", "til.bench.session", str(plan_path)], cwd=REPO, text=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1", **(env or {})}, capture_output=True,
                          timeout=timeout, check=False)


def test_a_session_runs_steps_of_different_rank_counts_and_resumes_after_a_stop(toy_data, tmp_path):
    import yaml
    from conftest import REPO
    plan = {"out": str(tmp_path / "s"),
            "common": ["--config", str(REPO / "configs/toy.yaml"), f"data_dir={toy_data}", "log_every=1",
                       "eval_every=0", "ckpt_every=0", "max_steps=30"],
            "steps": [{"name": "n1", "ranks": 1, "args": ["batch_size=8"]},
                      {"name": "n2", "ranks": 2, "args": ["batch_size=4"]},
                      {"name": "drill", "ranks": 1, "retries": 1, "args": ["batch_size=8", "ckpt_every=10"],
                       "env": {"TIL_FAULT": "step_15", "TIL_FAULT_ONCE": "{out}.fired"}}]}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    # the stop signal is delivered inside step n2, to one rank
    first = _session(tmp_path / "plan.yaml", env={"TIL_SIGNAL": "SIGUSR1:step_10@1"})
    assert first.returncode == EXIT_REQUEUE, first.stdout[-2000:] + first.stderr[-2000:]
    assert (tmp_path / "s/n1/DONE").exists() and not (tmp_path / "s/n2/DONE").exists()
    second = _session(tmp_path / "plan.yaml")
    assert second.returncode == 0, second.stdout[-2000:] + second.stderr[-2000:]
    assert "n1: already done" in second.stdout and (tmp_path / "s/DONE").exists()
    a, b = losses(tmp_path / "s/n1"), losses(tmp_path / "s/n2")
    assert sorted(b) == list(range(1, 31))
    assert all(abs(a[k] - b[k]) < 2e-5 * abs(a[k]) for k in a)
    assert losses(tmp_path / "s/drill") == a  # killed at step 15, retried, resumed: same as n1
    attempts = [json.loads(x) for x in (tmp_path / "s/session.jsonl").read_text().splitlines()]
    assert [(r["name"], r["exit_code"]) for r in attempts if r["name"] == "drill"] == [("drill", 137), ("drill", 0)]


def _gradcheck(toy_data, out, n=1, **over):
    import os
    import subprocess
    import sys

    from conftest import REPO

    args = ["-m", "til.bench.gradcheck", "model=tiny", f"data_dir={toy_data}", "global_batch=16", f"out={out}"]
    args += [f"{k}={v}" for k, v in over.items()]
    cmd = [sys.executable, *args] if n == 1 else \
        [sys.executable, str(REPO / "scripts/launch_local.py"), "-n", str(n), "--timeout", "120", "--grace", "1", "--", *args]
    proc = subprocess.run(cmd, cwd=REPO, env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True,
                          text=True, timeout=180, check=False)
    _ok(proc)
    return json.loads((out / "result.json").read_text())


def test_the_ddp_gradient_equals_the_large_batch_gradient_and_three_things_break_it(toy_data, tmp_path):
    ref = tmp_path / "ref"
    _gradcheck(toy_data, ref, save_grad=True)
    assert _gradcheck(toy_data, tmp_path / "again", compare=ref)["rel_l2_error"] == 0.0  # CPU repeats itself
    assert _gradcheck(toy_data, tmp_path / "acc", accum=4, compare=ref)["rel_l2_error"] < 1e-5
    two = _gradcheck(toy_data, tmp_path / "two", n=2, compare=ref)
    assert two["rel_l2_error"] < 1e-5 and two["sequences_per_rank"] == [8.0, 8.0]
    # break 1: unequal batch sizes per rank
    uneq = _gradcheck(toy_data, tmp_path / "uneq", n=2, mode="unequal", compare=ref)
    assert uneq["sequences_per_rank"] == [12.0, 4.0] and uneq["rel_l2_error"] > 1e-2
    # break 2: a different number of counted tokens per rank
    ref_tok = tmp_path / "ref_tok"
    _gradcheck(toy_data, ref_tok, mode="tokens", save_grad=True)
    tok = _gradcheck(toy_data, tmp_path / "tok", n=2, mode="tokens", compare=ref_tok)
    assert tok["valid_tokens_per_rank"][0] != tok["valid_tokens_per_rank"][1] and tok["rel_l2_error"] > 1e-2
    # break 3: dropout, a different random mask on every rank
    ref_drop = tmp_path / "ref_drop"
    _gradcheck(toy_data, ref_drop, dropout=0.2, save_grad=True)
    assert _gradcheck(toy_data, tmp_path / "drop", n=2, dropout=0.2, compare=ref_drop)["rel_l2_error"] > 1e-2


def test_fsdp_matches_one_rank_and_resumes_exactly(run, tmp_path):
    _ok(run(tmp_path / "one", n=1, batch_size=8, max_steps=30, ckpt_every=0))
    _ok(run(tmp_path / "fsdp", n=2, parallel="fsdp", batch_size=4, max_steps=30, ckpt_every=10))
    a, b = losses(tmp_path / "one"), losses(tmp_path / "fsdp")
    for step in a:  # sharding changes where the numbers are kept, not what is computed
        assert abs(a[step] - b[step]) < 1e-4 * abs(a[step]), (step, a[step], b[step])
    step_dirs = sorted(p.name for p in (tmp_path / "fsdp" / "ckpt").iterdir())
    assert step_dirs == ["step_00000010", "step_00000020"]
    files = sorted(p.name for p in (tmp_path / "fsdp" / "ckpt" / "step_00000020" / "dcp").iterdir())
    assert files == [".metadata", "__0_0.distcp", "__1_0.distcp"]  # one shard file per rank

    env = {"TIL_FAULT": "step_25@1", "TIL_FAULT_ONCE": str(tmp_path / "fired")}
    killed = run(tmp_path / "resumed", n=2, env=env, parallel="fsdp", batch_size=4, max_steps=30, ckpt_every=10)
    assert killed.returncode != 0
    _ok(run(tmp_path / "resumed", n=2, env=env, parallel="fsdp", batch_size=4, max_steps=30, ckpt_every=10))
    assert losses(tmp_path / "resumed") == b  # bit-identical, so the optimizer state came back too


def test_an_fsdp_checkpoint_saved_on_two_ranks_loads_on_one(run, tmp_path):
    out = tmp_path / "run"
    _ok(run(out, n=2, parallel="fsdp", batch_size=4, max_steps=20, ckpt_every=10))
    straight = losses(out)
    (out / "DONE").unlink()
    for name in ("trace.jsonl",):  # replay steps 11..20 from the step-10 checkpoint on ONE rank
        (out / name).write_text("".join(line + "\n" for line in (out / name).read_text().splitlines()[:10]))
    import shutil

    shutil.rmtree(out / "ckpt" / "step_00000020", ignore_errors=True)
    _ok(run(out, n=1, parallel="fsdp", batch_size=8, max_steps=20, ckpt_every=0))
    again = losses(out)
    for step in range(11, 21):  # same global batch, different split: equal up to rounding
        assert abs(again[step] - straight[step]) < 1e-4 * abs(straight[step]), (step, again[step], straight[step])


def test_session_drill_options_expected_failure_hang_requeue_and_shared_directory(toy_data, tmp_path):
    train = f"[model=tiny, batch_size=4, data_dir={toy_data}, log_every=1, eval_every=0, ckpt_every_s=0, parallel=ddp, " \
            "precision=fp32, warmup_steps=5, {}]"
    plan = tmp_path / "plan.yaml"
    out = tmp_path / "out"
    # With one rank killed, the survivor hangs on macOS (and under NCCL on GPUs) but
    # raises "Connection reset by peer" under gloo on Linux (docs/FINDINGS.md F6.1).
    dead_peer = "hang" if sys.platform == "darwin" else "fail"
    plan.write_text(f"""
out: {out}
steps:
  - name: hang
    ranks: 2
    kill_on_bad_exit: false
    timeout: 8
    expect: {dead_peer}
    env: {{TIL_FAULT: "step_10@1"}}
    args: {train.format("max_steps=100000, ckpt_every=0")}
  - name: stop
    ranks: 2
    retries: 1
    expect: requeue
    env: {{TIL_SIGNAL: "SIGUSR1:step_20@1"}}
    args: {train.format("max_steps=40, ckpt_every=0")}
  - name: run
    ranks: 2
    expect: fail
    env: {{TIL_FAULT: "step_35@0"}}
    args: {train.format("max_steps=50, ckpt_every=15")}
  - {{name: flip, ranks: 1, module: til.bench.drilltool, args: [action=flip, target={out}/run]}}
  - name: resume
    ranks: 2
    out: run
    args: {train.format("max_steps=50, ckpt_every=15")}
""")
    proc = _session(plan, timeout=300)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    recs = [json.loads(line) for line in (out / "session.jsonl").read_text().splitlines()]
    by_name = {r["name"]: r for r in recs}
    assert by_name["hang"]["timed_out"] == (dead_peer == "hang") and by_name["run"]["exit_code"] != 0
    assert [r["exit_code"] for r in recs if r["name"] == "stop"] == [EXIT_REQUEUE, 0]
    flipped = json.loads((out / "flip" / "result.json").read_text())
    assert flipped["find_latest"] == "step_00000015" and flipped["rejected"][0]["checkpoint"] == "step_00000030"
    resume = json.loads((out / "run" / "resumes.jsonl").read_text().splitlines()[0])
    assert resume["step"] == 15 and resume["rejected"][0]["reason"].endswith("fails its checksum")
    assert sorted(losses(out / "run")) == list(range(1, 51))
