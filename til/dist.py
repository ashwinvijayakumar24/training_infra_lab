"""Process-group setup: who am I (rank), how many of us are there (world size), and how
do we find each other.

A distributed job is N ordinary Python processes ("ranks"), one per GPU, that each run
the same script. They differ only in their rank number. Rank 0 opens a TCP port; the
others connect to it (the "rendezvous") and from then on can run collective operations
such as all-reduce (every rank contributes a tensor and every rank receives the combined
result).

The rank and world size come from the launcher's environment:

- ``srun`` (how jobs run on the cluster, docs/DECISIONS.md D3) sets ``SLURM_PROCID`` and
  ``SLURM_NTASKS``.
- ``scripts/launch_local.py`` and ``torchrun`` set ``RANK`` and ``WORLD_SIZE``.
"""
from __future__ import annotations

import os
import socket
import subprocess
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as td


@dataclass
class Dist:
    rank: int
    world: int
    device: torch.device
    active: bool  # a process group exists (collectives are allowed)

    @property
    def main(self) -> bool:
        return self.rank == 0


def _env_int(*names: str, default: int) -> int:
    for n in names:
        if os.environ.get(n, "") != "":
            return int(os.environ[n])
    return default


def pick_device(local_rank: int) -> torch.device:
    if os.environ.get("TIL_DEVICE"):
        return torch.device(os.environ["TIL_DEVICE"])
    # TIL_VISIBLE_GPUS="2,3" keeps only those positions of the job's GPU list, for runs of
    # 2 or 3 ranks on chosen GPUs. It must act before the first CUDA call of the process,
    # including is_available(), because the driver reads the list once.
    if os.environ.get("TIL_VISIBLE_GPUS") and not torch.cuda.is_initialized():
        have = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        want = [int(i) for i in os.environ["TIL_VISIBLE_GPUS"].split(",")]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(have[i] if have != [""] else str(i) for i in want)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    # Every rank sees all of the job's GPUs and takes the one matching its local rank,
    # as under torchrun. Showing each rank a single private GPU (srun --gpus-per-task=1)
    # made NCCL fail with "invalid device ordinal" (docs/FINDINGS.md F0.16).
    # TIL_GPU_OFFSET shifts the choice, so a 1-rank run can be placed on any of the job's
    # GPUs. GPUs in one node are not equally fast when some run hot (docs/FINDINGS.md F2.3).
    n = torch.cuda.device_count()
    offset = int(os.environ.get("TIL_GPU_OFFSET", "0"))
    return torch.device("cuda", (local_rank + offset) % n if n > 1 else 0)


def pick_nccl_interface() -> str | None:
    """Name of the network interface that carries this node's own host address.

    NCCL opens its first connections between ranks over an interface of its own choice.
    On two cluster nodes it chose an InfiniBand address the other node could not reach
    ("No route to host", docs/FINDINGS.md F5.4). The address the node's host name
    resolves to is the one Slurm itself uses between nodes, so it is reachable.
    """
    try:
        mine = socket.gethostbyname(socket.gethostname())
        listing = subprocess.run(["ip", "-o", "-4", "addr"], capture_output=True, text=True, timeout=10,
                                 check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    print(f"[dist] {socket.gethostname()} resolves to {mine}; interfaces: "
          + "; ".join(" ".join(line.split()[1:4:2]) for line in listing.splitlines()), flush=True)
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[3].split("/")[0] == mine:
            return parts[1]
    return None


def rank0_host(rank: int) -> str:
    """The node that rank 0 runs on, which is where every rank must connect.

    Slurm does not promise where task 0 of a step lands. The node that ran srun was wrong
    in job 17711375, and the first node of the step's node list was wrong in job 17717516
    (docs/FINDINGS.md F5.6, F5.7); each mistake left the other ranks waiting on an address
    where nothing listened. So nothing is inferred: rank 0 writes its host name to a file
    on the shared file system and the other ranks read it.
    """
    step = os.environ.get("SLURM_STEP_ID")
    if step is None:
        return os.environ.get("SLURM_LAUNCH_NODE_IPADDR", "127.0.0.1")
    folder = Path(os.environ.get("TIL_RENDEZVOUS_DIR", ".rendezvous"))
    note = folder / f"{os.environ.get('SLURM_JOB_ID', '0')}.{step}"
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = note.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(socket.gethostname())
        tmp.replace(note)
        return socket.gethostname()
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if note.exists() and (host := note.read_text().strip()):
            return host
        time.sleep(0.2)
    raise RuntimeError(f"rank {rank}: rank 0 did not write {note} within 120 s")


def pick_ib_devices() -> str | None:
    """This node's active network cards whose link type is InfiniBand, as an NCCL_IB_HCA value.

    NCCL pairs card i on one node with card i on the other. Two cluster nodes had an
    InfiniBand card and an Ethernet (RoCE) card in the same position, and NCCL failed
    with "Remote RoCE device is incompatible with the local IB" (docs/FINDINGS.md F5.7).
    Offering it only InfiniBand cards removes the mismatch.
    """
    found = []
    for port in sorted(Path("/sys/class/infiniband").glob("*/ports/*")):
        try:
            if ((port / "link_layer").read_text().strip() == "InfiniBand"
                    and "ACTIVE" in (port / "state").read_text()):
                found.append(f"{port.parent.parent.name}:{port.name}")
        except OSError:
            continue
    return "=" + ",".join(found) if found else None


def init_dist(want_group: bool) -> Dist:
    rank = _env_int("RANK", "SLURM_PROCID", default=0)
    world = _env_int("WORLD_SIZE", "SLURM_NTASKS", default=1)
    local_rank = _env_int("LOCAL_RANK", "SLURM_LOCALID", default=rank)
    device = pick_device(local_rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    active = want_group or world > 1
    if active:
        # Rank 0 listens on MASTER_ADDR:MASTER_PORT, so the address must be the node rank 0
        # runs on. That is the first node of the step, which is not always the node that
        # ran srun (docs/FINDINGS.md F5.6). The port is derived from the job ID so two
        # jobs sharing a node do not collide.
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = rank0_host(rank)
        os.environ.setdefault("MASTER_PORT", str(20000 + _env_int("SLURM_JOB_ID", default=os.getppid()) % 20000))
        os.environ["RANK"], os.environ["WORLD_SIZE"] = str(rank), str(world)
        backend = "nccl" if device.type == "cuda" else "gloo"
        nodes = _env_int("SLURM_STEP_NUM_NODES", "SLURM_JOB_NUM_NODES", default=1)
        if backend == "nccl" and nodes > 1 and not os.environ.get("NCCL_SOCKET_IFNAME"):
            iface = pick_nccl_interface()
            if iface:
                os.environ["NCCL_SOCKET_IFNAME"] = iface
            print(f"[dist] rank {rank}: {nodes} nodes, NCCL_SOCKET_IFNAME={iface}", flush=True)
        if backend == "nccl" and nodes > 1 and not os.environ.get("NCCL_IB_HCA"):
            cards = pick_ib_devices()
            if cards:
                os.environ["NCCL_IB_HCA"] = cards
            print(f"[dist] rank {rank}: NCCL_IB_HCA={cards}", flush=True)
        if world > 1:
            print(f"[dist] rank {rank} on {socket.gethostname()}: meeting at "
                  f"{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}", flush=True)
        timeout = timedelta(seconds=_env_int("TIL_DIST_TIMEOUT_S", default=1800))
        # Tell the process group which GPU this rank uses. Left to itself it takes GPU
        # number = global rank, which is wrong whenever those differ: with a GPU offset
        # ("Expected tensor on cuda:1 but found tensor on cuda:3", docs/FINDINGS.md F2.5)
        # and on a second node, where rank 1 is that node's GPU 0 (F5.5).
        pin = {"device_id": device} if device.type == "cuda" else {}
        td.init_process_group(backend=backend, timeout=timeout, **pin)
    return Dist(rank=rank, world=world, device=device, active=active)


def barrier(dist: Dist) -> None:
    """Block until every rank has reached this line."""
    if dist.active:
        td.barrier()


def all_reduce_sum(values: list[float], dist: Dist) -> list[float]:
    """Sum a short list of numbers across ranks. Costs one small collective and, on a
    GPU, one synchronisation (the result must be read back)."""
    if not dist.active:
        return list(values)
    t = torch.tensor(values, dtype=torch.float64, device=dist.device)
    td.all_reduce(t, op=td.ReduceOp.SUM)
    return t.tolist()


def wrap_model(model: torch.nn.Module, parallel: str, dist: Dist, bucket_view: bool = False,
               fsdp_reshard: bool = True, fsdp_mp: bool = False) -> torch.nn.Module:
    """Returns the module to call in the training loop. ``model`` itself stays the
    module to save and to evaluate parameter counts on.

    ``ddp`` wraps the model: every rank keeps every weight, and gradients are averaged
    across ranks during ``backward()``.

    ``fsdp`` changes the model in place (FSDP2, ``fully_shard``). Each rank then stores
    only 1/N of every weight, gradient and optimizer state. A group of weights is made
    whole on every rank just before it is needed (an all-gather) and dropped again
    afterwards; its gradient is averaged and cut back into shards in one collective (a
    reduce-scatter). ``fully_shard`` is applied bottom-up: one group per transformer
    block, then the root, which picks up what is left (the embeddings and the final
    LayerNorm). So at most a block or two is whole at any moment, plus the root, which
    stays whole for the whole forward pass because the root's forward encloses the
    blocks. The optimizer must be created AFTER this call, so that it holds the shards.
    """
    if parallel == "none":
        return model
    if parallel == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        ids = [dist.device.index] if dist.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=ids, gradient_as_bucket_view=bucket_view)
    if parallel == "fsdp":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        # Naming the device type matters on a Mac, where the default picks "mps" and fails.
        mesh = init_device_mesh(dist.device.type, (dist.world,))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) if fsdp_mp \
            else MixedPrecisionPolicy()
        for block in model.blocks:
            fully_shard(block, mesh=mesh, reshard_after_forward=fsdp_reshard, mp_policy=policy)
        fully_shard(model, mesh=mesh, reshard_after_forward=fsdp_reshard, mp_policy=policy)
        return model
    raise ValueError(f"parallel={parallel!r} is not known")


def shutdown(dist: Dist) -> None:
    if dist.active and td.is_initialized():
        td.destroy_process_group()
