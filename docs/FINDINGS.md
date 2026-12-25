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
