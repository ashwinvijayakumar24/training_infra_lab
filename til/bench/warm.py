"""Read files once so they are in this node's file cache.

``python -m til.bench.warm 'data/tinystories/*.bin'``. A session warms the cache only on
the node its own script runs on. On a two-node job the second node stays cold, and data
loading there took 19 ms of a 101 ms step (docs/FINDINGS.md F5.7), so a two-node plan
runs this as a step on every node first. Arguments containing "=" are ignored, because
the session runner appends ``out=...`` to every step.
"""

from __future__ import annotations

import glob
import socket
import sys
import time


def main() -> None:
    start, total = time.perf_counter(), 0
    for pattern in (a for a in sys.argv[1:] if "=" not in a):
        for path in sorted(glob.glob(pattern)):
            with open(path, "rb") as f:
                while chunk := f.read(1 << 24):
                    total += len(chunk)
    print(f"[warm] {socket.gethostname()}: {total} bytes in {time.perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
