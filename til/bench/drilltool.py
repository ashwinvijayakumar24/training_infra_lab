"""Small actions used between the steps of a failure drill (M4).

    python -m til.bench.drilltool action=inspect target=<run dir> out=<dir>
    python -m til.bench.drilltool action=flip target=<run dir> file=model.pt out=<dir>

``inspect`` records what a restarting job would find: every checkpoint directory, whether
it verifies against its manifest, which one ``find_latest`` picks, and any leftover
``*.tmp`` directory.

``flip`` changes one byte in the middle of one file of the NEWEST checkpoint, the
smallest possible corruption, then inspects. ``file`` is a path inside the checkpoint
(``model.pt``, ``dcp/__1_0.distcp``).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from til import checkpoint as ckpt


def inspect(run: Path) -> dict:
    root = run / "ckpt"
    found, rejected = ckpt.find_latest(root)
    return {"checkpoints": [{"name": c.name, "problem": ckpt.verify(c)} for c in ckpt.list_checkpoints(root)],
            "tmp_dirs": sorted(p.name for p in root.glob("*.tmp")) if root.exists() else [],
            "find_latest": found.name if found else None, "rejected": rejected}


def main(argv: list[str]) -> int:
    args = dict(item.partition("=")[::2] for item in argv)
    run, out = Path(args["target"]), Path(args["out"])
    result: dict = {"action": args["action"], "target": str(run), "time_unix": time.time()}
    if args["action"] == "flip":
        newest = ckpt.list_checkpoints(run / "ckpt")[0]
        path = newest / args.get("file", "model.pt")
        offset = path.stat().st_size // 2
        with open(path, "r+b") as f:
            f.seek(offset)
            byte = f.read(1)
            f.seek(offset)
            f.write(bytes([byte[0] ^ 0x01]))  # one bit of one byte
        result["flipped"] = {"checkpoint": newest.name, "file": args.get("file", "model.pt"),
                             "offset": offset, "bytes": path.stat().st_size}
    result.update(inspect(run))
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "DONE").write_text(f"{time.time()}\n")
    print(f"[drilltool] {json.dumps(result)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
