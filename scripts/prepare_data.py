"""Build the token shards that til/data.py reads.

Real data (TinyStories, GPT-2 byte-pair encoding via tiktoken):
    python scripts/prepare_data.py --out data/tinystories --raw data/raw
Synthetic data for tests (random tokens, no download):
    python scripts/prepare_data.py --out /tmp/toy --synthetic 200000 --vocab 512

Each story is followed by the end-of-text token (50256), so the model sees story
boundaries. Shards are flat uint16 files; manifest.json records each shard's token count
and SHA-256 so a damaged or truncated copy is detected (TokenData(verify=True)).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from til.data import write_shards  # noqa: E402

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "val": "TinyStoriesV2-GPT4-valid.txt"}
EOT_TEXT = "<|endoftext|>"
EOT_ID = 50256


def download(url: str, dest: Path) -> None:
    """Download with resume: login-node downloads sometimes get killed partway."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        return
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as resp, open(part, "ab" if have and resp.status == 206 else "wb") as f:
        while block := resp.read(1 << 22):
            f.write(block)
    part.rename(dest)


def stories(path: Path, batch: int = 2048):
    """Yield lists of stories. The file separates stories with a line holding EOT_TEXT."""
    pending: list[str] = []
    lines: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == EOT_TEXT:
                text = "".join(lines).strip()
                lines = []
                if text:
                    pending.append(text)
                if len(pending) >= batch:
                    yield pending
                    pending = []
            else:
                lines.append(line)
    text = "".join(lines).strip()
    if text:
        pending.append(text)
    if pending:
        yield pending


def tokenize(path: Path, threads: int):
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    for group in stories(path):
        ids = enc.encode_ordinary_batch(group, num_threads=threads)
        yield np.concatenate([np.asarray(s + [EOT_ID], dtype=np.uint16) for s in ids])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default="data/raw", help="where the downloaded text files go")
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--synthetic", type=int, default=0, help="write this many random train tokens instead")
    ap.add_argument("--vocab", type=int, default=50257)
    args = ap.parse_args()
    out = Path(args.out)
    t0 = time.time()
    manifest = {"vocab": args.vocab, "splits": {}}
    if args.synthetic:
        rng = np.random.default_rng(0)
        manifest["source"] = "synthetic"
        for split, n in (("train", args.synthetic), ("val", max(args.synthetic // 10, 2000))):
            data = rng.integers(0, args.vocab, size=n, dtype=np.uint16)
            manifest["splits"][split] = write_shards([data], out, split, args.shard_tokens)
    else:
        manifest["source"] = {k: BASE_URL + v for k, v in FILES.items()}
        manifest["tokenizer"] = "tiktoken gpt2"
        for split, name in FILES.items():
            raw = Path(args.raw) / name
            download(BASE_URL + name, raw)
            manifest["splits"][split] = write_shards(tokenize(raw, args.threads), out, split, args.shard_tokens)
    manifest["tokens"] = {s: sum(e["tokens"] for e in es) for s, es in manifest["splits"].items()}
    manifest["seconds"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({"tokens": manifest["tokens"], "seconds": manifest["seconds"]}))
    print("PREPARE_DONE")


if __name__ == "__main__":
    main()
