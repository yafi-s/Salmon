"""Download the ChessBench test data and rebuild the exact evaluation sets behind the published numbers.

Source: https://github.com/google-deepmind/searchless_chess (153 MB, CC-BY 4.0 and CC0). The files land in
benchmarks/, which git ignores. Every input and output is checked against a pinned SHA-256.

    python scripts/fetch_eval_sets.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

BASE = "https://storage.googleapis.com/searchless_chess/data/"
SOURCES = {
    "test/action_value_data.bag": (
        "test_action_value.bag",
        "5f73aac8f60e31734cdbf276ba3fca8d5ba5cb6171ba600e31af4f36327986b0",
    ),
    "puzzles.csv": ("puzzles.csv", "099d54e681a07b9e82b4462aaf5436a6e833edc6f56b92ea7c2d2413f7efbe48"),
    "eco_openings.pgn": ("eco_openings.pgn", "17127332f58c2a47505833af349d7fa0e3c2afdf5e5a94993c2f0ef4a55ae625"),
}
BUILT = {
    "chessbench_av_10k.jsonl": "616ba0c2955f60b3e43fa7a5b215705aa878cb9e5abe5a6751d4d6887f0124c5",
    "chessbench_puzzles_10k.json": "ed3deb46eb8b40f397b9dc6f18650bc5020cfbc7bf2b7123af89e0f788c24b86",
    "chessbench_puzzles_2k.json": "1ad3ca133aaad2f0b5002d6cdc93baad1684ca0ec4be7b92823c0d61e2b8ed41",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    raw = ROOT / "benchmarks/chessbench"
    raw.mkdir(parents=True, exist_ok=True)
    for remote, (name, expected) in SOURCES.items():
        path = raw / name
        if not path.exists() or sha256(path) != expected:
            print(f"Downloading {BASE + remote}")
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(BASE + remote, partial)
            if (actual := sha256(partial)) != expected:
                raise SystemExit(f"{remote}: SHA-256 is {actual}, expected {expected}")
            partial.replace(path)

    from build_eval_sets import build_eval_sets

    os.chdir(ROOT)  # build_eval_sets uses paths relative to the repository root
    build_eval_sets()
    for name, expected in BUILT.items():
        if (actual := sha256(ROOT / "benchmarks/eval_sets" / name)) != expected:
            raise SystemExit(f"{name}: SHA-256 is {actual}, expected {expected}")
    print("Evaluation sets match the pinned hashes.")


if __name__ == "__main__":
    main()
