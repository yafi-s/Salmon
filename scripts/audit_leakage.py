"""Measure how close the training positions come to the held-out positions.

Training dropped positions whose four-field FEN exactly matched an evaluation FEN. This script counts the
near-duplicates that rule keeps, at the training depth cutoff (>= 18):

  exact        same four-field FEN (removed before training; counted to show the filter was needed)
  same_board   same pieces and side to move, different castling or en-passant field
  color_flip   the same position with colors swapped (the network sees one extra bit of difference)
  one_ply_on   a position one legal move after the evaluation position

    python scripts/fetch_eval_sets.py
    python scripts/audit_leakage.py --shards 0 --out audit.json      # 2.2 GB download per shard
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from salmon.eval import wilson_interval  # noqa: E402

DATASET = "Lichess/chess-position-evaluations"
REVISION = "501783c53f5a37d5c781b854f21b8d48b24dc312"  # last data upload before the v1.0 training run
MIN_DEPTH = 18
KINDS = ("exact", "same_board", "color_flip", "one_ply_on")


def fen4(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:4])


def eval_boards(eval_dir: Path) -> dict[str, list[chess.Board]]:
    with open(eval_dir / "chessbench_av_10k.jsonl") as f:
        av = [chess.Board(json.loads(line)["fen"]) for line in f]
    puzzles = []
    for p in json.loads((eval_dir / "chessbench_puzzles_10k.json").read_text()):
        board = chess.Board(p["fen"])
        board.push_uci(p["moves"][0])  # the opponent's setup move; the solver moves next
        puzzles.append(board)
    return {"chessbench_av_10k": av, "puzzles_10k_first_solver_move": puzzles}


def keys_for(board: chess.Board) -> dict[str, list[str]]:
    children = []
    for move in board.legal_moves:
        child = board.copy(stack=False)
        child.push(move)
        children.append(fen4(child))
    exact = fen4(board)
    return {
        "exact": [exact],
        "same_board": [" ".join(exact.split()[:2])],
        "color_flip": [fen4(board.mirror())],
        "one_ply_on": children,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=int, nargs="+", default=[0], help="training used shards 0-7")
    parser.add_argument("--parquet", type=Path, nargs="*", help="use local files instead of downloading")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "benchmarks/eval_sets")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    sets = {name: [keys_for(b) for b in boards] for name, boards in eval_boards(args.eval_dir).items()}
    full_keys = {k for items in sets.values() for it in items for kind in KINDS if kind != "same_board" for k in it[kind]}
    board_keys = {it["same_board"][0] for items in sets.values() for it in items}
    full_values, board_values = pa.array(sorted(full_keys)), pa.array(sorted(board_keys))

    paths = args.parquet
    if not paths:
        from huggingface_hub import hf_hub_download

        paths = [
            hf_hub_download(DATASET, f"data/data_{i:04d}.parquet", repo_type="dataset", revision=REVISION)
            for i in args.shards
        ]
    seen: set[str] = set()
    seen_boards: dict[str, set[str]] = {}
    rows = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1_000_000, columns=["fen", "depth"]):
            rows += batch.num_rows
            fens = batch.filter(pc.greater_equal(batch["depth"], MIN_DEPTH))["fen"]
            seen.update(fens.filter(pc.is_in(fens, value_set=full_values)).to_pylist())
            boards = pc.replace_substring_regex(fens, r"^(\S+ \S+) .*$", r"\1")
            for fen in fens.filter(pc.is_in(boards, value_set=board_values)).to_pylist():
                seen_boards.setdefault(" ".join(fen.split()[:2]), set()).add(fen)

    report: dict = {"dataset": DATASET, "revision": REVISION, "rows_scanned": rows, "min_depth": MIN_DEPTH, "sets": {}}
    for name, items in sets.items():
        hits: dict[str, list[int]] = {k: [] for k in KINDS}
        for i, it in enumerate(items):
            others = seen_boards.get(it["same_board"][0], set()) - set(it["exact"])
            found = {k: any(x in seen for x in it[k]) for k in KINDS}
            found["same_board"] = bool(others)
            for kind in KINDS:
                if found[kind]:
                    hits[kind].append(i)
        n = len(items)
        report["sets"][name] = {
            "positions": n,
            **{k: {"count": len(v), "rate": len(v) / n, "wilson_95": wilson_interval(len(v), n)} for k, v in hits.items()},
            "indices": hits,
        }
        print(name, {k: len(v) for k, v in hits.items()}, f"of {n}")
    if args.out:
        args.out.write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
