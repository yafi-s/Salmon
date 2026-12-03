"""Download and pack Lichess deep Stockfish MultiPV evaluations + disjoint tactical puzzles
into 64-byte memory-mappable binary shards.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmon.data import pack_lichess_parquet_shard, pack_lichess_puzzles_zst


def _pack_one_shard(args: tuple[int, str, str, str, int, int | None, bool]) -> dict:
    shard_idx, cache_dir, out_dir, excl_path, min_depth, max_per_shard, delete_parquet = args
    with open(excl_path, "rb") as f:
        excl = pickle.load(f)
    excluded_fens4 = excl["fens4"]

    out_bin = Path(out_dir) / f"lichess_eval_{shard_idx:04d}.bin"
    if out_bin.exists() and out_bin.stat().st_size > 0:
        n_recs = out_bin.stat().st_size // 64
        return {"shard": shard_idx, "out_bin": str(out_bin), "kept_positions": n_recs, "cached": True}

    fname = f"data/data_{shard_idx:04d}.parquet"
    t0 = time.time()
    pq_path = hf_hub_download(
        repo_id="Lichess/chess-position-evaluations",
        repo_type="dataset",
        filename=fname,
        local_dir=cache_dir,
    )
    dl_sec = round(time.time() - t0, 1)
    stats = pack_lichess_parquet_shard(
        parquet_path=pq_path,
        out_bin_path=str(out_bin),
        excluded_fens4=excluded_fens4,
        min_depth=min_depth,
        max_positions=max_per_shard,
    )
    stats["shard"] = shard_idx
    stats["download_sec"] = dl_sec
    if delete_parquet:
        try:
            os.remove(pq_path)
        except OSError:
            pass
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, nargs="+", default=[0, 1, 2, 3], help="Parquet shard indices (0..19)")
    parser.add_argument("--out-dir", default="/home/user/salmon_data/packed")
    parser.add_argument("--cache-dir", default="/home/user/salmon_data/raw")
    parser.add_argument("--excluded", default="benchmarks/eval_sets/excluded_eval.pkl")
    parser.add_argument("--min-depth", type=int, default=18)
    parser.add_argument("--max-per-shard", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keep-parquet", action="store_true")
    parser.add_argument("--pack-puzzles", action="store_true")
    parser.add_argument("--puzzle-min-rating", type=int, default=1100)
    parser.add_argument("--puzzle-max-positions", type=int, default=3_000_000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    all_stats = []

    # 1. Pack Lichess Stockfish MultiPV parquet shards in parallel
    tasks = [
        (idx, str(cache_dir), str(out_dir), args.excluded, args.min_depth, args.max_per_shard, not args.keep_parquet)
        for idx in args.shards
    ]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        futs = {ex.submit(_pack_one_shard, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            st = fut.result()
            all_stats.append(st)
            print(
                f"[shard {st['shard']:04d}] kept={st['kept_positions']:,} "
                f"multipv={st.get('multipv_positions', 0):,} "
                f"excl={st.get('skipped_excluded', 0)} "
                f"dl={st.get('download_sec', 0)}s pack={st.get('elapsed_sec', 0)}s"
            )

    # 2. Optional: download & pack disjoint Lichess tactical puzzles
    puz_stats = None
    if args.pack_puzzles:
        puz_out = out_dir / "lichess_puzzles.bin"
        if puz_out.exists() and puz_out.stat().st_size > 0:
            puz_stats = {"out_bin": str(puz_out), "kept_positions": puz_out.stat().st_size // 64, "cached": True}
        else:
            zst_path = cache_dir / "lichess_db_puzzle.csv.zst"
            if not zst_path.exists():
                print("Downloading lichess_db_puzzle.csv.zst...")
                urllib.request.urlretrieve("https://database.lichess.org/lichess_db_puzzle.csv.zst", str(zst_path))
            with open(args.excluded, "rb") as f:
                excl = pickle.load(f)
            print("Packing disjoint Lichess tactical puzzles...")
            puz_stats = pack_lichess_puzzles_zst(
                zst_path=str(zst_path),
                out_bin_path=str(puz_out),
                excluded_fens4=excl["fens4"],
                excluded_puzzle_ids=excl["puzzle_ids"],
                min_rating=args.puzzle_min_rating,
                max_positions=args.puzzle_max_positions,
            )
            print(
                f"[puzzles] kept={puz_stats['kept_positions']:,} "
                f"excl={puz_stats['skipped_excluded']:,} "
                f"time={puz_stats['elapsed_sec']}s"
            )

    total_eval = sum(s["kept_positions"] for s in all_stats)
    manifest = {
        "total_eval_positions": total_eval,
        "eval_shards": sorted(s["out_bin"] for s in all_stats),
        "puzzle_shard": puz_stats["out_bin"] if puz_stats else None,
        "total_puzzle_positions": puz_stats["kept_positions"] if puz_stats else 0,
        "shard_stats": sorted(all_stats, key=lambda x: x["shard"]),
        "puzzle_stats": puz_stats,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"DONE packing dataset: {total_eval:,} eval pos + {manifest['total_puzzle_positions']:,} puzzle pos in {manifest['total_elapsed_sec']}s")


if __name__ == "__main__":
    main()
