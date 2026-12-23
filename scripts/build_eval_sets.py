"""Build locked evaluation sets and the exact-FEN training exclusion list from DeepMind ChessBench & ECO openings."""
from __future__ import annotations

import csv
import json
import os
import pickle
import random
import struct
from collections import defaultdict
from pathlib import Path

import chess
import chess.pgn


def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def decode_av_record(rec: bytes) -> tuple[str, str, float]:
    fen_len, pos = read_varint(rec, 0)
    fen = rec[pos : pos + fen_len].decode("utf-8")
    pos += fen_len
    move_len, pos = read_varint(rec, pos)
    move = rec[pos : pos + move_len].decode("utf-8")
    pos += move_len
    (win_prob,) = struct.unpack(">d", rec[pos : pos + 8])
    return fen, move, float(win_prob)


def fen4(fen: str) -> str:
    return " ".join(fen.split()[:4])


def build_eval_sets() -> None:
    out_dir = Path("benchmarks/eval_sets")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    # 1. Decode ChessBench test_action_value.bag
    bag_path = Path("benchmarks/chessbench/test_action_value.bag")
    with open(bag_path, "rb") as f:
        f.seek(0, 2)
        fsize = f.tell()
        f.seek(fsize - 8)
        limits_start = struct.unpack("<q", f.read(8))[0]
        n_records = (fsize - limits_start) // 8
        f.seek(limits_start)
        offsets = struct.unpack(f"<{n_records}q", f.read(n_records * 8))

        grouped: dict[str, list[tuple[str, float]]] = defaultdict(list)
        f.seek(0)
        prev = 0
        # Read sequentially in chunks for speed
        data_bytes = f.read(limits_start)
        for end in offsets:
            fen, mv, wp = decode_av_record(data_bytes[prev:end])
            grouped[fen].append((mv, wp))
            prev = end

    print(f"Decoded {n_records:,} action-value records -> {len(grouped):,} unique FENs")

    # Sanity check a few records against python-chess legality
    all_fens = list(grouped.keys())
    valid_items = []
    for fen in all_fens:
        moves = grouped[fen]
        if len(moves) < 2:
            continue
        # Sort descending by Stockfish win probability
        moves_sorted = sorted(moves, key=lambda x: x[1], reverse=True)
        valid_items.append({
            "fen": fen,
            "best_move": moves_sorted[0][0],
            "best_wp": round(moves_sorted[0][1], 6),
            "moves": [[m, round(w, 6)] for m, w in moves_sorted],
        })

    # Verify legality on first 200 positions
    for item in valid_items[:200]:
        b = chess.Board(item["fen"])
        legal = {m.uci() for m in b.legal_moves}
        for m, _ in item["moves"]:
            assert m in legal, f"Illegal move {m} in {item['fen']}"

    rng.shuffle(valid_items)
    av_2k = valid_items[:2000]
    av_10k = valid_items[:10000]

    with open(out_dir / "chessbench_av_2k.jsonl", "w") as f:
        for item in av_2k:
            f.write(json.dumps(item) + "\n")
    with open(out_dir / "chessbench_av_10k.jsonl", "w") as f:
        for item in av_10k:
            f.write(json.dumps(item) + "\n")
    print(f"Saved chessbench_av_2k.jsonl ({len(av_2k)}) and chessbench_av_10k.jsonl ({len(av_10k)})")

    # 2. Build stratified 2,000-puzzle fast benchmark from DeepMind's 10,000 puzzles.csv
    puzzles_all = []
    with open("benchmarks/chessbench/puzzles.csv") as f:
        for row in csv.DictReader(f):
            puzzles_all.append({
                "id": row["PuzzleId"],
                "rating": int(row["Rating"]),
                "fen": row["FEN"],
                "moves": row["Moves"].split(),
            })

    # Verify legality of first 200 puzzles
    for p in puzzles_all[:200]:
        b = chess.Board(p["fen"])
        for uci in p["moves"]:
            mv = chess.Move.from_uci(uci)
            assert mv in b.legal_moves, f"Illegal puzzle move {uci} in {p['id']}"
            b.push(mv)

    # Stratify into 400-Elo bands
    bands: dict[int, list[dict]] = defaultdict(list)
    for p in puzzles_all:
        band = (p["rating"] // 400) * 400
        bands[band].append(p)
    print("Puzzle rating distribution across 10k ChessBench puzzles:")
    for band in sorted(bands):
        print(f"  {band}-{band+399}: {len(bands[band])}")

    puzzles_2k = []
    # Proportional stratified sample of 2000 puzzles (keeping all rare high-rated puzzles well represented)
    for band in sorted(bands):
        items = list(bands[band])
        rng.shuffle(items)
        k = max(min(len(items), 150), int(round(len(items) * 0.20)))
        puzzles_2k.extend(items[:k])
    rng.shuffle(puzzles_2k)
    puzzles_2k = puzzles_2k[:2000]

    with open(out_dir / "chessbench_puzzles_2k.json", "w") as f:
        json.dump(puzzles_2k, f)
    with open(out_dir / "chessbench_puzzles_10k.json", "w") as f:
        json.dump(puzzles_all, f)
    print(f"Saved chessbench_puzzles_2k.json ({len(puzzles_2k)}) and chessbench_puzzles_10k.json ({len(puzzles_all)})")

    # 3. Build 50 diverse balanced opening positions from eco_openings.pgn (ply 6-10)
    openings = []
    seen_op_fens = set()
    with open("benchmarks/chessbench/eco_openings.pgn") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            b = game.board()
            moves = list(game.mainline_moves())
            if len(moves) < 4:
                continue
            for mv in moves[:8]:
                b.push(mv)
            if b.is_game_over():
                continue
            f4 = fen4(b.fen())
            if f4 not in seen_op_fens:
                seen_op_fens.add(f4)
                openings.append({
                    "eco": game.headers.get("ECO", ""),
                    "name": game.headers.get("Opening", game.headers.get("Site", "")),
                    "fen": b.fen(),
                    "moves": [m.uci() for m in moves[:8]],
                })
    rng.shuffle(openings)
    match_openings = openings[:60]
    with open(out_dir / "match_openings_60.json", "w") as f:
        json.dump(match_openings, f, indent=2)
    print(f"Saved {len(match_openings)} diverse ECO match openings (from {len(openings)} unique)")

    # 4. Save exclusion set (all ChessBench test AV FENs + all 10k puzzle FENs & intermediate FENs)
    excluded_fens: set[str] = set()
    for fen in all_fens:
        excluded_fens.add(fen4(fen))
    excluded_puzzle_ids: set[str] = set()
    for p in puzzles_all:
        excluded_puzzle_ids.add(p["id"])
        b = chess.Board(p["fen"])
        excluded_fens.add(fen4(b.fen()))
        for uci in p["moves"]:
            b.push_uci(uci)
            excluded_fens.add(fen4(b.fen()))

    with open(out_dir / "excluded_eval.pkl", "wb") as f:
        pickle.dump({"fens4": excluded_fens, "puzzle_ids": excluded_puzzle_ids}, f)
    print(f"Saved exclusion set: {len(excluded_fens):,} FENs, {len(excluded_puzzle_ids):,} puzzle IDs")


if __name__ == "__main__":
    build_eval_sets()
