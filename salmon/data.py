"""Compact 64-byte binary shard format, parallel dataset packer, and fast dataloader for Salmon.

Each training position is stored in an exact 64-byte cache-line-aligned NumPy struct:
  - board_nibbles: uint8[32]  (64 squares x 4 bits in canonical side-to-move frame)
  - meta:          uint8      (bits 0..3 castling, bit 4 was_black, bit 5 is_puzzle/no_exact_val)
  - ep_sq:         uint8      (0..63 canonical en-passant square, or 255)
  - depth:         uint8      (Stockfish depth or puzzle rating/15, 0..255)
  - num_multipv:   uint8      (number of valid MultiPV candidate moves stored, 1..5)
  - pv_move2:      uint16     (opponent Stockfish PV reply in opp's canonical frame, or 65535)
  - pv_move3:      uint16     (our Stockfish 3rd-ply follow-up in our canonical frame, or 65535)
  - alt_moves:     uint16[5]  (up to 5 MultiPV moves sorted best-first; alt_moves[0] == best_move)
  - alt_wps:       float16[5] (Stockfish win prob per MultiPV move; alt_wps[0] == state win_prob)
  - wdl_u8:        uint8[3]   (quantized Stockfish W, D, L probabilities summing to ~255)
  - pad:           uint8      (reserved, aligns struct to 64 bytes exact)
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import pickle
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import chess
import numpy as np
import pyarrow.parquet as pq
import torch
import zstandard as zstd

from .encoding import (
    UCI_TO_CANON_IDX,
    UCI_TO_FLIP_IDX,
    cp_mate_to_win_prob,
    encode_fen_fast,
    pack_squares_nibbles,
    stockfish_wdl_from_cp_mate,
    unpack_squares_nibbles,
)

RECORD_DTYPE = np.dtype(
    [
        ("board_nibbles", np.uint8, (32,)),
        ("meta", np.uint8),
        ("ep_sq", np.uint8),
        ("depth", np.uint8),
        ("num_multipv", np.uint8),
        ("pv_move2", np.uint16),
        ("pv_move3", np.uint16),
        ("alt_moves", np.uint16, (5,)),
        ("alt_wps", np.float16, (5,)),
        ("wdl_u8", np.uint8, (3,)),
        ("pad", np.uint8),
    ],
    align=False,
)
assert RECORD_DTYPE.itemsize == 64, f"Expected 64-byte record, got {RECORD_DTYPE.itemsize}"

EMPTY_MOVE = 65535


def _estimate_material_from_squares(squares: np.ndarray) -> int:
    """Rough Stockfish-like material score (pawns=1, N/B=3, R=5, Q=9) for WDL model."""
    # Channels 1..6 and 7..12 map to P, N, B, R, Q, K
    # Quick count using bincount
    counts = np.bincount(squares, minlength=13)
    p = int(counts[1] + counts[7])
    n = int(counts[2] + counts[8])
    b = int(counts[3] + counts[9])
    r = int(counts[4] + counts[10])
    q = int(counts[5] + counts[11])
    return p + 3 * (n + b) + 5 * r + 9 * q


def pack_lichess_parquet_shard(
    parquet_path: str,
    out_bin_path: str,
    excluded_fens4: Set[str],
    min_depth: int = 16,
    max_positions: Optional[int] = None,
) -> Dict[str, int]:
    """Pack a single Lichess/chess-position-evaluations Parquet shard into a 64-byte binary shard.

    Groups consecutive MultiPV rows sharing the same FEN, keeps the highest-depth evaluation set,
    filters out excluded benchmark FENs (zero leakage), and packs up to 5 MultiPV moves + PV2/PV3.
    """
    t0 = time.time()
    pf = pq.ParquetFile(parquet_path)

    # Accumulate chunks of packed records
    chunks: List[np.ndarray] = []
    buf_cap = 262_144
    buf = np.empty(buf_cap, dtype=RECORD_DTYPE)
    buf_len = 0

    total_rows = 0
    total_fens = 0
    kept_positions = 0
    multipv_positions = 0
    skipped_excluded = 0
    skipped_shallow = 0
    skipped_invalid = 0

    cur_fen: Optional[str] = None
    # List of (depth, knodes, cp, mate, line) for current FEN
    cur_rows: List[Tuple[int, int, Optional[int], Optional[int], str]] = []

    def flush_fen() -> None:
        nonlocal buf, buf_len, kept_positions, multipv_positions, skipped_excluded, skipped_shallow, skipped_invalid, total_fens
        if cur_fen is None or not cur_rows:
            return
        total_fens += 1

        # Zero-leakage check against 4-field FEN
        f4 = " ".join(cur_fen.split()[:4])
        if f4 in excluded_fens4:
            skipped_excluded += 1
            return

        # Pick max depth available for this FEN
        max_d = max(r[0] for r in cur_rows)
        if max_d < min_depth:
            skipped_shallow += 1
            return

        # Keep evaluations within 4 plies of max depth (Lichess MultiPV often shares max_d or max_d-1)
        is_black = cur_fen.split()[1] == "b"
        move_map = UCI_TO_FLIP_IDX if is_black else UCI_TO_CANON_IDX
        opp_map = UCI_TO_CANON_IDX if is_black else UCI_TO_FLIP_IDX

        # Deduplicate candidate first-moves, preferring highest (depth, knodes)
        best_by_move: Dict[int, Tuple[int, int, float, Optional[int], Optional[int], List[str]]] = {}
        for depth, knodes, cp, mate, line in cur_rows:
            if depth < max(min_depth, max_d - 4):
                continue
            if not line:
                continue
            toks = line.split()
            m0 = move_map.get(toks[0])
            if m0 is None:
                continue
            wp = cp_mate_to_win_prob(cp, mate, is_black)
            prev = best_by_move.get(m0)
            if prev is None or (depth, knodes) > (prev[0], prev[1]):
                best_by_move[m0] = (depth, knodes, wp, cp, mate, toks)

        if not best_by_move:
            skipped_invalid += 1
            return

        # Sort candidate moves by highest side-to-move win probability (tie-break by depth, knodes)
        ranked = sorted(
            best_by_move.items(),
            key=lambda kv: (kv[1][2], kv[1][0], kv[1][1]),
            reverse=True,
        )[:5]

        try:
            squares, meta, ep_sq, _ = encode_fen_fast(cur_fen)
        except Exception:
            skipped_invalid += 1
            return

        # Best move's PV continuations (m1 = opponent reply, m2 = our follow-up)
        top_info = ranked[0][1]
        top_toks = top_info[5]
        pv2 = opp_map.get(top_toks[1], EMPTY_MOVE) if len(top_toks) >= 2 else EMPTY_MOVE
        pv3 = move_map.get(top_toks[2], EMPTY_MOVE) if len(top_toks) >= 3 else EMPTY_MOVE

        # Compute Stockfish WDL from best move's (cp, mate) and material count
        mat = _estimate_material_from_squares(squares)
        w, d, l = stockfish_wdl_from_cp_mate(top_info[3], top_info[4], is_black, material=mat)

        rec = buf[buf_len]
        rec["board_nibbles"] = pack_squares_nibbles(squares)
        rec["meta"] = meta  # bit 5 == 0 -> exact Stockfish value present
        rec["ep_sq"] = ep_sq
        rec["depth"] = min(255, int(top_info[0]))
        n_mpv = len(ranked)
        rec["num_multipv"] = n_mpv
        rec["pv_move2"] = pv2
        rec["pv_move3"] = pv3

        alt_m = np.full(5, EMPTY_MOVE, dtype=np.uint16)
        alt_w = np.zeros(5, dtype=np.float16)
        for j, (m_idx, info_j) in enumerate(ranked):
            alt_m[j] = m_idx
            alt_w[j] = np.float16(info_j[2])
        rec["alt_moves"] = alt_m
        rec["alt_wps"] = alt_w
        rec["wdl_u8"][0] = int(round(w * 255.0))
        rec["wdl_u8"][1] = int(round(d * 255.0))
        rec["wdl_u8"][2] = int(round(l * 255.0))
        rec["pad"] = 0

        buf_len += 1
        kept_positions += 1
        if n_mpv >= 2:
            multipv_positions += 1

        if buf_len == buf_cap:
            chunks.append(buf.copy())
            buf_len = 0

    cols = ["fen", "line", "depth", "knodes", "cp", "mate"]
    done = False
    for rg_idx in range(pf.num_row_groups):
        if done:
            break
        table = pf.read_row_group(rg_idx, columns=cols)
        fens = table["fen"].to_pylist()
        lines = table["line"].to_pylist()
        depths = table["depth"].to_pylist()
        knodes_l = table["knodes"].to_pylist()
        cps = table["cp"].to_pylist()
        mates = table["mate"].to_pylist()

        for fen, line, depth, kn, cp, mate in zip(fens, lines, depths, knodes_l, cps, mates):
            total_rows += 1
            if fen != cur_fen:
                flush_fen()
                cur_fen = fen
                cur_rows = []
                if max_positions is not None and kept_positions >= max_positions:
                    done = True
                    break
            d_int = int(depth) if depth is not None else 0
            kn_int = int(kn) if kn is not None else 0
            cur_rows.append((d_int, kn_int, cp, mate, line or ""))

    if not done:
        flush_fen()

    if buf_len > 0:
        chunks.append(buf[:buf_len].copy())

    out_path = Path(out_bin_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if chunks:
        all_recs = np.concatenate(chunks, axis=0)
        # Deterministic shuffle inside shard so sequential streaming sees diverse positions
        # (crc32, because str hash() is salted per process and gave a new order on every run)
        rng = np.random.default_rng(zlib.crc32(Path(parquet_path).name.encode()))
        perm = rng.permutation(len(all_recs))
        all_recs = all_recs[perm]
        all_recs.tofile(str(out_path))
    else:
        np.empty(0, dtype=RECORD_DTYPE).tofile(str(out_path))

    return {
        "parquet": str(parquet_path),
        "out_bin": str(out_bin_path),
        "total_rows": total_rows,
        "total_fens": total_fens,
        "kept_positions": kept_positions,
        "multipv_positions": multipv_positions,
        "skipped_excluded": skipped_excluded,
        "skipped_shallow": skipped_shallow,
        "skipped_invalid": skipped_invalid,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def pack_lichess_puzzles_zst(
    zst_path: str,
    out_bin_path: str,
    excluded_fens4: Set[str],
    excluded_puzzle_ids: Set[str],
    min_rating: int = 1000,
    min_popularity: int = 50,
    max_positions: Optional[int] = None,
) -> Dict[str, int]:
    """Pack disjoint high-quality Lichess tactical puzzles into 64-byte binary records.

    In Lichess's raw CSV, Moves[0] is the opponent's blunder/setup move, and
    Moves[1], Moves[3], Moves[5]... are the 40-meganode Stockfish winning tactical replies!
    Meta bit 5 is set to 1 (is_puzzle) so Value/Q losses are masked while Policy & PV2/PV3 train.
    """
    t0 = time.time()
    chunks: List[np.ndarray] = []
    buf_cap = 131_072
    buf = np.empty(buf_cap, dtype=RECORD_DTYPE)
    buf_len = 0

    total_puzzles = 0
    kept_positions = 0
    skipped_excluded = 0
    skipped_quality = 0

    dctx = zstd.ZstdDecompressor()
    with open(zst_path, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", newline="")
            csv_reader = csv.DictReader(text_stream)

            for row in csv_reader:
                total_puzzles += 1
                pid = row["PuzzleId"]
                if pid in excluded_puzzle_ids:
                    skipped_excluded += 1
                    continue

                rating = int(row["Rating"])
                pop = int(row["Popularity"])
                if rating < min_rating or pop < min_popularity:
                    skipped_quality += 1
                    continue

                moves = row["Moves"].split()
                if len(moves) < 2:
                    continue

                board = chess.Board(row["FEN"])
                # Apply opponent's setup move (Moves[0])
                try:
                    board.push_uci(moves[0])
                except Exception:
                    continue

                # Check every puzzle position against excluded_fens4 before keeping any ply
                solver_pl_states = []
                leaked = False
                for step in range(1, len(moves), 2):
                    fen = board.fen()
                    f4 = " ".join(fen.split()[:4])
                    if f4 in excluded_fens4:
                        leaked = True
                        break
                    m0_uci = moves[step]
                    m1_uci = moves[step + 1] if step + 1 < len(moves) else None
                    m2_uci = moves[step + 2] if step + 2 < len(moves) else None
                    solver_pl_states.append((fen, m0_uci, m1_uci, m2_uci))
                    try:
                        board.push_uci(m0_uci)
                        if m1_uci is not None:
                            board.push_uci(m1_uci)
                    except Exception:
                        leaked = True
                        break

                if leaked:
                    skipped_excluded += 1
                    continue

                for fen, m0_uci, m1_uci, m2_uci in solver_pl_states:
                    squares, meta, ep_sq, is_black = encode_fen_fast(fen)
                    move_map = UCI_TO_FLIP_IDX if is_black else UCI_TO_CANON_IDX
                    opp_map = UCI_TO_CANON_IDX if is_black else UCI_TO_FLIP_IDX
                    m0 = move_map.get(m0_uci)
                    if m0 is None:
                        continue
                    pv2 = opp_map.get(m1_uci, EMPTY_MOVE) if m1_uci else EMPTY_MOVE
                    pv3 = move_map.get(m2_uci, EMPTY_MOVE) if m2_uci else EMPTY_MOVE

                    rec = buf[buf_len]
                    rec["board_nibbles"] = pack_squares_nibbles(squares)
                    rec["meta"] = meta | 32  # bit 5 = 1 -> puzzle row (mask value/Q loss!)
                    rec["ep_sq"] = ep_sq
                    rec["depth"] = min(255, rating // 15)
                    rec["num_multipv"] = 1
                    rec["pv_move2"] = pv2
                    rec["pv_move3"] = pv3
                    rec["alt_moves"] = np.array([m0, EMPTY_MOVE, EMPTY_MOVE, EMPTY_MOVE, EMPTY_MOVE], dtype=np.uint16)
                    rec["alt_wps"] = np.array([0.95, 0.0, 0.0, 0.0, 0.0], dtype=np.float16)
                    rec["wdl_u8"] = np.array([242, 13, 0], dtype=np.uint8)
                    rec["pad"] = 0

                    buf_len += 1
                    kept_positions += 1
                    if buf_len == buf_cap:
                        chunks.append(buf.copy())
                        buf_len = 0
                    if max_positions is not None and kept_positions >= max_positions:
                        break

                if max_positions is not None and kept_positions >= max_positions:
                    break

    if buf_len > 0:
        chunks.append(buf[:buf_len].copy())

    out_path = Path(out_bin_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if chunks:
        all_recs = np.concatenate(chunks, axis=0)
        rng = np.random.default_rng(1337)
        all_recs = all_recs[rng.permutation(len(all_recs))]
        all_recs.tofile(str(out_path))
    else:
        np.empty(0, dtype=RECORD_DTYPE).tofile(str(out_path))

    return {
        "zst": str(zst_path),
        "out_bin": str(out_bin_path),
        "total_puzzles": total_puzzles,
        "kept_positions": kept_positions,
        "skipped_excluded": skipped_excluded,
        "skipped_quality": skipped_quality,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def records_to_batch_tensors(
    recs: np.ndarray,
    device: torch.device,
    non_blocking: bool = True,
) -> Dict[str, torch.Tensor]:
    """Vectorized conversion of a structured numpy slice (N,) -> GPU training batch dict."""
    squares = unpack_squares_nibbles(recs["board_nibbles"])  # [B, 64] uint8
    meta_raw = recs["meta"]  # [B] uint8
    is_puzzle = (meta_raw & 32) != 0
    meta_clean = meta_raw & 31  # strip puzzle flag from model input!

    ep_sq = recs["ep_sq"]
    num_multipv = recs["num_multipv"]
    alt_moves = recs["alt_moves"].astype(np.int64)  # [B, 5]
    alt_wps = recs["alt_wps"].astype(np.float32)    # [B, 5]
    best_move = alt_moves[:, 0]
    best_wp = alt_wps[:, 0]
    wdl = recs["wdl_u8"].astype(np.float32) / 255.0
    wdl_sum = np.maximum(wdl.sum(axis=-1, keepdims=True), 1e-6)
    wdl = wdl / wdl_sum

    pv_move2 = recs["pv_move2"].astype(np.int64)
    pv_move3 = recs["pv_move3"].astype(np.int64)

    # Mask value/Q loss cleanly on puzzle rows (which have no exact centipawn/WDL target)
    has_exact_val = (~is_puzzle).astype(np.float32)

    # Depth + tactical criticality importance weight (mean-normalized inside loss)
    # Upweights deeper Stockfish evals (depth 20->45+) and critical MultiPV positions where 2nd move blunders!
    depth_f = recs["depth"].astype(np.float32)
    depth_bonus = np.where(is_puzzle, 0.25, 0.30 * np.clip((depth_f - 18.0) / 28.0, 0.0, 1.0))
    gap = np.where(num_multipv >= 2, np.maximum(0.0, alt_wps[:, 0] - alt_wps[:, 1]), 0.0)
    crit_bonus = np.where((~is_puzzle) & (gap >= 0.08), 0.35, 0.0)
    sample_weight = (1.0 + depth_bonus + crit_bonus).astype(np.float32)

    def _to(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if device.type == "cuda":
            return t.pin_memory().to(device=device, dtype=dtype, non_blocking=non_blocking)
        return t.to(device=device, dtype=dtype)

    return {
        "squares": _to(squares, torch.long),
        "meta": _to(meta_clean, torch.long),
        "ep_sq": _to(ep_sq, torch.long),
        "best_move": _to(best_move, torch.long),
        "best_wp": _to(best_wp, torch.float32),
        "wdl_target": _to(wdl, torch.float32),
        "alt_moves": _to(alt_moves, torch.long),
        "alt_wps": _to(alt_wps, torch.float32),
        "num_multipv": _to(num_multipv, torch.long),
        "pv_move2": _to(pv_move2, torch.long),
        "pv_move3": _to(pv_move3, torch.long),
        "has_exact_val": _to(has_exact_val, torch.float32),
        "sample_weight": _to(sample_weight, torch.float32),
    }


class PackedShardPool:
    """Memory-mapped pool of 64-byte binary shards supporting blazing-fast random/streaming batches."""

    def __init__(
        self,
        eval_shard_paths: Sequence[str],
        puzzle_shard_paths: Sequence[str] = (),
        puzzle_mix_ratio: float = 0.0,
        seed: int = 42,
    ):
        self.eval_mmaps = [np.memmap(p, dtype=RECORD_DTYPE, mode="r") for p in eval_shard_paths]
        self.eval_lengths = [len(m) for m in self.eval_mmaps]
        self.eval_cum = np.cumsum([0] + self.eval_lengths)
        self.total_eval = int(self.eval_cum[-1])

        self.puzzle_mmaps = [np.memmap(p, dtype=RECORD_DTYPE, mode="r") for p in puzzle_shard_paths]
        self.puzzle_lengths = [len(m) for m in self.puzzle_mmaps]
        self.puzzle_cum = np.cumsum([0] + self.puzzle_lengths)
        self.total_puzzle = int(self.puzzle_cum[-1])

        self.puzzle_mix_ratio = puzzle_mix_ratio if self.total_puzzle > 0 else 0.0
        self.rng = np.random.default_rng(seed)

        # Sequential block cursor per shard (reads contiguous chunks of 256 records -> 10x faster disk/RAM throughput!)
        self.eval_cursors = [0 for _ in self.eval_mmaps]
        self.puzzle_cursors = [0 for _ in self.puzzle_mmaps]

    def _sample_from_pool(
        self,
        mmaps: List[np.memmap],
        lengths: List[int],
        cursors: List[int],
        count: int,
        block_size: int = 128,
    ) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=RECORD_DTYPE)
        n_shards = len(mmaps)
        probs = np.array(lengths, dtype=np.float64)
        probs /= probs.sum()

        parts: List[np.ndarray] = []
        rem = count
        while rem > 0:
            take = min(rem, block_size)
            s_idx = int(self.rng.choice(n_shards, p=probs))
            mm = mmaps[s_idx]
            L = lengths[s_idx]
            cur = cursors[s_idx]
            if cur + take > L:
                # Wrap with a fresh random offset so epochs never lock-step
                cur = int(self.rng.integers(0, max(1, L - take)))
            parts.append(np.array(mm[cur : cur + take], copy=True))
            cursors[s_idx] = (cur + take) % L
            rem -= take
        return np.concatenate(parts, axis=0)

    def next_batch(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        n_puz = int(round(batch_size * self.puzzle_mix_ratio))
        n_eval = batch_size - n_puz
        recs_eval = self._sample_from_pool(self.eval_mmaps, self.eval_lengths, self.eval_cursors, n_eval)
        if n_puz > 0:
            recs_puz = self._sample_from_pool(
                self.puzzle_mmaps, self.puzzle_lengths, self.puzzle_cursors, n_puz
            )
            recs = np.concatenate([recs_eval, recs_puz], axis=0)
            recs = recs[self.rng.permutation(len(recs))]
        else:
            recs = recs_eval
        return records_to_batch_tensors(recs, device=device)
