"""Standardized benchmark evaluation suite for Salmon checkpoints.

Measures:
1. ChessBench Action-Value Test (Top-1, Top-3, Win-Prob Regret, Kendall's tau, Value MAE, Illegal Mass)
2. DeepMind / Lichess Tactical Puzzles (Full-sequence solve rate per Elo band + MLE Puzzle Elo)
3. Stockfish 19 Head-to-Head Matches (W/D/L, Elo estimate, optional ACPL & blunder rate)
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
import numpy as np
from scipy.stats import kendalltau

from .encoding import cp_mate_to_win_prob, decode_move, encode_move_uci, legal_move_mask
from .engine import SalmonEngine


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(center - half, 5), round(center + half, 5)


def _estimate_puzzle_elo(ratings: List[int], solved: List[bool]) -> Tuple[float, float, float]:
    """Compute exact MLE puzzle Elo rating via logistic model P(solve) = 1 / (1 + 10^((r - E)/400))."""
    r_arr = np.asarray(ratings, dtype=np.float64)
    y_sum = float(sum(solved))
    n = len(ratings)
    if y_sum <= 0.5:
        return float(r_arr.min() - 400.0), float(r_arr.min() - 600.0), float(r_arr.min() - 200.0)
    if y_sum >= n - 0.5:
        return float(r_arr.max() + 400.0), float(r_arr.max() + 200.0), float(r_arr.max() + 600.0)

    lo, hi = 0.0, 4000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.power(10.0, (r_arr - mid) / 400.0))
        if p.sum() < y_sum:
            lo = mid
        else:
            hi = mid
    elo = 0.5 * (lo + hi)
    p = 1.0 / (1.0 + np.power(10.0, (r_arr - elo) / 400.0))
    # Fisher information I(E) = (ln(10)/400)^2 * sum(p*(1-p))
    c = math.log(10.0) / 400.0
    info = (c * c) * float((p * (1.0 - p)).sum())
    se = 1.0 / math.sqrt(max(info, 1e-12))
    return float(elo), float(elo - 1.96 * se), float(elo + 1.96 * se)


def eval_chessbench_av(
    engine: SalmonEngine,
    jsonl_path: str,
    batch_size: int = 256,
    q_fusion_alpha: Optional[float] = None,
    max_positions: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate pure 1-pass move prediction and value estimation on ChessBench Action-Value test set."""
    items = []
    with open(jsonl_path) as f:
        for line in f:
            items.append(json.loads(line))
            if max_positions is not None and len(items) >= max_positions:
                break

    t0 = time.time()
    top1_hits = 0
    top3_hits = 0
    regrets: List[float] = []
    blunders_010 = 0
    blunders_020 = 0
    val_errors: List[float] = []
    taus_pol: List[float] = []
    taus_q: List[float] = []
    illegal_masses: List[float] = []

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        boards = [chess.Board(it["fen"]) for it in chunk]
        pol_b, q_b, wp_b, _ = engine.evaluate_batch(boards)

        for i, (it, board) in enumerate(zip(chunk, boards)):
            is_black = board.turn == chess.BLACK
            mask = legal_move_mask(board)

            # Illegal probability mass before masking (checks how well model learned rules)
            raw_pol = pol_b[i]
            raw_max = raw_pol.max()
            raw_exp = np.exp(raw_pol - raw_max)
            raw_probs = raw_exp / max(raw_exp.sum(), 1e-12)
            illegal_masses.append(float(raw_probs[~mask].sum()))

            pol_probs, scores = engine._combine_scores(
                raw_pol,
                q_b[i] if q_b is not None else None,
                mask,
                q_fusion_alpha=q_fusion_alpha,
            )

            # Ground truth map: move_uci -> Stockfish win_prob
            gt_moves = it["moves"]
            gt_map = {m: w for m, w in gt_moves}
            best_wp = float(it["best_wp"])

            legal_idx = np.flatnonzero(mask)
            ranked_idx = legal_idx[np.argsort(scores[legal_idx])[::-1]]
            pred_uci_top3 = [decode_move(int(idx), is_black).uci() for idx in ranked_idx[:3]]

            pred_wp = gt_map.get(pred_uci_top3[0], 0.0)
            regret = max(0.0, best_wp - pred_wp)
            regrets.append(regret)
            if regret > 0.10:
                blunders_010 += 1
            if regret > 0.20:
                blunders_020 += 1

            # Tie-aware Top-1 / Top-3 (within 1e-4 win prob of Stockfish's best move)
            optimal_set = {m for m, w in gt_moves if best_wp - w <= 1e-4}
            if pred_uci_top3[0] in optimal_set:
                top1_hits += 1
            if any(m in optimal_set for m in pred_uci_top3):
                top3_hits += 1

            val_errors.append(abs(float(wp_b[i]) - best_wp))

            # Kendall's tau across all evaluated legal moves
            if len(gt_moves) >= 2:
                gt_vals = [w for _, w in gt_moves]
                idxs = [encode_move_uci(m, is_black) for m, _ in gt_moves]
                pred_sc = [float(scores[idx]) for idx in idxs]
                tau, _ = kendalltau(gt_vals, pred_sc)
                if not math.isnan(tau):
                    taus_pol.append(float(tau))
                if q_b is not None:
                    q_sc = [float(q_b[i][idx]) for idx in idxs]
                    tau_q, _ = kendalltau(gt_vals, q_sc)
                    if not math.isnan(tau_q):
                        taus_q.append(float(tau_q))

    n = len(items)
    dt = time.time() - t0
    return {
        "n_positions": n,
        "top1_acc": round(top1_hits / n, 5),
        "top3_acc": round(top3_hits / n, 5),
        "mean_wp_regret": round(float(np.mean(regrets)), 5),
        "median_wp_regret": round(float(np.median(regrets)), 5),
        "blunder_rate_010": round(blunders_010 / n, 5),
        "blunder_rate_020": round(blunders_020 / n, 5),
        "kendall_tau": round(float(np.mean(taus_pol)) if taus_pol else 0.0, 5),
        "kendall_tau_q": round(float(np.mean(taus_q)) if taus_q else 0.0, 5),
        "value_mae": round(float(np.mean(val_errors)), 5),
        "illegal_prob_mass": round(float(np.mean(illegal_masses)), 6),
        "elapsed_sec": round(dt, 2),
    }


def eval_puzzles(
    engine: SalmonEngine,
    puzzles_json_path: str,
    batch_size: int = 256,
    q_fusion_alpha: Optional[float] = None,
    search_nodes: int = 1,
    rerank_top_k: int = 0,
    max_puzzles: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate full-sequence tactical puzzle solving (all solver plies must match or deliver mate)."""
    with open(puzzles_json_path) as f:
        puzzles = json.load(f)
    if max_puzzles is not None:
        puzzles = puzzles[:max_puzzles]

    t0 = time.time()
    n = len(puzzles)
    solved = [False] * n
    ratings = [int(p["rating"]) for p in puzzles]

    if search_nodes == 1 and rerank_top_k <= 1:
        # Step through all active puzzles in lockstep batches for blazing GPU speed!
        # Lichess / DeepMind puzzles.csv convention: moves[0] is the opponent's blunder/setup move;
        # the solver predicts moves[1], moves[3], moves[5], ...
        active = []
        for idx, p in enumerate(puzzles):
            b0 = chess.Board(p["fen"])
            moves = p["moves"]
            if len(moves) < 2:
                continue
            b0.push_uci(moves[0])
            active.append((idx, b0, moves, 1))

        while active:
            next_active = []
            for start in range(0, len(active), batch_size):
                chunk = active[start : start + batch_size]
                boards = [item[1] for item in chunk]
                pol_b, q_b, _, _ = engine.evaluate_batch(boards)

                for i, (pidx, board, moves, step) in enumerate(chunk):
                    mask = legal_move_mask(board)
                    _, scores = engine._combine_scores(
                        pol_b[i],
                        q_b[i] if q_b is not None else None,
                        mask,
                        q_fusion_alpha=q_fusion_alpha,
                    )
                    legal_idx = np.flatnonzero(mask)
                    chosen_idx = int(legal_idx[np.argmax(scores[legal_idx])])
                    pred_mv = decode_move(chosen_idx, board.turn == chess.BLACK)

                    expected_uci = moves[step]
                    # Accept either exact solution move or any immediate checkmate
                    b_test = board.copy(stack=False)
                    b_test.push(pred_mv)
                    if pred_mv.uci() == expected_uci or b_test.is_checkmate():
                        if b_test.is_checkmate() or step + 1 >= len(moves):
                            solved[pidx] = True
                        else:
                            # Apply opponent reply move (step + 1)
                            b_test.push_uci(moves[step + 1])
                            if step + 2 >= len(moves):
                                solved[pidx] = True
                            else:
                                next_active.append((pidx, b_test, moves, step + 2))
            active = next_active
    else:
        for idx, p in enumerate(puzzles):
            board = chess.Board(p["fen"])
            moves = p["moves"]
            if len(moves) < 2:
                continue
            board.push_uci(moves[0])
            ok = True
            for step in range(1, len(moves), 2):
                pred = engine.predict_move(
                    board,
                    search_nodes=search_nodes,
                    rerank_top_k=rerank_top_k,
                    q_fusion_alpha=q_fusion_alpha,
                )
                board.push(pred.move)
                if board.is_checkmate():
                    break
                if pred.move.uci() != moves[step]:
                    ok = False
                    break
                if step + 1 < len(moves):
                    board.push_uci(moves[step + 1])
            solved[idx] = ok

    elo, elo_lo, elo_hi = _estimate_puzzle_elo(ratings, solved)

    # Breakdown by 400-Elo rating bands
    band_stats: Dict[str, Dict[str, Any]] = {}
    band_groups: Dict[int, List[bool]] = defaultdict(list)
    for r, s in zip(ratings, solved):
        band = (r // 400) * 400
        band_groups[band].append(s)
    for band in sorted(band_groups):
        arr = band_groups[band]
        band_stats[f"{band}-{band+399}"] = {
            "n": len(arr),
            "solve_rate": round(sum(arr) / len(arr), 4),
        }

    return {
        "n_puzzles": n,
        "search_nodes": search_nodes,
        "solve_rate": round(sum(solved) / n, 5),
        "puzzle_elo": round(elo, 1),
        "puzzle_elo_ci95": [round(elo_lo, 1), round(elo_hi, 1)],
        "by_band": band_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def eval_stockfish_match(
    engine: SalmonEngine,
    stockfish_path: str,
    openings_json_path: str,
    sf_elo: Optional[int] = 2000,
    sf_nodes: Optional[int] = None,
    sf_movetime: float = 0.05,
    n_openings: int = 20,
    search_nodes: int = 1,
    rerank_top_k: int = 0,
    q_fusion_alpha: Optional[float] = None,
    max_plies: int = 200,
    compute_acpl: bool = False,
    acpl_depth: int = 14,
) -> Dict[str, Any]:
    """Play balanced alternating-color games against Stockfish 19 and compute score/Elo/ACPL."""
    with open(openings_json_path) as f:
        openings = json.load(f)[:n_openings]

    sf = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    cfg: Dict[str, Any] = {"Threads": 1, "Hash": 32}
    if sf_elo is not None and sf_nodes is None:
        cfg["UCI_LimitStrength"] = True
        cfg["UCI_Elo"] = int(sf_elo)
    else:
        cfg["UCI_LimitStrength"] = False
    sf.configure(cfg)

    sf_limit = (
        chess.engine.Limit(nodes=int(sf_nodes))
        if sf_nodes is not None
        else chess.engine.Limit(time=float(sf_movetime))
    )

    wins = 0
    draws = 0
    losses = 0
    salmon_positions_and_moves: List[Tuple[str, str]] = []
    t0 = time.time()

    try:
        for op in openings:
            for salmon_color in (chess.WHITE, chess.BLACK):
                board = chess.Board(op["fen"])
                plies = 0
                while not board.is_game_over(claim_draw=True) and plies < max_plies:
                    if board.turn == salmon_color:
                        pred = engine.predict_move(
                            board,
                            search_nodes=search_nodes,
                            rerank_top_k=rerank_top_k,
                            q_fusion_alpha=q_fusion_alpha,
                        )
                        if compute_acpl:
                            salmon_positions_and_moves.append((board.fen(), pred.move.uci()))
                        board.push(pred.move)
                    else:
                        res = sf.play(board, sf_limit)
                        assert res.move is not None
                        board.push(res.move)
                    plies += 1

                outcome = board.outcome(claim_draw=True)
                if outcome is None or outcome.winner is None:
                    draws += 1
                elif outcome.winner == salmon_color:
                    wins += 1
                else:
                    losses += 1

        # Optional ACPL computation using full-strength Stockfish at fixed depth
        acpl_stats: Dict[str, Any] = {}
        if compute_acpl and salmon_positions_and_moves:
            sf.configure({"UCI_LimitStrength": False})
            # Sample up to 300 moves evenly if long match
            sample = salmon_positions_and_moves
            if len(sample) > 300:
                step = len(sample) / 300.0
                sample = [sample[int(i * step)] for i in range(300)]

            cp_losses: List[float] = []
            wp_losses: List[float] = []
            blunders_200 = 0
            for fen, uci in sample:
                b = chess.Board(fen)
                is_black = b.turn == chess.BLACK
                info_best = sf.analyse(b, chess.engine.Limit(depth=acpl_depth))
                sc_best = info_best["score"].white()
                cp_b = sc_best.score(mate_score=10000)
                wp_b = cp_mate_to_win_prob(
                    None if sc_best.is_mate() else sc_best.score(),
                    sc_best.mate() if sc_best.is_mate() else None,
                    is_black,
                )

                b.push_uci(uci)
                info_after = sf.analyse(b, chess.engine.Limit(depth=acpl_depth))
                sc_after = info_after["score"].white()
                cp_a = sc_after.score(mate_score=10000)
                wp_a = cp_mate_to_win_prob(
                    None if sc_after.is_mate() else sc_after.score(),
                    sc_after.mate() if sc_after.is_mate() else None,
                    is_black,
                )

                # Perspective-adjusted CP loss clamped to [0, 1000]
                if is_black:
                    cpl = max(0.0, min(1000.0, float(cp_a - cp_b)))
                else:
                    cpl = max(0.0, min(1000.0, float(cp_b - cp_a)))
                cp_losses.append(cpl)
                wp_losses.append(max(0.0, wp_b - wp_a))
                if cpl >= 200.0:
                    blunders_200 += 1

            acpl_stats = {
                "acpl": round(float(np.mean(cp_losses)), 2),
                "median_cpl": round(float(np.median(cp_losses)), 2),
                "mean_move_wp_loss": round(float(np.mean(wp_losses)), 5),
                "blunder_rate_200cp": round(blunders_200 / len(cp_losses), 4),
                "acpl_n_moves": len(cp_losses),
            }
    finally:
        sf.quit()

    total_games = wins + draws + losses
    score = (wins + 0.5 * draws) / max(1, total_games)
    # Regularized logistic Elo diff relative to opponent
    s_clip = max(0.01, min(0.99, score))
    elo_diff = -400.0 * math.log10((1.0 / s_clip) - 1.0)
    est_elo = (float(sf_elo) + elo_diff) if (sf_elo is not None and sf_nodes is None) else None

    out: Dict[str, Any] = {
        "opponent": f"Stockfish19_Elo{sf_elo}" if sf_nodes is None else f"Stockfish19_nodes{sf_nodes}",
        "search_nodes": search_nodes,
        "games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": round(score, 4),
        "elo_diff": round(elo_diff, 1),
        "estimated_elo": round(est_elo, 1) if est_elo is not None else None,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out.update(acpl_stats)
    return out
