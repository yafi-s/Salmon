"""Write the fixtures that cpp/tests/test_cpp_parity.cpp checks against the Python engine.

No model weights are needed. Two files are written to --out-dir:

  encoding.tsv  FEN, 64 squares, 5 meta bits, en-passant square, every legal move with its index.
                Positions come from random playouts, so each Python board carries a move stack.
  search.tsv    start FEN, moves, node budget, batch size, then the best move and win probability
                Python's PUCT returns when a deterministic hash stands in for the network.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List, Tuple

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmon.encoding import NUM_MOVES, encode_board_compact, encode_move
from salmon.engine import SalmonEngine

EDGE_FENS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",  # Kiwipete
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1",  # asymmetric castling rights
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1",
    "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
    "8/8/8/8/k2Pp2Q/8/8/3K4 b - - 0 1",  # d4 pawn cannot be taken en passant (pinned rank)
    "1n1n3k/P1P4p/8/8/8/8/p1p4P/1N1N3K w - - 0 1",  # push and capture promotions, all four pieces
    "1n1n3k/P1P4p/8/8/8/8/p1p4P/1N1N3K b - - 0 1",
]


class HashNetEngine(SalmonEngine):
    """SalmonEngine whose network is a hash of the encoded board (mirrors HashBackend in C++)."""

    def __init__(self) -> None:
        self.q_fusion_alpha = 0.0
        self.boards_evaluated = 0

    def evaluate_batch(self, boards: List[chess.Board]):
        self.boards_evaluated += len(boards)
        policy = np.empty((len(boards), NUM_MOVES), dtype=np.float32)
        win_prob = np.empty(len(boards), dtype=np.float32)
        idx = np.arange(NUM_MOVES, dtype=np.uint32) * np.uint32(2654435761)
        for i, board in enumerate(boards):
            squares, meta, ep = encode_board_compact(board)
            h = 2166136261
            for v in (*squares.tolist(), meta, ep):
                h = ((h ^ v) * 16777619) & 0xFFFFFFFF
            x = np.uint32(h) ^ idx
            x ^= x >> np.uint32(15)
            x *= np.uint32(2246822519)
            x ^= x >> np.uint32(13)
            policy[i] = (x & np.uint32(0xFFFFF)).astype(np.float32) / 262144.0
            win_prob[i] = ((h >> 7) & 0xFFFF) / 65536.0 * 0.75 + 0.125
        wdl = np.stack([win_prob, np.zeros_like(win_prob), 1.0 - win_prob], axis=1)
        return policy, None, win_prob, wdl


def playout_boards(n_games: int, plies: int, seed: int) -> List[Tuple[str, chess.Board]]:
    """(start FEN, board with its move stack) for every ply of seeded random games."""
    rng = random.Random(seed)
    out = []
    for g in range(n_games):
        start = EDGE_FENS[g % len(EDGE_FENS)]
        board = chess.Board(start)
        for _ in range(plies):
            if not any(board.legal_moves):
                break
            out.append((start, board.copy()))
            board.push(rng.choice(list(board.legal_moves)))
    return out


def encoding_line(board: chess.Board) -> str:
    squares, meta, ep = encode_board_compact(board)
    is_black = board.turn == chess.BLACK
    moves = ",".join(f"{m.uci()}:{encode_move(m, is_black)}" for m in board.legal_moves)
    bits = " ".join(str((meta >> b) & 1) for b in range(5))
    return "\t".join([board.fen(), " ".join(map(str, squares.tolist())), bits, str(ep), moves])


def write_fixtures(out_dir: Path, n_games: int = 60, plies: int = 60, n_search: int = 60, seed: int = 7) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    positions = playout_boards(n_games, plies, seed)
    with open(out_dir / "encoding.tsv", "w") as f:
        for _, board in positions:
            f.write(encoding_line(board) + "\n")

    engine = HashNetEngine()
    rng = random.Random(seed + 1)
    searched = [(s, b) for s, b in positions if b.legal_moves.count() > 1]
    chosen = rng.sample(searched, min(n_search, len(searched)))
    with open(out_dir / "search.tsv", "w") as f:
        for i, (start, board) in enumerate(chosen):
            nodes, batch = ((64, 4), (400, 8))[i % 2]
            pred = engine.predict_move(board, search_nodes=nodes)
            moves = " ".join(m.uci() for m in board.move_stack)
            f.write(f"{start}\t{moves}\t{nodes}\t{batch}\t{pred.move.uci()}\t{pred.win_prob:.6f}\n")
    return {
        "encoding_positions": len(positions),
        "encoding_moves": sum(b.legal_moves.count() for _, b in positions),
        "search_positions": len(chosen),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    print(write_fixtures(parser.parse_args().out_dir))
