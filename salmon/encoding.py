"""Canonical 64-square board encoding and 1,880-move vocabulary for Salmon."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np
import torch

# Piece type mapping in canonical (side-to-move) frame:
# 0 = empty
# 1..6 = side-to-move: P, N, B, R, Q, K
# 7..12 = opponent:    P, N, B, R, Q, K
PIECE_TO_CHANNEL = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6,
}

PROMO_PIECES = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
PROMO_CHARS = ("q", "r", "b", "n")
CHAR_TO_PROMO_OFFSET = {"q": 1, "r": 2, "b": 3, "n": 4}  # 0 = non-promotion

# Vertical rank flip table: sq ^ 56 flips rank (0<->7, 1<->6, ...) and preserves file.
FLIP_SQ = np.array([sq ^ 56 for sq in range(64)], dtype=np.int64)


def _build_move_tables() -> Tuple[
    Dict[Tuple[int, int, int], int],
    List[Tuple[int, int, int]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build exact 1,880-move canonical vocabulary.

    1,792 non-promotion moves (all queen-ray and knight-jump (from, to) pairs,
    which includes king moves, pawn pushes/captures, and standard castling e1g1/e1c1)
    + 88 explicit pawn-promotion moves (22 valid rank-6 -> rank-7 transitions x 4 pieces).
    """
    move_to_idx: Dict[Tuple[int, int, int], int] = {}
    idx_to_move: List[Tuple[int, int, int]] = []

    # 1. All queen rays + knight jumps (non-promotion: promo_type = 0)
    for from_sq in range(64):
        fr, ff = divmod(from_sq, 8)
        for to_sq in range(64):
            if from_sq == to_sq:
                continue
            tr, tf = divmod(to_sq, 8)
            dr, df = abs(tr - fr), abs(tf - ff)
            is_queen = (dr == 0) or (df == 0) or (dr == df)
            is_knight = (dr == 2 and df == 1) or (dr == 1 and df == 2)
            if is_queen or is_knight:
                key = (from_sq, to_sq, 0)
                move_to_idx[key] = len(idx_to_move)
                idx_to_move.append(key)

    assert len(idx_to_move) == 1792, f"Expected 1792 base moves, got {len(idx_to_move)}"

    # 2. All 22 x 4 = 88 canonical pawn promotion moves (rank 6 -> rank 7, |df| <= 1)
    for ff in range(8):
        from_sq = 6 * 8 + ff  # rank 6 (0-indexed)
        for df in (-1, 0, 1):
            tf = ff + df
            if 0 <= tf < 8:
                to_sq = 7 * 8 + tf  # rank 7 (0-indexed)
                for promo_id in (1, 2, 3, 4):  # Q, R, B, N
                    key = (from_sq, to_sq, promo_id)
                    move_to_idx[key] = len(idx_to_move)
                    idx_to_move.append(key)

    assert len(idx_to_move) == 1880, f"Expected 1880 total moves, got {len(idx_to_move)}"

    move_from = np.array([m[0] for m in idx_to_move], dtype=np.int64)
    move_to = np.array([m[1] for m in idx_to_move], dtype=np.int64)
    move_promo = np.array([m[2] for m in idx_to_move], dtype=np.int64)
    return move_to_idx, idx_to_move, move_from, move_to, move_promo


MOVE_TO_IDX, IDX_TO_MOVE, MOVE_FROM_SQ, MOVE_TO_SQ, MOVE_PROMO_TYPE = _build_move_tables()
NUM_MOVES = len(IDX_TO_MOVE)  # 1880

# Fast UCI string lookup for canonical frame (and flipped frame)
UCI_TO_CANON_IDX: Dict[str, int] = {}
UCI_TO_FLIP_IDX: Dict[str, int] = {}
for _idx, (_f, _t, _p) in enumerate(IDX_TO_MOVE):
    _ps = "" if _p == 0 else PROMO_CHARS[_p - 1]
    _uci_w = chess.square_name(_f) + chess.square_name(_t) + _ps
    _uci_b = chess.square_name(_f ^ 56) + chess.square_name(_t ^ 56) + _ps
    UCI_TO_CANON_IDX[_uci_w] = _idx
    UCI_TO_FLIP_IDX[_uci_b] = _idx


def encode_move_uci(uci: str, is_black_to_move: bool) -> int:
    """Encode a UCI move string into canonical move index [0, 1879]."""
    return UCI_TO_FLIP_IDX[uci] if is_black_to_move else UCI_TO_CANON_IDX[uci]


def encode_move(move: chess.Move, is_black_to_move: bool) -> int:
    """Encode a python-chess Move into canonical move index [0, 1879]."""
    f = move.from_square ^ 56 if is_black_to_move else move.from_square
    t = move.to_square ^ 56 if is_black_to_move else move.to_square
    if move.promotion is None:
        p = 0
    else:
        p = PROMO_PIECES.index(move.promotion) + 1
    return MOVE_TO_IDX[(f, t, p)]


def decode_move(idx: int, is_black_to_move: bool) -> chess.Move:
    """Decode a canonical move index [0, 1879] back to a python-chess Move."""
    f, t, p = IDX_TO_MOVE[idx]
    if is_black_to_move:
        f ^= 56
        t ^= 56
    promo = None if p == 0 else PROMO_PIECES[p - 1]
    return chess.Move(f, t, promotion=promo)


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return boolean mask of shape (NUM_MOVES,) for all legal moves in canonical frame."""
    mask = np.zeros(NUM_MOVES, dtype=np.bool_)
    is_black = board.turn == chess.BLACK
    for mv in board.legal_moves:
        mask[encode_move(mv, is_black)] = True
    return mask


def encode_board_compact(board: chess.Board) -> Tuple[np.ndarray, int, int]:
    """Encode a chess.Board into compact canonical representation.

    Returns:
        squares: uint8[64] with values in 0..12 (0=empty, 1..6=us, 7..12=them)
        meta: uint8 bitmask:
            bit 0: us kingside castling
            bit 1: us queenside castling
            bit 2: them kingside castling
            bit 3: them queenside castling
            bit 4: original side-to-move was black
        ep_sq: uint8 in 0..63 (canonical en-passant square) or 255 if none

    The square is set only when an en-passant capture is legal, which is how the training FENs,
    `board.fen()` and the C++ engine write it. `board.ep_square` alone is set after every double
    pawn push, a feature value the network never saw in training.
    """
    turn = board.turn
    is_black = turn == chess.BLACK
    squares = np.zeros(64, dtype=np.uint8)

    for sq, piece in board.piece_map().items():
        csq = sq ^ 56 if is_black else sq
        ch = PIECE_TO_CHANNEL[piece.piece_type]
        if piece.color != turn:
            ch += 6
        squares[csq] = ch

    meta = 0
    if board.has_kingside_castling_rights(turn):
        meta |= 1
    if board.has_queenside_castling_rights(turn):
        meta |= 2
    if board.has_kingside_castling_rights(not turn):
        meta |= 4
    if board.has_queenside_castling_rights(not turn):
        meta |= 8
    if is_black:
        meta |= 16

    if board.ep_square is not None and board.has_legal_en_passant():
        ep_sq = int(board.ep_square ^ 56 if is_black else board.ep_square)
    else:
        ep_sq = 255

    return squares, meta, ep_sq


# Fast FEN parser directly to compact canonical representation (avoids full python-chess overhead in bulk packing)
_FEN_PIECE_W = {
    "P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6,
    "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12,
}
_FEN_PIECE_B = {
    "p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6,
    "P": 7, "N": 8, "B": 9, "R": 10, "Q": 11, "K": 12,
}


def encode_fen_fast(fen: str) -> Tuple[np.ndarray, int, int, bool]:
    """Fast pure-Python FEN -> (squares_uint8[64], meta_uint8, ep_sq_uint8, is_black).

    Matches encode_board_compact(chess.Board(fen)) bit-for-bit when the FEN's en-passant field is
    normalized (set only if a capture is legal), as in the Lichess training data and `board.fen()`.
    """
    parts = fen.split()
    placement = parts[0]
    is_black = parts[1] == "b"
    castling = parts[2]
    ep_str = parts[3]

    squares = np.zeros(64, dtype=np.uint8)
    pmap = _FEN_PIECE_B if is_black else _FEN_PIECE_W

    rank = 7
    file_idx = 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file_idx = 0
        elif "1" <= ch <= "8":
            file_idx += ord(ch) - 48
        else:
            sq = rank * 8 + file_idx
            csq = sq ^ 56 if is_black else sq
            squares[csq] = pmap[ch]
            file_idx += 1

    meta = 0
    if not is_black:
        if "K" in castling:
            meta |= 1
        if "Q" in castling:
            meta |= 2
        if "k" in castling:
            meta |= 4
        if "q" in castling:
            meta |= 8
    else:
        if "k" in castling:
            meta |= 1
        if "q" in castling:
            meta |= 2
        if "K" in castling:
            meta |= 4
        if "Q" in castling:
            meta |= 8
        meta |= 16

    if ep_str != "-" and len(ep_str) == 2:
        ef = ord(ep_str[0]) - ord("a")
        er = ord(ep_str[1]) - ord("1")
        sq = er * 8 + ef
        ep_sq = sq ^ 56 if is_black else sq
    else:
        ep_sq = 255

    return squares, meta, ep_sq, is_black


def pack_squares_nibbles(squares: np.ndarray) -> np.ndarray:
    """Pack uint8[64] (values 0..12) into uint8[32] (2 squares per byte)."""
    return (squares[0::2] | (squares[1::2] << 4)).astype(np.uint8)


def unpack_squares_nibbles(nibbles: np.ndarray) -> np.ndarray:
    """Unpack uint8[..., 32] into uint8[..., 64]."""
    out = np.empty(nibbles.shape[:-1] + (64,), dtype=np.uint8)
    out[..., 0::2] = nibbles & 0x0F
    out[..., 1::2] = (nibbles >> 4) & 0x0F
    return out


def cp_mate_to_win_prob(
    cp: Optional[int],
    mate: Optional[int],
    is_black_to_move: bool,
    scale: float = 0.00368208,
) -> float:
    """Convert White-POV Stockfish (cp, mate) to side-to-move win probability in [0, 1].

    Uses the Lichess / Stockfish logistic calibration:
        W(cp) = 1 / (1 + exp(-0.00368208 * cp_stm))
    Mate scores map smoothly near 1.0 (for winning mate) or 0.0 (for losing mate),
    preserving preference for faster mates.
    """
    if mate is not None:
        m = -mate if is_black_to_move else mate
        if m > 0:
            # Forced win in m moves: map strictly in (0.995, 1.0], preferring faster mates
            return max(0.995, 1.0 - 0.0002 * min(m, 25))
        elif m < 0:
            return min(0.005, 0.0002 * min(-m, 25))
        else:
            return 0.5
    if cp is None:
        return 0.5
    cp_stm = -cp if is_black_to_move else cp
    x = max(-10000.0, min(10000.0, float(cp_stm)))
    return 1.0 / (1.0 + math.exp(-scale * x))


def stockfish_wdl_from_cp_mate(
    cp: Optional[int],
    mate: Optional[int],
    is_black_to_move: bool,
    material: int = 58,
) -> Tuple[float, float, float]:
    """Approximate Stockfish WDL (win, draw, loss) probabilities from side-to-move perspective.

    Based on Stockfish's official polynomial WDL model (Stockfish 16/17).
    """
    if mate is not None:
        m = -mate if is_black_to_move else mate
        if m > 0:
            return (1.0, 0.0, 0.0)
        elif m < 0:
            return (0.0, 0.0, 1.0)
        return (0.0, 1.0, 0.0)
    if cp is None:
        return (0.0, 1.0, 0.0)

    cp_stm = -cp if is_black_to_move else cp
    # Stockfish WDL polynomial (material normalized around 58)
    m = max(17.0, min(78.0, float(material))) / 58.0
    a = (((-37.45051876 * m + 121.19101539) * m - 132.78783573) * m + 420.70576692)
    b = (((90.26261072 * m - 137.26549898) * m + 71.10130540) * m + 51.35259597)
    v = max(-4000.0, min(4000.0, float(cp_stm) * 2.08))  # internal units ~ 2.08 * cp
    win = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, (a - v) / b))))
    loss = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, (a + v) / b))))
    draw = max(0.0, 1.0 - win - loss)
    s = win + draw + loss
    return (win / s, draw / s, loss / s)


def boards_to_tensors(
    boards: List[chess.Board],
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-encode a list of python-chess Boards into model input tensors."""
    n = len(boards)
    sq_arr = np.empty((n, 64), dtype=np.uint8)
    meta_arr = np.empty(n, dtype=np.uint8)
    ep_arr = np.empty(n, dtype=np.uint8)
    for i, b in enumerate(boards):
        sq, m, ep = encode_board_compact(b)
        sq_arr[i] = sq
        meta_arr[i] = m
        ep_arr[i] = ep
    return (
        torch.from_numpy(sq_arr).to(device=device, dtype=torch.long),
        torch.from_numpy(meta_arr).to(device=device, dtype=torch.long),
        torch.from_numpy(ep_arr).to(device=device, dtype=torch.long),
    )
