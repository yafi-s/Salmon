"""Salmon: Neural Chess Next-Move Prediction Model."""
from .checkpoint import load_checkpoint, save_checkpoint
from .encoding import (
    NUM_MOVES,
    boards_to_tensors,
    cp_mate_to_win_prob,
    decode_move,
    encode_board_compact,
    encode_fen_fast,
    encode_move,
    encode_move_uci,
    legal_move_mask,
    stockfish_wdl_from_cp_mate,
)
from .engine import MovePrediction, SalmonEngine
from .model import SalmonConfig, SalmonModel

__all__ = [
    "NUM_MOVES",
    "MovePrediction",
    "SalmonConfig",
    "SalmonEngine",
    "SalmonModel",
    "boards_to_tensors",
    "cp_mate_to_win_prob",
    "decode_move",
    "encode_board_compact",
    "encode_fen_fast",
    "encode_move",
    "encode_move_uci",
    "legal_move_mask",
    "load_checkpoint",
    "save_checkpoint",
    "stockfish_wdl_from_cp_mate",
]
