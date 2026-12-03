# Salmon

**Salmon** is a neural chess next-move prediction model built on a 64-square Chessformer architecture with **Smolgen** dynamic position-dependent attention biases, **MA-gating**, a **bilinear from-to + promotion policy head**, a **MultiPV action-value $$Q$$-head**, an **HL-Gauss 128-bin + WDL state-value head**, and **training-only 2-ply / 3-ply Stockfish PV lookahead heads**.

## Architecture Highlights

- **Side-to-Move Canonical 64-Square Tokenization**: Vertically flips Black-to-move positions (`sq ^ 56`) with rich piece, castling, en-passant, king-relative geometry, and Lc0-style global board context embeddings.
- **Smolgen + 2D Relative Attention + QK-Norm**: Dynamic per-position attention logit biases (`64×64` per head) combined with static 2D `(dr, df)` relative biases and SwiGLU feed-forward blocks.
- **1,880-Move Exact Bilinear Move Heads**: Covers all 1,792 legal queen-ray & knight moves plus all 88 explicit pawn promotions (`Q/R/B/N`), powering both the Policy head and the MultiPV Action-Value $$Q$$-head.
- **Multi-Task Stockfish Distillation**: Trained on tens of millions of depth 20–60+ Stockfish MultiPV evaluations (`Lichess/chess-position-evaluations`) and disjoint 40-meganode Lichess tactical puzzles, with hard/soft MultiPV policy distillation, HL-Gauss categorical value targets, and 2-ply/3-ply PV continuation supervision.
- **Dual-Mode Inference**: Instant single-forward-pass next-move prediction (`search_nodes=1`, optional Policy+$$Q$$ fusion) plus optional GPU-batched PUCT tree search (`search_nodes > 1`).

## Quickstart

```python
import chess
from salmon import SalmonEngine

engine = SalmonEngine.from_pretrained("checkpoints/latest")
board = chess.Board()
pred = engine.predict_move(board, search_nodes=1)
print(pred.move.uci(), f"win_prob={pred.win_prob:.3f}", pred.top_moves[:3])
```

## Checkpoints & Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for the complete checkpoint progression across DeepMind ChessBench Action-Value, Lichess Tactical Puzzles (Elo 400–2867), and calibrated Stockfish 19 head-to-head matches.
