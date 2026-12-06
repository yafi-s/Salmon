# Salmon

**Salmon** is a 67.5M-parameter neural chess next-move prediction model built on a 64-square Chessformer architecture with **Smolgen** dynamic position-dependent attention biases, **MA-gating**, fused SDPA attention, **Muon + AdamW** optimization, a **1,880-move bilinear policy & action-value Q-head**, an **HL-Gauss 128-bin + WDL state-value head**, and **training-only 2-ply / 3-ply Stockfish PV lookahead heads**.

Trained across **117.1M position-steps** drawn from **134.4M unique deep Stockfish MultiPV evaluations** (depth >= 18, median depth 26, p90 depth 57) and **4.0M disjoint 40-meganode Lichess tactical puzzles**, **Salmon v1.0** reaches **2519 calibrated Stockfish 19 Elo with a single forward pass (zero search)**, **2750 Stockfish 19 Elo with a single batched 1-ply top-6 value rerank (~1.5 ms on GPU, 24.9 ACPL vs SF19 2900)**, and **2819 Stockfish 19 Elo with 64-node batched PUCT search**.

At 12,800 PUCT nodes, Salmon reaches **3,459 projected Elo (about 3,500)** on the [cloud match's scale](#puct-12800-cloud-match).

![Salmon Progression](assets/salmon_scaling_progression.png)

## Headline Results (`v1.0-salmon`, 67.5M params)

The held-out evaluations excluded 118,663 evaluation FENs and all 10,000 DeepMind ChessBench puzzle IDs from training.

| Mode | Forward Passes | ChessBench AV Top-1 / Top-3 (10k) | Mean WP Regret / Value MAE (10k) | Lichess Puzzles Solve / Elo | Stockfish 19 Match Record | Calibrated SF19 Elo (95% CI) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| **Pure 1-Pass (`search_nodes=1`)** | 1 | **59.86% / 85.08%** | **0.01147 / 0.0365** | **90.03% / 2300** (10k) | 7W-11D-2L vs 2400; 2W-8D-10L vs 2700 | **2519** (2401–2637) |
| **1-Ply Top-6 Rerank (`rerank_top_k=6`)** | 2 (batched) | — | — | **90.95% / 2401** (2k) | 6W-11D-3L vs 2600; 0W-17D-3L vs 2900 | **2750** (2632–2868) |
| **Batched PUCT-64 (`search_nodes=64`)** | 16 (batched) | — | — | **96.50% / 2596** (400) | 8W-8D-4L vs 2700; 1W-11D-8L vs 3000 | **2819** (2701–2937) |

![Calibrated Stockfish 19 Elo with 95% intervals, alongside average centipawn loss for single pass, top-6 rerank, and PUCT-64](assets/salmon_inference_compute_scaling.png)

### PUCT-12,800 cloud match

| PUCT nodes per move | Games | W–D–L | Score (95% paired interval) | Match-relative Elo (95% paired interval) | Projected Elo (95% paired interval) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12,800 | 20 | 13–7–0 | 16.5/20 (82.5%, 72.5%–92.5%) | +269 (+168 to +436) | **3,459** (3,358–3,626) |

Salmon played 10 openings with both colors against strength-limited Stockfish 19 at a nominal UCI Elo of 3,190 and 50 ms per move. The projection adds the measured Elo gap to the opponent's nominal setting. The intervals resample opening pairs and apply to this match's scale.

![PUCT-12,800 scored 82.5% and reached 3,459 projected Elo on the scale of the cloud match](assets/salmon_puct_12800_match.png)

[Protocol and uncertainty](docs/benchmarks/puct-12800/README.md) · [Game scores](docs/benchmarks/puct-12800/results.json) · [PGNs](docs/benchmarks/puct-12800/games.pgn)

### Held-out puzzle results

![Salmon exact puzzle solve rates by rating band, with separate sample sizes for single pass, top-6 rerank, and PUCT-64](assets/salmon_puzzle_elo_bands.png)

## Quickstart

```python
import chess
from salmon import SalmonEngine

engine = SalmonEngine.from_pretrained("checkpoints/v1.0-salmon")
board = chess.Board()

# 1. Pure single-forward-pass next-move prediction (~1 ms on GPU, 2519 SF19 Elo)
pred_1pass = engine.predict_move(board, search_nodes=1)
print("1-pass:", pred_1pass.move.uci(), f"wp={pred_1pass.win_prob:.3f}", pred_1pass.top_moves[:3])

# 2. Single-batch 1-ply top-6 value rerank (~1.5 ms on GPU, 2750 SF19 Elo)
pred_rerank = engine.predict_move(board, search_nodes=1, rerank_top_k=6)
print("1-ply rerank:", pred_rerank.move.uci(), f"wp={pred_rerank.win_prob:.3f}")

# 3. GPU-batched PUCT-64 search (2819 SF19 Elo, 96.5% puzzle solve rate)
pred_puct = engine.predict_move(board, search_nodes=64)
print("PUCT-64:", pred_puct.move.uci(), f"wp={pred_puct.win_prob:.3f}")
```

## Architecture & Training Summary

- **64-Square Canonical Board Representation**: Side-to-move vertical flip (`sq ^ 56`) encoding 13 piece channels, en-passant, castling rights, static geometry, king-relative coordinates, Lc0-style global piece projection, learned multiplicative-additive square gating (**MA-gating**), and a pre-encoder SwiGLU FFN.
- **Smolgen + 2D Relative Attention + QK-Norm**: 12 Transformer layers (`d_model=512`, `16` heads, `d_ff=1536` SwiGLU) with **Smolgen** dynamic position-dependent `64x64` attention biases, 225 learned 2D `(dr, df)` relative offsets, QK-RMSNorm, and PyTorch fused SDPA.
- **Multi-Task Stockfish MultiPV Distillation**:
  - **1,880-Move Bilinear Policy Head**: Exact legal move vocabulary (1,792 queen-ray & knight moves + 88 explicit promotions), supervised by Stockfish best-move cross-entropy + MultiPV Boltzmann soft-policy KL divergence.
  - **MultiPV Action-Value Q-Head**: Bilinear head supervised across all available Stockfish MultiPV `(move, win_prob)` pairs.
  - **HL-Gauss 128-Bin + WDL Value Head**: Multi-query attention pooling predicting calibrated Stockfish win probability (0.0365 MAE on 10k unseen positions) and WDL probabilities.
  - **Training-Only 2-Ply & 3-Ply PV Lookahead Heads**: Supervise opponent Stockfish reply (`m1`) and 3rd-ply follow-up (`m2`) during training with zero inference cost.
- **Optimization**: `MuonAdamW` (5-step bfloat16 Newton-Schulz orthogonalized momentum on 91.6% of weights + decoupled AdamW on embeddings/norms/heads), depth + tactical-criticality sample weighting, value-masked tactical puzzle mixing (8% main + 16% cooldown), and EMA.

## Documentation

- [**Architecture Specification (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md): Complete tensor flow, canonical 64-square representation, 1,880-move vocabulary, Smolgen dynamic attention bias, multi-task heads, and parameter presets.
- [**Data Pipeline, Losses & Training (`docs/DATA_AND_TRAINING.md`)**](docs/DATA_AND_TRAINING.md): 138.4M-position dataset construction, zero-leakage filtering, 64-byte binary format, multi-task Stockfish MultiPV loss equations, `MuonAdamW` optimizer, and H100 run logs.
- [**Inference Modes & PUCT Search (`docs/INFERENCE_AND_SEARCH.md`)**](docs/INFERENCE_AND_SEARCH.md): Pure 1-pass vs. single-batch 1-ply top-6 reranking vs. GPU-batched PUCT-64 search, Q-fusion analysis, and Stockfish 19 match breakdowns.
- [**Build Log, Ablations & Reproduction (`docs/BUILD_LOG.md`)**](docs/BUILD_LOG.md): Commit-by-commit development history, controlled ablation tables, bug post-mortems, end-to-end reproduction commands, and roadmap.
- [**C++17 UCI Migration & Improvements (`docs/CPP_MIGRATION.md`)**](docs/CPP_MIGRATION.md): Zero-retraining TensorRT-safe ONNX export, Python→C++ architectural and search improvements (bitboards, Zobrist cache, subtree reuse, WDL contempt, async UCI), bug catches, bit-exact verification results, and RTX 3070 scaling profile.
- [**C++17 Build & RTX 3070 Quickstart (`cpp/README.md`)**](cpp/README.md): Build `salmon-uci` with ONNX Runtime CUDA/TensorRT EP or native TensorRT FP16 `.engine`, export `v1.0-salmon` via `scripts/export_onnx.py`, and benchmark with `cutechess-cli`.
- [**Benchmark Progression (`BENCHMARKS.md`)**](BENCHMARKS.md): Complete checkpoint metrics table across ChessBench AV, Lichess Puzzles (400–2867 Elo), and Stockfish 19 ladders.

## Checkpoint History

Every milestone checkpoint is committed in sharded `<75 MB` `bfloat16` `.safetensors` format and tagged (`v0.1` through `v1.0`). See [`BENCHMARKS.md`](BENCHMARKS.md) for the complete ablation and scaling progression.
