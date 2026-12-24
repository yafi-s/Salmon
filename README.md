# Salmon

**Salmon** is a 67.5M-parameter neural chess next-move prediction model built on a 64-square Chessformer architecture with **Smolgen** dynamic position-dependent attention biases, **MA-gating**, fused SDPA attention, **Muon + AdamW** optimization, a **1,880-move bilinear policy & action-value Q-head**, an **HL-Gauss 128-bin + WDL state-value head**, and **training-only 2-ply / 3-ply Stockfish PV lookahead heads**.

Trained for **117.1M position-steps** on **134.4M deep Stockfish MultiPV evaluations** (depth >= 18, median depth 26, p90 depth 57) and **4.0M Lichess puzzle positions**, on one H100. On held-out data, a **single forward pass with no search** picks Stockfish's best move in **59.86%** of 10,000 ChessBench positions and solves **90.03%** of 10,000 Lichess puzzles move for move. With 12,800 search nodes per move it went **13-7-0** against Stockfish 19 limited to `UCI_Elo=3190` at 50 ms per move.

At 12,800 PUCT nodes, Salmon reaches **3,459 projected Elo (about 3,500)** on the [Stockfish 19 match scale](#games-against-strength-limited-stockfish-19).

## Check it yourself on a CPU

```bash
pip install -e ".[eval]"
python scripts/verify_claims.py
```

This loads the checked-in weights and takes about 1 to 2.5 minutes on 4 CPU cores (no GPU, no download). It fails if a result drifts.

| Check | Reproduced on CPU | Published (GPU) |
| --- | ---: | ---: |
| Best-move top-1, first 1,000 ChessBench positions | 61.6% | 61.6% |
| Best-move top-3, same positions | 85.7% | 85.7% |
| Puzzles solved, first 400 | 92.5% | not published for this subset |
| C++ and Python encodings, move indices and search results | identical on 3,535 positions, 60 searches | |

With `--full`, after `python scripts/fetch_eval_sets.py` (153 MB), it runs all 10,000 of each: **59.74%** top-1, **85.01%** top-3 and **90.08%** of puzzles on a CPU. [Raw results and data licenses](docs/benchmarks/cpu-verification/README.md).

![Salmon Progression](assets/salmon_scaling_progression.png)

## Headline results (`v1.0-salmon`, 67.5M params)

| Mode | Positions evaluated per move | ChessBench Top-1 / Top-3 (10k) | Mean win-prob. regret / Value MAE (10k) | Puzzles solved (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| **Single pass (`search_nodes=1`)** | 1 | **59.86% / 85.08%** | **0.01147 / 0.0365** | **90.03%** (89.4–90.6%, n=10,000) |
| **Top-6 rerank (`rerank_top_k=6`)** | up to 7 | — | — | **90.95%** (89.6–92.1%, n=2,000) |
| **PUCT-64 (`search_nodes=64`)** | up to 64 | — | — | **96.50%** (94.2–97.9%, n=400) |

Puzzle rows use different subsets, so compare modes within a rating band (chart below), not across rows.

**How held out is it?** Training dropped all 118,663 evaluation FENs by exact four-field match, and all 10,000 puzzle IDs. That leaves near-duplicates, which an audit counted in the eight training shards: 14.9% of the ChessBench positions have one (colors swapped, different castling or en-passant rights, or a position one move later). Top-1 on the other 8,511 is 59.70%, against 59.74% overall, so they do not explain the result. For the puzzles it is 2.2%. The final checkpoint was also chosen among three candidates using 2,000 of these positions and 2,000 of these puzzles; the candidates were within 0.2 and 1.2 points of each other. [Audit](docs/benchmarks/cpu-verification/README.md#near-duplicate-audit).

### Games against strength-limited Stockfish 19

Stockfish played at 50 ms per move on one CPU thread, and Salmon used a GPU. Each row is 20 games (10 openings, both colors).

| Mode | Opponent `UCI_Elo` | W-D-L | Score | Projected Elo (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Single pass | 2400 | 7-11-2 | 62.5% | **2,519** (2,401–2,637) |
| Single pass | 2700 | 2-8-10 | 30.0% | |
| Top-6 rerank | 2600 | 6-11-3 | 57.5% | **2,750** (2,632–2,868) |
| Top-6 rerank | 2900 | 0-17-3 | 42.5% | |
| PUCT-64 | 2700 | 8-8-4 | 60.0% | **2,819** (2,701–2,937) |
| PUCT-64 | 3000 | 1-11-8 | 32.5% | |
| **PUCT-12,800** | **3190** | **13-7-0** | **82.5%** | **3,459** (3,358–3,626) |

- **Search helps against the same opponent.** At the 2700 setting, 64 nodes raise the score from 30% to 60% (+30 points, 95% CI +8 to +53).
- **PUCT-12,800 beat the 3190 setting.** It won 9 of 10 opening pairs and tied the other (two-sided sign test p = 0.004). The score interval is 72.5–92.5% when resampling opening pairs, or a gap of +269 Elo (+168 to +436) to this opponent.
- **That match was not at equal time.** Salmon's median move took 20.8 s on a T4, about 416 times Stockfish's 50 ms.

**How the projection works.** For PUCT-12,800 it adds the measured gap (+269) to the opponent's nominal 3,190 setting. The other three are fitted to both of their matches. The scale is Stockfish 19's own `UCI_Elo` at 50 ms per move, not FIDE, CCRL or Chess.com, and Stockfish [calibrates it](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands#uci_elo) at 120 s + 1 s. The intervals cover sampling error only. The smaller modes project 64, 195 and 103 points higher from their harder opponent than from their easier one. Ladder games still running after 200 plies counted as draws.

`python scripts/recompute_match_stats.py` replays the match PGN and recomputes every figure in this section.

![Elo on Stockfish 19's nominal scale with 95% sampling intervals, alongside average centipawn loss for single pass, top-6 rerank, and PUCT-64](assets/salmon_inference_compute_scaling.png)

![PUCT-12,800 scored 82.5% against Stockfish 19 at UCI_Elo 3190 and 50 ms per move, for 3,459 projected Elo](assets/salmon_puct_12800_match.png)

[Protocol and uncertainty](docs/benchmarks/puct-12800/README.md) · [Game scores](docs/benchmarks/puct-12800/results.json) · [PGNs](docs/benchmarks/puct-12800/games.pgn)

**Three Python-engine bugs were fixed after these runs** (en-passant input, cached priors in PUCT, mate handling in reranking). On the same puzzles, rerun on a CPU, the fixes change 9,005 to 9,008 of 10,000 for a single pass, 1,816 to 1,815 of 2,000 for rerank, and nothing for PUCT-64 (387 of 400). The three smaller ladders have not been replayed. The PUCT-12,800 match used the C++ engine, which did not have these bugs. [Details](docs/benchmarks/cpu-verification/README.md#effect-of-the-search-and-encoding-fixes).

### Held-out puzzle results

![Salmon exact puzzle solve rates by rating band, with separate sample sizes for single pass, top-6 rerank, and PUCT-64](assets/salmon_puzzle_elo_bands.png)

## Quickstart

```python
import chess
from salmon import SalmonEngine

engine = SalmonEngine.from_pretrained("checkpoints/v1.0-salmon")
board = chess.Board()

# 1. Pure single-forward-pass next-move prediction (~1 ms on GPU)
pred_1pass = engine.predict_move(board, search_nodes=1)
print("1-pass:", pred_1pass.move.uci(), f"wp={pred_1pass.win_prob:.3f}", pred_1pass.top_moves[:3])

# 2. Single-batch 1-ply top-6 value rerank (~1.5 ms on GPU)
pred_rerank = engine.predict_move(board, search_nodes=1, rerank_top_k=6)
print("1-ply rerank:", pred_rerank.move.uci(), f"wp={pred_rerank.win_prob:.3f}")

# 3. GPU-batched PUCT-64 search (96.5% of 400 puzzles)
pred_puct = engine.predict_move(board, search_nodes=64)
print("PUCT-64:", pred_puct.move.uci(), f"wp={pred_puct.win_prob:.3f}")
```

## Architecture & Training Summary

- **64-Square Canonical Board Representation**: Side-to-move vertical flip (`sq ^ 56`) encoding 13 piece channels, en-passant, castling rights, static geometry, king-relative coordinates, Lc0-style global piece projection, learned multiplicative-additive square gating (**MA-gating**), and a pre-encoder SwiGLU FFN.
- **Smolgen + 2D Relative Attention + QK-Norm**: 12 Transformer layers (`d_model=512`, `16` heads, `d_ff=1536` SwiGLU) with **Smolgen** dynamic position-dependent `64x64` attention biases, 225 learned 2D `(dr, df)` relative offsets, QK-RMSNorm, and PyTorch fused SDPA.
- **Multi-Task Stockfish MultiPV Distillation**:
  - **1,880-Move Bilinear Policy Head**: Exact legal move vocabulary (1,792 queen-ray & knight moves + 88 explicit promotions), supervised by Stockfish best-move cross-entropy + MultiPV Boltzmann soft-policy KL divergence.
  - **MultiPV Action-Value Q-Head**: Bilinear head supervised across all available Stockfish MultiPV `(move, win_prob)` pairs.
  - **HL-Gauss 128-Bin + WDL Value Head**: Multi-query attention pooling predicting Stockfish win probability (0.0365 MAE on 10k unseen positions) and WDL probabilities.
  - **Training-Only 2-Ply & 3-Ply PV Lookahead Heads**: Supervise opponent Stockfish reply (`m1`) and 3rd-ply follow-up (`m2`) during training with zero inference cost.
- **Optimization**: `MuonAdamW` (5-step bfloat16 Newton-Schulz orthogonalized momentum on 91.6% of weights + decoupled AdamW on embeddings/norms/heads), depth + tactical-criticality sample weighting, value-masked tactical puzzle mixing (8% main + 16% cooldown), and EMA.

## Documentation

- [**Architecture Specification (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md): Complete tensor flow, canonical 64-square representation, 1,880-move vocabulary, Smolgen dynamic attention bias, multi-task heads, and parameter presets.
- [**Data Pipeline, Losses & Training (`docs/DATA_AND_TRAINING.md`)**](docs/DATA_AND_TRAINING.md): 138.4M-position dataset construction, evaluation-set filtering, 64-byte binary format, multi-task Stockfish MultiPV loss equations, `MuonAdamW` optimizer, and H100 run logs.
- [**Inference Modes & PUCT Search (`docs/INFERENCE_AND_SEARCH.md`)**](docs/INFERENCE_AND_SEARCH.md): Pure 1-pass vs. single-batch 1-ply top-6 reranking vs. GPU-batched PUCT-64 search, Q-fusion analysis, and Stockfish 19 match breakdowns.
- [**Build Log, Ablations & Reproduction (`docs/BUILD_LOG.md`)**](docs/BUILD_LOG.md): Commit-by-commit development history, controlled ablation tables, bug post-mortems, end-to-end reproduction commands, and roadmap.
- [**C++17 UCI Migration & Improvements (`docs/CPP_MIGRATION.md`)**](docs/CPP_MIGRATION.md): Zero-retraining TensorRT-safe ONNX export, Python→C++ architectural and search improvements (bitboards, Zobrist cache, subtree reuse, WDL contempt, async UCI), bug catches, bit-exact verification results, and RTX 3070 scaling profile.
- [**C++17 Build & RTX 3070 Quickstart (`cpp/README.md`)**](cpp/README.md): Build `salmon-uci` with ONNX Runtime CUDA/TensorRT EP or native TensorRT FP16 `.engine`, export `v1.0-salmon` via `scripts/export_onnx.py`, and benchmark with `cutechess-cli`.
- [**Benchmark Progression (`BENCHMARKS.md`)**](BENCHMARKS.md): Complete checkpoint metrics table across ChessBench AV, Lichess Puzzles (400–2867 Elo), and Stockfish 19 ladders.

## Checkpoint History

Every milestone checkpoint is committed in sharded `<75 MB` `bfloat16` `.safetensors` format and tagged (`v0.1` through `v1.0`). See [`BENCHMARKS.md`](BENCHMARKS.md) for the complete ablation and scaling progression.
