# Salmon Benchmark Progression

All checkpoints are evaluated on locked external benchmarks. Training dropped every position whose four-field FEN appears in them:
- **ChessBench AV**: Unseen Stockfish-16 action-value positions from DeepMind's ChessBench (`searchless_chess`).
- **Lichess Puzzles**: DeepMind's 10,000-puzzle suite (Elo 399–2867); full-sequence exact solve rate & MLE Elo.
- **Stockfish 19 Matches**: Alternating-color games across balanced ECO openings against Stockfish 19 with `UCI_LimitStrength` at 50 ms per move. Elo columns use its nominal `UCI_Elo` numbers, which Stockfish calibrates at 120 s + 1 s, so they rank Salmon versions and are not ratings.

## Checkpoint Scaling Table

| Checkpoint | Params | Trained Pos | AV Top-1 | AV Top-3 | Mean WP Regret | Kendall tau | Value MAE | Puzzle Solve | Puzzle Elo | SF19 Elo (1-pass) | SF19 Elo (PUCT-64) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.1-baseline (2k)` | 9.6M | 20.5M | 44.20% | 71.90% | 0.03060 | 0.4647 | 0.0892 | 54.55% | 1519 | 1524 | 1677 (64n) |
| `v0.2-smolgen-multipv (2k)` | 15.2M | 20.5M | 50.40% | 78.15% | 0.02136 | 0.5373 | 0.0788 | 74.70% | 1929 | 1816 | 1997 (64n) |
| `salmon-66m-v0.3 (2k)` | 67.5M | 25.6M | 59.00% | 83.25% | 0.01379 | 0.5673 | 0.0452 | 82.80% | 2135 | — | — |
| `salmon-66m-v0.4 (2k)` | 67.5M | 51.2M | 59.35% | 84.35% | 0.01294 | 0.5778 | 0.0409 | 85.25% | 2207 | — | — |
| `salmon-66m-v0.5 (2k)` | 67.5M | 76.8M | 59.85% | 85.25% | 0.01221 | 0.5840 | 0.0390 | 86.50% | 2246 | — | — |
| `salmon-66m-v0.6 (2k)` | 67.5M | 102.4M | 60.65% | 85.35% | 0.01100 | 0.5912 | 0.0369 | 87.70% | 2284 | 2583 | 2535 (64n) |
| `v1.0-salmon (10k)` | 67.5M | 117.1M | 59.86% | 85.08% | 0.01147 | 0.5949 | 0.0365 | 90.03% | 2300 | 2519 | 2819 (64n) |

## Salmon v1.0 (67.5M) Inference-Time Compute Scaling

| Inference Mode | GPU Forward Passes | Puzzle Solve Rate | Puzzle Elo | Stockfish 19 Match Record | Elo on SF19 nominal scale (95% CI) | ACPL (SF19 d14) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| **Pure 1-Pass (`search_nodes=1`)** | 1 | 90.03% (10k) | **2300** | 7W-11D-2L vs 2400; 2W-8D-10L vs 2700 | **2519** (2401–2637) | 53.2 (vs 2700) |
| **1-Ply Top-6 Rerank (`rerank_top_k=6`)** | 2 (1 batched) | 90.95% (2k) | **2401** | 6W-11D-3L vs 2600; 0W-17D-3L vs 2900 | **2750** (2632–2868) | **24.9** (vs 2900) |
| **Batched PUCT-64 (`search_nodes=64`)** | 16 (batched) | 96.50% (400) | **2596** | 8W-8D-4L vs 2700; 1W-11D-8L vs 3000 | **2819** (2701–2937) | 37.2 (vs 3000) |

## Salmon v1.0 Exact Multi-Move Puzzle Solve Rate by Rating Band

| Rating Band | 1-Pass (n=10,000) | 1-Ply Top-6 Rerank (n=2,000) | PUCT-64 (n=400) |
| --- | ---: | ---: | ---: |
| 400-799 | 100.00% | 99.39% | 100.00% |
| 800-1199 | 99.10% | 99.11% | 100.00% |
| 1200-1599 | 96.86% | 97.51% | 100.00% |
| 1600-1999 | 91.06% | 92.08% | 97.67% |
| 2000-2399 | 70.48% | 77.27% | 91.55% |
| 2400-2799 | 34.86% | 52.08% | 66.67% |

## PUCT-12,800 cloud match

| PUCT nodes per move | Games | W–D–L | Score (95% paired interval) | Match-relative Elo (95% paired interval) | Projected Elo (95% paired interval) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12,800 | 20 | 13–7–0 | 16.5/20 (82.5%, 72.5%–92.5%) | +269 (+168 to +436) | **3,459** (3,358–3,626) |

| Salmon side | Wins | Draws | Losses | Score |
| --- | ---: | ---: | ---: | ---: |
| White | 8 | 2 | 0 | 9/10 |
| Black | 5 | 5 | 0 | 7.5/10 |

Salmon played 10 openings with both colors against strength-limited Stockfish 19 at a nominal UCI Elo of 3,190 and 50 ms per move. The projection adds the measured Elo gap to the opponent's nominal setting, which Stockfish calibrates at 120 s + 1 s. The intervals resample opening pairs and apply to this match's scale.

[Protocol and uncertainty](docs/benchmarks/puct-12800/README.md) · [Game scores](docs/benchmarks/puct-12800/results.json) · [PGNs](docs/benchmarks/puct-12800/games.pgn)
