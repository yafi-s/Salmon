# Salmon Benchmark Progression

All checkpoints are evaluated on locked, zero-leakage external benchmarks:
- **ChessBench AV**: Unseen Stockfish-16 action-value positions from DeepMind's ChessBench (`searchless_chess`).
- **Lichess Puzzles**: DeepMind's 10,000-puzzle suite (Elo 399–2867); full-sequence exact solve rate & MLE Elo.
- **Stockfish 19 Matches**: Alternating-color games across balanced ECO openings against calibrated `UCI_Elo` Stockfish 19.

| Checkpoint | Params | Trained Pos | AV Top-1 | AV Top-3 | Mean WP Regret | Kendall tau | Value MAE | Puzzle Solve | Puzzle Elo | SF19 Match Elo (1-pass) | SF19 Match Elo (PUCT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `salmon-66m-v0.3` | 67.5M | 25.6M | 59.00% | 83.25% | 0.01379 | 0.5673 | 0.0452 | 82.80% | 2135 | — | — |
| `salmon-66m-v0.4` | 67.5M | 51.2M | 59.35% | 84.35% | 0.01294 | 0.5778 | 0.0409 | 85.25% | 2207 | — | — |
| `salmon-66m-v0.5` | 67.5M | 76.8M | 59.85% | 85.25% | 0.01221 | 0.5840 | 0.0390 | 86.50% | 2246 | — | — |
| `salmon-66m-v0.6` | 67.5M | 102.4M | 60.65% | 85.35% | 0.01100 | 0.5912 | 0.0369 | 87.70% | 2284 | 2583 | 2535 (64n) |
| `v0.1-baseline` | 9.6M | 20.5M | 44.20% | 71.90% | 0.03060 | 0.4647 | 0.0892 | 54.55% | 1519 | 1524 | 1677 (64n) |
| `v0.2c-puzzle-mix` | 15.2M | 20.5M | 50.40% | 78.15% | 0.02136 | 0.5373 | 0.0788 | 74.70% | 1929 | 1816 | 1997 (64n) |
