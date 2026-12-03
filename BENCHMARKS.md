# Salmon Benchmark Progression

All checkpoints are evaluated on locked, zero-leakage external benchmarks:
- **ChessBench AV (2k / 10k)**: Unseen Stockfish-16 action-value positions from DeepMind's ChessBench (`searchless_chess`).
- **Lichess Puzzles (2k / 10k)**: DeepMind's 10,000-puzzle suite (Elo 399–2867); solved only when every solver ply matches or delivers checkmate.
- **Stockfish 19 Matches**: Alternating-color games across diverse ECO openings against calibrated `UCI_Elo` Stockfish 19.

| Checkpoint | Params | Training Positions | AV Top-1 | AV Top-3 | Mean WP Regret | Kendall $$\tau$$ | Value MAE | Puzzle Solve | Puzzle Elo | SF19 Match Elo (1-pass) | SF19 Match Elo (PUCT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *(pending v0.1)* | — | — | — | — | — | — | — | — | — | — | — |
