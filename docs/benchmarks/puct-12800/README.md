# Salmon v1.0: 12,800-node cloud benchmark

**December 6, 2026 · 13 wins, 7 draws, 0 losses (16.5/20, 82.5%).** Salmon scored **+269 match-relative Elo** against the configured Stockfish 19 opponent. This is a gap to one opponent setting, not a rating: adding it to the nominal 3,190 would assume a scale that [the smaller ladders contradict](../../../README.md#games-against-strength-limited-stockfish-19).

| Salmon side | Wins | Draws | Losses | Score |
| --- | ---: | ---: | ---: | ---: |
| White | 8 | 2 | 0 | 9/10 |
| Black | 5 | 5 | 0 | 7.5/10 |
| Total | 13 | 7 | 0 | 16.5/20 |

## Setup and scoring

- Salmon: [source revision `ff5d3c2`](https://github.com/yafi-s/Salmon/tree/ff5d3c20ec28e86879b4eee6f30e36ba95cda424), 67.5M-parameter v1.0 checkpoint, FP32 ONNX Runtime 1.22 CUDA on a Colab NVIDIA T4, native C++17 UCI engine, batch 32, two engine threads, tree reuse enabled, no reranking or contempt.
- Search: **12,800 PUCT nodes per Salmon move**, with no separate depth or clock limit. With tree reuse on, visits inherited from the previous move count toward the 12,800. The median move took **20.8 s** (median of the 20 per-game medians), about 416 times Stockfish's 50 ms. The engine can return one node for a sole legal move or a delivered mate in one. Nodes and depth are not interchangeable.
- Opponent: Stockfish 19 official Linux x86-64 universal build, one thread, 32 MB hash, no configured tablebases, `UCI_LimitStrength=true`, `UCI_Elo=3190`, **50 ms per move**. This is not unrestricted Stockfish. [Stockfish documents](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands#uci_elo) a different calibration time control for its Elo option. Defaulting to the numeric setting therefore does not establish an absolute rating.
- Ten fixed openings, each played with both colors. The harness calls python-chess's `outcome(claim_draw=True)` before each move, so a legal repetition claim can end a game even before the repeated position occurs. All seven draws were claimable threefolds reached that way; no draws were assigned from engine evaluations.
- The original session produced the first 18 scored games. The King's Indian pair was recovered with one fresh game for each color on matching T4 configurations; unfinished records are excluded. The final Black game ended **72...Qh8#** after 66 full-budget Salmon turns and two one-node exceptions.

## Uncertainty and evidence

The Elo gap is `400 × log10(p / (1 − p))`, where `p` is Salmon's score fraction. A 100,000-draw percentile bootstrap resampling the **ten opening pairs** yields a descriptive 95% interval of **72.5–92.5% score** (**+168 to +436** relative Elo). A Student t interval on the same ten pairs, which is wider for so small a sample, is 70.4–94.6% (+151 to +496). Salmon won nine pairs and tied one (two-sided sign test p = 0.004). With no losses in 20 games, the one-sided 95% upper bound on its loss rate is 14%. It reflects variation across these pairs, not uncertainty from calibration, hardware, other openings or other opponents. The sample is too small to infer a universal rating or a general White/Black strength difference.

- [20 verified PGNs](games.pgn)
- `python scripts/recompute_match_stats.py` replays the PGNs, checks them against the JSON and recomputes these statistics
- [Game records, openings, artifact hashes and scoring](results.json)
