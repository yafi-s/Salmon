# CPU verification of v1.0-salmon

Measured on December 23, 2026 on a 4-core Intel Xeon at 2.10 GHz, in FP32 with PyTorch 2.8.0. The machine was shared with other jobs, so treat the times as rough. The published numbers came from a GPU in bfloat16, which flips a few near-tied moves.

| Metric | Published (GPU) | CPU | Raw output |
| --- | ---: | ---: | --- |
| Top-1, 10,000 positions | 59.86% | 59.74% | [`full.json`](full.json) |
| Top-3, 10,000 positions | 85.08% | 85.01% | `full.json` |
| Mean win-probability regret | 0.01147 | 0.01154 | `full.json` |
| Value MAE | 0.0365 | 0.03655 | `full.json` |
| Puzzles solved, single pass, 10,000 | 90.03% | 90.05% before the fixes below, 90.08% after | `full.json` (after) |
| Puzzles solved, top-6 rerank, 2,000 | 90.95% | 90.80% before, 90.75% after | [`search_fix_effect.json`](search_fix_effect.json) |
| Puzzles solved, PUCT-64, 400 | 96.50% | 96.75% before, 96.75% after | `search_fix_effect.json` |

```bash
python scripts/verify_claims.py                             # 1,000 positions and 400 puzzles, checked in here
python scripts/fetch_eval_sets.py                           # 153 MB, SHA-256 pinned
python scripts/verify_claims.py --full                      # 10,000 of each
python scripts/verify_claims.py --without-near-duplicates   # the audit split below
python scripts/verify_cpp_engine.py                         # C++ UCI engine against Python, real weights
python scripts/recompute_match_stats.py                     # match_statistics.json
```

## Effect of the search and encoding fixes

Three Python-engine bugs affected how the published puzzle and ladder numbers were produced:

- **En-passant input.** After any double pawn push the live board set the en-passant square, even with no capture available. Training data never does. This touched 240 of 23,251 puzzle solver turns. Positions read from FEN, which includes all ChessBench numbers, were not affected.
- **Cached priors (PUCT only).** When one batch evaluated the same node twice, the second pass stored an empty prior map. Later transpositions to that position then searched its moves with a flat 0.0001 prior.
- **Mate in reranking.** The policy tie-breaker could rank a nearly won position above checkmate.

The Stockfish ladders ran on the old Python engine and have not been replayed. The PUCT-12,800 match used the C++ engine, which had none of these three bugs. Its own bugs (no legal move from an unclaimed draw, contempt sign) could not affect that match, because the harness ended games at the first claimable draw and contempt was 0.

## Near-duplicate audit

Training removed exact four-field FEN matches only. [`near_duplicate_audit.json`](near_duplicate_audit.json) scans all 427,393,688 rows of the eight training shards at depth 18 and above, at the dataset revision that was current at training time. The training log does not record the revision, so that part is inferred from dates.

| Held-out position has, in the raw training shards | ChessBench (10,000) | Puzzles, first solver move (10,000) |
| --- | ---: | ---: |
| An exact match (the filter removed these) | 1,345 | 231 |
| Same board, different castling or en-passant field | 259 | 5 |
| The color-swapped position | 484 | 41 |
| A position one legal move later | 1,469 | 204 |
| Any of the last three | 1,489 | 217 |

| ChessBench subset | n | Top-1 (95% CI) | Top-3 | Regret | Value MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| With a near-duplicate | 1,489 | 59.97% (57.5–62.4%) | 86.57% | 0.00708 | 0.0324 |
| Without | 8,511 | 59.70% (58.7–60.7%) | 84.74% | 0.01232 | 0.0373 |

Top-1 does not depend on near-duplicates. Regret and value error are slightly better with one, but those positions are also earlier in the game (29 pieces on average against 21), so the difference is not necessarily memorization. The audit does not look for positions one move earlier or for the separate puzzle training file.

```bash
pip install -e ".[train]"
python scripts/audit_leakage.py --shards 0 1 2 3 4 5 6 7 --out audit.json   # 18 GB download
```

## Data and licenses

`chessbench_av_first1000.jsonl` and `puzzles_first400.json` are the first items of the 10,000-item sets that `scripts/build_eval_sets.py` derives from DeepMind's [`searchless_chess`](https://github.com/google-deepmind/searchless_chess) test data (Ruoss et al., 2024). That dataset is CC-BY 4.0, with portions from lichess.org under CC0. The changes here are grouping by position, seeded shuffling and conversion to JSON.
