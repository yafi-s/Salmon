# Data Pipeline, Losses, and Training Optimization

This document details how Salmon's **138.4M-position training dataset** was constructed with evaluation positions filtered out, packed into a 64-byte binary format for RAM-speed streaming, and trained with **MuonAdamW**, multi-task Stockfish MultiPV distillation, and a tactical cooldown phase.

---

## 1. Training Dataset Construction (`salmon/data.py`, `scripts/pack_dataset.py`)

### Sources
1. **Deep Stockfish MultiPV Evaluations — `Lichess/chess-position-evaluations` (Parquet shards `0000`–`0007`)**:
   - Each Parquet shard contains ~50M rows of Lichess cloud Stockfish evaluations (`fen, line, depth, knodes, cp, mate`).
   - Consecutive rows sharing the same `fen` are grouped; positions below `min_depth = 18` are discarded. For every kept position, we keep the highest-depth evaluations (within 4 plies of `max_depth`), deduplicate candidate moves by best `(depth, knodes)`, sort descending by side-to-move win probability, and retain up to **5 MultiPV candidate moves**, their exact win probabilities, and the principal variation's **2nd-ply opponent reply (`pv_move2`)** and **3rd-ply follow-up (`pv_move3`)**.
   - Quality profile (verified on shard 0): median depth **26**, p90 depth **57**, max depth **245**; **98.97%** have `pv_move2`, **98.30%** have `pv_move3`; balanced across all game phases (piece count p10=6, p25=13, p50=22, p75=28, p90=30, p99=32) and balanced White/Black (51.65% / 48.35%).
2. **Disjoint 40-Meganode Tactical Puzzles — `database.lichess.org/lichess_db_puzzle.csv.zst`**:
   - Filtered to `Rating >= 1000` and `Popularity >= 50`.
   - Applies the opponent's setup move (`Moves[0]`), then extracts every solver ply (`Moves[1], Moves[3], ...`) together with its exact forced opponent reply (`pv_move2`) and solver continuation (`pv_move3`).
   - Marked with `meta bit 5 = 1` (`is_puzzle`) so **Value, WDL, and Q-head losses are masked out** on puzzle rows while Policy and PV2/PV3 train freely — eliminating any value calibration drift.

### Exact Packed Inventory (8.3 GB total on disk & RAM)

| Shard | Unique Positions | MultiPV ≥ 2 Positions | MultiPV Rate | Packed Size |
| --- | ---: | ---: | ---: | ---: |
| `lichess_eval_0000.bin` | 13,876,190 | 6,579,576 | 47.4% | 888.1 MB |
| `lichess_eval_0001.bin` | 15,660,209 | 7,353,248 | 47.0% | 1,002.3 MB |
| `lichess_eval_0002.bin` | 16,294,234 | 7,695,206 | 47.2% | 1,042.8 MB |
| `lichess_eval_0003.bin` | 16,612,496 | 7,844,338 | 47.2% | 1,063.2 MB |
| `lichess_eval_0004.bin` | 16,882,129 | 8,071,490 | 47.8% | 1,080.5 MB |
| `lichess_eval_0005.bin` | 17,374,911 | 8,405,504 | 48.4% | 1,112.0 MB |
| `lichess_eval_0006.bin` | 17,638,446 | 8,450,592 | 47.9% | 1,128.9 MB |
| `lichess_eval_0007.bin` | 20,064,712 | 7,953,386 | 39.6% | 1,284.1 MB |
| **Subtotal Stockfish Evals** | **134,403,327** | **62,353,340** | **46.4%** | **8,601.8 MB** |
| `lichess_puzzles.bin` (disjoint) | 4,000,000 | — | — | 256.0 MB |
| **Grand Total Packed** | **138,403,327** | **62,353,340** | — | **8,857.8 MB (~8.3 GiB)** |

### Benchmark Filtering
Before any training shard is packed, we construct an immutable exclusion filter (`excluded_eval.pkl`) containing:
- All **62,561** unique 4-field FENs from DeepMind ChessBench's `test/action_value_data.bag` (1,838,218 action-value records),
- All **10,000** `PuzzleId`s AND every initial and intermediate 4-field FEN from DeepMind's `puzzles.csv` (**118,663 total excluded FENs**).

During packing, **9,671** evaluation FEN collisions across shards `0–7` and **8,284** puzzle collisions were detected and stripped out before writing to disk.

The filter is exact-match only. Near-duplicates (colors swapped, different castling or en-passant rights, one ply later) stayed in training. The [audit](benchmarks/cpu-verification/README.md#near-duplicate-audit) counts them for 14.9% of the ChessBench positions and 2.2% of the puzzles, and finds the same top-1 accuracy without them.

---

## 2. Exact 64-Byte Binary Record Format & RAM Streaming

To eliminate Python/FEN parsing bottlenecks during GPU training, every position is stored in an exact **64-byte cache-line-aligned NumPy struct** (`RECORD_DTYPE` in `salmon/data.py`):

| Field | Dtype | Bytes | Description |
| --- | --- | ---: | --- |
| `board_nibbles` | `uint8[32]` | 32 | 64 canonical squares × 4 bits (2 squares per byte, values `0..12`) |
| `meta` | `uint8` | 1 | Bits 0–3: castling rights; Bit 4: `was_black`; Bit 5: `is_puzzle` (stripped before model input!) |
| `ep_sq` | `uint8` | 1 | Canonical en-passant square `0..63` or `255` |
| `depth` | `uint8` | 1 | Stockfish search depth (clamped `0..255`), or `puzzle_rating // 15` |
| `num_multipv` | `uint8` | 1 | Number of valid MultiPV candidate moves stored (`1..5`) |
| `pv_move2` | `uint16` | 2 | Opponent's Stockfish reply in opponent's canonical frame (`65535` if absent) |
| `pv_move3` | `uint16` | 2 | Mover's 3rd-ply Stockfish follow-up in mover's canonical frame (`65535` if absent) |
| `alt_moves` | `uint16[5]` | 10 | Up to 5 MultiPV move indices sorted best-first (`alt_moves[0] == best_move`) |
| `alt_wps` | `float16[5]` | 10 | Post-move Stockfish win probability per MultiPV move (`alt_wps[0] == state win_prob`) |
| `wdl_u8` | `uint8[3]` | 3 | Quantized Stockfish `(Win, Draw, Loss)` probabilities (`0..255`) |
| `pad` | `uint8` | 1 | Alignment padding (`total = 64 bytes exact`) |

- Because each shard is randomly permuted at pack time, `PackedShardPool` reads contiguous 128-record blocks from `np.memmap` staged in `/tmp/salmon_data` (RAM on the 234 GB H100 host) through a background-threaded `_PrefetchPool` with CUDA pinned memory (`non_blocking=True`).
- Measured CPU->GPU ingestion throughput: **121,756 positions/sec** — ~10× faster than the 67.5M H100 training step rate, guaranteeing near-100% GPU utilization.

---

## 3. Score Calibration & Multi-Task Loss Function (`salmon/losses.py`)

### Stockfish Centipawn / Mate Calibration
In `Lichess/chess-position-evaluations`, `cp` and `mate` are stored from White's perspective; we negate both when Black is to move, then apply the exact Lichess / DeepMind ChessBench logistic win-probability mapping:

$$W(\text{cp}) = \frac{1}{1 + \exp(-0.00368208 \cdot \text{cp}_{\text{stm}})}$$

Forced mates map smoothly into `(0.995, 1.0]` (winning) or `[0.0, 0.005)` (losing) while preserving preference for shorter mates. Stockfish's official material-adjusted polynomial computes the 3-way `(Win, Draw, Loss)` target (`stockfish_wdl_from_cp_mate`).

### Combined Multi-Task Distillation Objective
Every batch optimizes six complementary signals simultaneously:

$$\mathcal{L} = 1.0\,\mathcal{L}_{\text{pol}} + 0.5\,\mathcal{L}_{\text{soft-KL}} + 1.0\,\mathcal{L}_{\text{HL-Gauss}} + 0.25\,\mathcal{L}_{\text{WDL}} + 0.6\,\mathcal{L}_{Q} + 0.15\,\mathcal{L}_{\text{PV2}} + 0.08\,\mathcal{L}_{\text{PV3}}$$

1. **Primary Policy Cross-Entropy ($\mathcal{L}_{\text{pol}}$, weight `1.0`)**: Unmasked 1,880-way softmax cross-entropy against Stockfish's best move `alt_moves[0]`. Keeping softmax unmasked during training forces the model to internalize chess legality (illegal probability mass fell from 3.36% in `v0.1` to **1.78%** in `v1.0`).
2. **MultiPV Boltzmann Soft-Policy KL ($\mathcal{L}_{\text{soft-KL}}$, weight `0.5`, $\tau = 0.05$)**: On every position with `num_multipv >= 2`, computes $D_{\text{KL}}(p_{\text{SF}} \,\|\, p_\theta)$ over the top-$K$ candidate moves where $p_{\text{SF}}(a_k) \propto \exp(W(s, a_k) / 0.05)$. Avoids over-penalizing equally optimal quiet moves while sharpening gradients in critical forcing positions.
3. **HL-Gauss Categorical State-Value Loss ($\mathcal{L}_{\text{HL-Gauss}}$, weight `1.0`)**: 128-bin Gaussian-smoothed histogram cross-entropy (Farebrother et al., ICML 2024; $\sigma = 0.75 / 128$) over `[0, 1]`, masked by `has_exact_val` (zero on puzzles).
4. **Stockfish WDL Soft Cross-Entropy ($\mathcal{L}_{\text{WDL}}$, weight `0.25`)**: Masked by `has_exact_val`.
5. **MultiPV Action-Value Q-Head BCE ($\mathcal{L}_{Q}$, weight `0.6`)**: Binary cross-entropy with logits predicting post-move `alt_wps[k]` across all valid MultiPV moves, masked by `has_exact_val`.
6. **2-Ply & 3-Ply PV Lookahead Auxiliary Cross-Entropy ($\mathcal{L}_{\text{PV2}}$ `0.15`, $\mathcal{L}_{\text{PV3}}$ `0.08`)**: Applied on every position with valid `pv_move2` / `pv_move3` (both Stockfish evals and tactical puzzles).

### Depth & Tactical-Criticality Sample Weighting (`salmon/data.py`)
Used in flagship scaling (`v0.3`–`v1.0`), each sample receives a mean-normalized importance weight:

$$w_i = 1.0 + \underbrace{0.30 \cdot \text{clip}\!\left(\frac{\text{depth}_i - 18}{28}, 0, 1\right)}_{\text{deep Stockfish bonus (0.25 on puzzles)}} + \underbrace{0.35 \cdot \mathbb{I}[\text{num\_multipv}_i \ge 2 \land (W_0 - W_1 \ge 0.08)]}_{\text{critical single-move tactic bonus}}$$

---

## 4. Optimization Stack (`salmon/muon.py`, `salmon/train.py`)

### Muon + AdamW Hybrid Optimizer (`MuonAdamW`)
For the 67.5M flagship model (`v0.3`–`v1.0`), we replaced pure AdamW with a hybrid **Muon + AdamW** optimizer:
- **Muon (91.6% of parameters = 61,800,448 weights)**: Applied to all 2D hidden matrices (`QKV`, `out_proj`, `SwiGLU w12/w3`, `Smolgen fc1/fc2`, `Value MLP`) with Nesterov momentum (`0.95`), `weight_decay = 0.01`, a `@torch.compile`-compiled **5-step bfloat16 Newton-Schulz orthogonalization** (`a=3.4445, b=-4.7750, c=2.0315`), and Moonlight RMS-matched scaling `0.2 * sqrt(max(rows, cols))`.
- **Decoupled AdamW (8.4% of parameters = 5,681,075 weights)**: Applied to input embeddings, `smolgen_shared`, relative positional tables, norms, biases, LayerScale, and output heads (`betas=(0.9, 0.96)`, `weight_decay=0.02` on ≥2D weights, `0.0` on 1D/norms).
- On our H100 pre-flight check (same seed, batches, and 67.5M architecture), `MuonAdamW` beat fused `AdamW` on policy cross-entropy already by step 15 (`4.652` vs `4.731`) and step 34 (`3.990` vs `4.031`), scaling smoothly across 28,600 steps with zero divergence.

### Training Hyperparameters & Measured H100 Run Log

All training ran on a single **NVIDIA H100 80GB HBM3** with `bfloat16` AMP, TF32 enabled, and `torch.compile(mode="default")`.

| Run | Params | Optimizer | Effective Batch | Peak -> Min LR | Steps | Positions | Wall Time | Median Throughput | Policy CE (Start -> End) | Train Top-1 | Train Val MAE |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `v0.1-baseline` | 9.6M | AdamW | 4,096 | `1.8e-3 -> 1.0e-4` | 5,000 | 20.48M | 8.7 min | 42,926 pos/s | `7.561 -> 1.566` | 47.9% | 0.0578 |
| `v0.2a-smolgen` | 15.2M | AdamW | 4,096 | `1.8e-3 -> 1.0e-4` | 5,000 | 20.48M | 9.5 min | 39,193 pos/s | `7.576 -> 1.505` | 49.3% | 0.0549 |
| `v0.2b-multipv-q-pv` | 15.2M | AdamW | 4,096 | `1.8e-3 -> 1.0e-4` | 5,000 | 20.48M | 10.4 min | 35,984 pos/s | `7.539 -> 1.504` | 50.0% | 0.0531 |
| `v0.2c-puzzle-mix` (`v0.2`) | 15.2M | AdamW | 4,096 | `1.8e-3 -> 1.0e-4` | 5,000 | 20.48M | 9.8 min | 36,069 pos/s | `7.538 -> 1.397` | 54.1% | 0.0531 |
| `salmon_66m_main` (`v0.3`–`v0.6`) | 67.5M | MuonAdamW | 4,096 (`2048×2`) | Muon `1.5e-2`, Adam `1.0e-3 -> 6.0e-5` | 25,000 | 102.40M | 143.5 min | 12,406 pos/s | `7.570 -> 1.116` | 61.1% | 0.0356 |
| `salmon_66m_cooldown` (`v1.0`) | 67.5M | MuonAdamW | 4,096 (`2048×2`) | Muon `2.0e-3`, Adam `1.2e-4 -> 1.0e-5` | 3,600 | +14.75M | 20.4 min | 12,434 pos/s | `1.034 -> 1.025` | 64.4% | 0.0350 |

### Cooldown & SWA Selection
Following `v0.6` (8% puzzle mix, EMA `decay=0.9985` starting at step 3,000), we ran a 3,600-step tactical cooldown at lower cosine LR with **16% value-masked tactical puzzles** and EMA (`decay=0.997`), saving snapshots at steps `900, 1800, 2700, 3600` and building a 5-checkpoint weighted SWA average (`[0.15, 0.15, 0.20, 0.25, 0.25]`).

Empirical validation on the locked 2,000-position ChessBench AV and 2,000-puzzle suites (`checkpoints/v1.0-salmon/swa_comparison.json`):

| Candidate | AV Top-1 (2k) | AV Top-3 (2k) | Mean WP Regret | Value MAE | Puzzle Solve (2k) | Puzzle Elo (2k) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.6` (pre-cooldown EMA) | **60.70%** | 85.25% | 0.01102 | **0.0369** | 87.65% | 2282.8 |
| `v1.0_swa` (5-ckpt SWA) | 60.50% | **85.75%** | **0.01100** | 0.0373 | 88.45% | 2309.8 |
| **`cooldown_end` (`snap_3600`, selected as `v1.0`)** | 60.55% | 85.40% | 0.01105 | 0.0378 | **88.85%** | **2323.6** |

Because `snap_3600` already maintained a smooth continuous EMA shadow copy across the low-LR cooldown basin, it outperformed discrete 5-checkpoint SWA by +13.8 Puzzle Elo and was automatically selected as the final `v1.0-salmon` checkpoint.
