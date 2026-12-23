# Salmon Build Log, Ablations, Post-Mortems, and Reproduction Guide

This document records the complete engineering history of **Salmon** — from repository bootstrap and zero-cost CPU data engineering through controlled equal-budget ablations, critical bug catches, 67.5M flagship scaling on H100, and final `v1.0` verification.

---

## 1. Development Timeline & Commit History

Every model milestone was verified by fresh-load inference, unit tests, and locked benchmarks before committing and tagging:

| Tag | Commit | Milestone | Params | Positions Seen | Headline Metric |
| --- | --- | --- | ---: | ---: | --- |
| `v0.0-init` | `a1de50f` | Core architecture, 64-byte packer, eval suite, unit tests | — | — | All 10,931-move encoding, sharding, and SF19 smoke tests pass |
| `v0.1` | `d795ca9` | Minimal 64-sq Transformer baseline (no Smolgen/MA/MultiPV-KL/Q/PV/puzzles) | 9.6M | 20.5M | 44.20% AV Top-1, 1519 Puzzle Elo, **1524** SF19 1-pass / **1677** PUCT-64 |
| `v0.2` | `b407274` | Controlled ablation winner (+Smolgen, MA-gating, MultiPV-KL, Q, PV2/3, 12% masked puzzles) | 15.2M | 20.5M | 50.40% AV Top-1, **1929** Puzzle Elo (+410), **1816** SF19 1-pass / **1997** PUCT-64 |
| `v0.3` | `34dd3b1` | Moonshot 67.5M (`salmon_66m` + MuonAdamW + fused SDPA + depth/crit weights), 25% | 67.5M | 25.6M | 59.00% AV Top-1, 0.0452 Value MAE, **2135** Puzzle Elo (82.8% solve) |
| `v0.4` | `221bd74` | Flagship 67.5M, 50% | 67.5M | 51.2M | 59.35% AV Top-1, 0.0409 Value MAE, **2207** Puzzle Elo (85.3% solve) |
| `v0.5` | `ac9e8c1` | Flagship 67.5M, 75% | 67.5M | 76.8M | 59.85% AV Top-1, 0.0390 Value MAE, **2246** Puzzle Elo (86.5% solve) |
| `v0.6` | `53d9e56` | Flagship 67.5M, 100% pretraining | 67.5M | 102.4M | 60.65% AV Top-1, 0.0369 Value MAE, **2284** Puzzle Elo, **2583** SF19 1-pass (10W-17D-3L vs 2500!) |
| **`v1.0`** | `ab145fe` | Final 67.5M after 16% tactical puzzle cooldown + fixed PUCT FPU | 67.5M | 117.1M | **90.03%** 10k puzzles (**2300** Elo), **2519** 1-pass / **2750** 1-ply / **2819** PUCT-64 SF19 Elo |
| `docs` | `6bac094` | Full technical docs (`ARCHITECTURE`, `DATA_AND_TRAINING`, `INFERENCE_AND_SEARCH`, `BUILD_LOG`) | — | — | Self-contained repo + `scripts/build_eval_sets.py` |
| `cpp-uci` | `ec53714` | TensorRT-safe ONNX exporter, Python UCI, and C++17 UCI + batched PUCT (`salmon-uci`) | 67.5M | — | **0.000000** ONNX value diff; **0 cp** live C++↔PyTorch diff; **309 boards / 8,971 moves** bit-exact |

---

## 2. Controlled Equal-Budget Ablations (`v0.1` → `v0.2c`)

To ensure every architectural and data addition earned its compute before scaling, we ran four strictly controlled runs on the **exact same 4-shard eval pool (62.4M positions), random seed (`42`), batch size (`4,096`), step count (`5,000` = `20.48M` positions), and cosine LR schedule (`1.8e-3 -> 1e-4`)**:

| Variant | Params | AV Top-1 (2k) | Mean WP Regret | Kendall $\tau$ | Value MAE | Illegal Mass | Puzzle Solve (2k) | Puzzle Elo | SF19 1-Pass Elo | SF19 PUCT-64 Elo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.1-baseline` | 9.6M | 44.20% | 0.03060 | 0.4647 | 0.0892 | 3.36% | 54.55% | 1519 | 1524 | 1677 |
| `v0.2a-smolgen` (+Smolgen/MA) | 15.2M | 50.05% | **0.01986** | 0.5174 | 0.0882 | 3.15% | 64.95% | 1718 (**+199**) | 1803 (**+279**) | 1908 (**+231**) |
| `v0.2b-multipv-q-pv` (+MultiPV-KL/Q/PV2-3) | 15.2M | 50.25% | 0.02051 | 0.5366 | 0.0791 | 2.74% | 68.60% | 1793 (**+75**) | **1830** (**+27**) | **2034** (**+126**) |
| `v0.2c-puzzle-mix` (+12% masked puzzles) | 15.2M | **50.40%** | 0.02136 | **0.5373** | **0.0788** | **2.56%** | **74.70%** | **1929** (**+136**) | 1816 | 1997 |

**Takeaways that shaped `salmon_66m`**:
1. Keep **Smolgen + MA-gating** (massive across-the-board jump).
2. Keep **MultiPV Soft-KL + Q-head + PV2/PV3 lookahead** (sharply lowers Value MAE and boosts search strength).
3. Use a **balanced 8% masked puzzle mix** during main pretraining (retaining low regret on quiet middlegames), then bump to **16% masked puzzles** during the low-LR tactical cooldown phase.

---

## 3. Critical Engineering & Scientific Catches

Building strong models requires auditing surprising metrics instead of rationalizing them away. Three real catches directly shaped Salmon's final strength:

1. **Data Distribution Audit (`p100 = 35` pieces & shard ordering check)**:
   - Before scaling, we inspected shard 0's piece-count percentiles (`p10=6, p50=22, p99=32, p100=35`) and checked offsets across all 1B HuggingFace rows to confirm Lichess shards are globally shuffled across openings/middlegames/endgames rather than sorted by FEN, and verified `our_king != 1` is `0.0000%` (with only `0.0044%` custom analysis boards having >32 pieces).
2. **DeepMind `puzzles.csv` `moves[0]` Blunder-Convention Bug**:
   - After `v0.2c` jumped +292 Elo against Stockfish 19 yet stayed flat at ~24.8% on our first puzzle evaluator, we audited 20 puzzles against Stockfish 19. Stockfish agreed with `moves[0]` only `1/20` times and with `moves[1]` (after pushing `moves[0]`) **`20/20` times** — proving DeepMind's `puzzles.csv` retains Lichess's convention where `moves[0]` is the opponent's blunder setup move. Fixing `eval_puzzles` revealed the true monotonic tactical scaling (`1519 → 1718 → 1793 → 1929 → 2300` Elo).
3. **PUCT Inverted First-Play Urgency (FPU) Sign Bug**:
   - On `v0.6`, PUCT-64 improved ACPL (`32.5` vs `38.7`) yet scored worse in wins/losses than pure 1-pass (`2535` vs `2583`). Inspecting `salmon/engine.py` exposed `parent_q = 1.0 - node.q_value` — inverting FPU because `node.q_value` is already in `node`'s side-to-move frame (making PUCT ignore strong moves when winning and explore garbage when losing!). Fixing `fpu = max(0.0, node.q_value - 0.20)`, switching to neutral virtual loss (`+0.5`), and tightening wave batching (`batch_size=4` for `<=64` nodes) boosted PUCT-64 by **+284 Elo** to **2819 SF19 Elo**.

---

## 4. Exact Reproduction Guide

### Environment Setup
```bash
git clone https://github.com/yafi-s/Salmon.git
cd Salmon
pip install -e ".[dev]"
pytest
```

### 1. Build Locked Benchmarks & Pack Data
`scripts/fetch_eval_sets.py` downloads DeepMind ChessBench's `puzzles.csv`, `eco_openings.pgn` and `test/action_value_data.bag`, and rebuilds the evaluation sets and exclusion list. Matches also need Stockfish 19. Then pack Lichess Stockfish evaluations and disjoint tactical puzzles:
```bash
python scripts/fetch_eval_sets.py
python scripts/pack_dataset.py \
  --shards 0 1 2 3 4 5 6 7 \
  --out-dir data/packed \
  --excluded benchmarks/eval_sets/excluded_eval.pkl \
  --min-depth 18 \
  --workers 4 \
  --pack-puzzles \
  --puzzle-min-rating 1000 \
  --puzzle-max-positions 4000000
```

### 2. Train Flagship 67.5M Salmon (`v0.3` → `v0.6`)
```bash
python scripts/run_experiment.py \
  --preset salmon_66m \
  --run-name salmon_66m_main \
  --version salmon-66m-v0.6 \
  --output-dir runs/salmon_66m_main \
  --export-dir checkpoints/salmon-66m-v0.6 \
  --data-dir data/packed \
  --optimizer muon \
  --lr-muon 0.015 \
  --lr 1.0e-3 \
  --min-lr 6.0e-5 \
  --steps 25000 \
  --batch-size 2048 \
  --grad-accum 2 \
  --warmup 800 \
  --ema-decay 0.9985 \
  --ema-start 3000 \
  --puzzle-mix 0.08
```

### 3. Tactical Cooldown Phase (`v1.0`)
```bash
python scripts/run_experiment.py \
  --preset salmon_66m \
  --run-name salmon_66m_cooldown \
  --version v1.0-salmon \
  --init-from checkpoints/salmon-66m-v0.6 \
  --output-dir runs/salmon_66m_cooldown \
  --export-dir checkpoints/v1.0-salmon \
  --data-dir data/packed \
  --optimizer muon \
  --lr-muon 0.002 \
  --lr 1.2e-4 \
  --min-lr 1.0e-5 \
  --steps 3600 \
  --batch-size 2048 \
  --grad-accum 2 \
  --warmup 150 \
  --ema-decay 0.997 \
  --ema-start 200 \
  --puzzle-mix 0.16
```

### 4. Evaluate on ChessBench, Puzzles, and Stockfish 19 Ladders
```bash
python scripts/eval_checkpoint.py \
  --ckpt checkpoints/v1.0-salmon \
  --label v1.0-salmon \
  --av-path benchmarks/eval_sets/chessbench_av_10k.jsonl \
  --puzzles-path benchmarks/eval_sets/chessbench_puzzles_10k.json \
  --puct-nodes 64 --puct-puzzles 400

python scripts/elo_ladder.py \
  --ckpt checkpoints/v1.0-salmon \
  --elos 2700 3000 --n-openings 10 --search-nodes 64 \
  --compute-acpl --out-json ladder_puct64.json
```

---

## 5. Honest Limitations & Roadmap Beyond `v1.0`

- **Ceiling vs. Unthrottled Stockfish 19**: Unthrottled Stockfish 19 running multi-million-node alpha-beta search plays around ~3640 Elo. Reaching 2519 Elo in 1 forward pass and 2819 Elo in 64 nodes on a ~$75 total H100 budget demonstrates exceptional sample and compute efficiency, while still leaving clear headroom to push further.
- **High-Leverage Next Steps**:
  1. **Longer Pretraining & Scale**: `v0.6`/`v1.0` policy loss was still steadily falling (`1.116 -> 1.025`) after less than 1 full epoch over the 138.4M packed positions. Continuing training on all 20 Lichess shards (~340M unique positions) or scaling to `flagship` (87.5M) / `large` (120.8M) will continue lifting pure 1-pass strength cleanly.
  2. **Board History & Repetition Awareness**: Adding 1–7 previous ply history planes (like Lc0 BT4) would help the network directly handle 3-fold repetition avoidance and move-order subtleties in endgames.
  3. **Self-Play / Gumbel MuZero Post-Training**: Distilling from Stockfish gets Salmon rapidly to 2500–2800+ Elo; reinforcement learning over its own PUCT search (`search_nodes=400+`) can push tactical consistency past 3000+ Elo.
  4. **C++ / ONNX / TensorRT UCI Wrapper *(Completed in `ec53714`)* **: Shipped `scripts/export_onnx.py`, `salmon/uci.py`, and the C++17 `cpp/salmon-uci` engine (bitboard movegen, subtree reuse, 64-bit Zobrist cache, WDL contempt, ONNX Runtime CUDA/TRT EP + native TensorRT FP16 `.engine`). See [`docs/CPP_MIGRATION.md`](CPP_MIGRATION.md) and [`cpp/README.md`](../cpp/README.md); next systems upgrade is optional Syzygy 6-piece endgame tablebase probing (`Fathom`).
