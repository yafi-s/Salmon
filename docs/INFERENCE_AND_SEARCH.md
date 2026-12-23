# Inference Modes, Value Reranking, and PUCT Search

`SalmonEngine` (`salmon/engine.py`) exposes a single unified neural model (`checkpoints/v1.0-salmon`) across three compute-accuracy operating points, scaling from **2519 (zero search)** to **2750 (single batched 1-ply check)** to **2819 (64-node batched PUCT)** on Stockfish 19's nominal `UCI_Elo` scale.

Those numbers order the modes; they are not ratings. Stockfish calibrates `UCI_Elo` at 120 s + 1 s, and these matches gave it 50 ms per move. The modes also faced different opponent settings, and each interval covers sampling error only. The one like-for-like comparison is at the 2700 setting, where 64 nodes scored 60% and a single pass 30%. See the [README](../README.md#games-against-strength-limited-stockfish-19) and `scripts/recompute_match_stats.py`.

---

## 1. Pure Single-Forward-Pass Mode (`search_nodes=1`)

```python
pred = engine.predict_move(board, search_nodes=1)
```

- Runs **1 neural forward pass** (~1 ms on GPU), applies the legal move mask over the 1,880-move canonical space, and selects the top legal move.
- **Role of Policy + Q-Head Fusion (`q_fusion_alpha`)**:
  - `SalmonEngine` supports fusing log policy probabilities with the MultiPV Q-head (`log_p + alpha * logit(Q)`).
  - Across `v0.2b`, `v0.2c`, `v0.6`, and `v1.0` alpha sweeps (`0.0, 0.1, 0.2, 0.35, 0.5, 0.75`), **`alpha = 0.0` (pure policy)** achieved the best or tied-best win-probability regret (`0.01061` at `v1.0`).
  - Why? Because `q_head` is supervised only on the top 1–5 Stockfish MultiPV candidates per position rather than arbitrary blunder moves, so it is less accurate on bad legal moves outside the MultiPV set. Its value lies in **training-time representation regularization** (improving policy Kendall's $\tau$ and cutting state-value MAE by 10.3%).
- **Measured Strength (`v1.0-salmon`)**:
  - **10,000 ChessBench AV**: Top-1 **59.86%**, Top-3 **85.08%**, Mean WP Regret **0.01147**, Blunder Rate (`>0.20 wp`) **0.57%**, Value MAE **0.0365**.
  - **10,000 DeepMind Puzzles**: **90.03%** full-sequence exact solve rate (**2300 Puzzle Elo**, 95% CI `[2284, 2315]`).
  - **Stockfish 19 Ladder (40 balanced ECO games)**: **7W–11D–2L (62.5%)** vs SF19 2400, **2W–8D–10L (30.0%)** vs SF19 2700 → **2519 Joint MLE Elo** (95% CI `[2401, 2637]`), 53.2 ACPL / 13.5 median CPL vs SF19 2700.

---

## 2. Single-Batch 1-Ply Value-Verified Reranking (`rerank_top_k=6`)

```python
pred = engine.predict_move(board, search_nodes=1, rerank_top_k=6)
```

This is Salmon's highest Elo-per-millisecond trick:

1. Run the root forward pass to get the top-6 legal policy moves (which contain Stockfish's optimal move >90% of the time, given 85.1% Top-3 accuracy).
2. Push each of the 6 moves to generate up to 6 child boards; immediately detect forced checkmates/stalemates/draws.
3. Evaluate all non-terminal child boards in **one single GPU batch of size ≤ 6** (~1.5 ms on GPU — essentially the same wall latency as a single forward pass!).
4. Score each candidate by its verified post-move win probability plus a tiny policy tie-breaker:

$$\text{score}(a) = (1 - \hat{W}_\theta(s')) + 0.02 \cdot \pi_\theta(a \mid s)$$

- Because `v1.0-salmon`'s HL-Gauss state-value head achieves **0.0365 MAE** on unseen positions, checking the resulting board immediately catches hanging pieces, back-rank tactics, and 1-move blunders.
- **Measured Strength (`v1.0-salmon`)**:
  - **2,000 Stratified Puzzles**: **90.95%** solve rate (**2401 Puzzle Elo**, **+101 Elo** over 1-pass; 2400–2799 band jumped from **34.9% → 52.1%**!).
  - **Stockfish 19 Ladder (40 balanced ECO games)**: **6W–11D–3L (57.5%)** vs SF19 2600, **0W–17D–3L (42.5%)** vs SF19 2900 → **2750 Joint MLE Elo** (95% CI `[2632, 2868]`). The two rungs disagree: they imply 2652 and 2847 (z = 3.2), so a single number describes this mode poorly.
  - Against **2900-Elo Stockfish 19**, `rerank_top_k=6` recorded **24.9 ACPL**, **4.5 centipawn median move loss**, and only **0.67% blunders (>200 cp)** across 300 analyzed moves!

---

## 3. GPU-Batched PUCT Tree Search (`search_nodes=64`)

```python
pred = engine.predict_move(board, search_nodes=64)
```

`SalmonEngine._puct_search` implements a lightweight, self-contained AlphaZero/Lc0-style PUCT search directly over Salmon's own Policy and Value heads:

- **Instant Mate-in-1 Root Shortcut**: Checks immediate legal checkmates at the root before allocating tree simulations.
- **Transposition Cache (`nn_cache`)**: Caches `(policy_priors, win_prob)` keyed by 4-field FEN (`max 8,192 entries` per move) so transpositions reuse neural evaluations at zero GPU cost.
- **Logarithmic `c_puct` Scaling (AlphaZero / Lc0)**:
  $$c_{\text{eff}}(s) = c_{\text{init}} + \ln\!\left(\frac{N(s) + 19652 + 1}{19652}\right), \quad c_{\text{init}} = 1.75$$
- **First-Play Urgency (FPU)**: Unvisited children receive `fpu = max(0.0, node.q_value - 0.20)` (in `node`'s side-to-move frame), focusing simulations on high-prior candidate moves rather than wasting visits on hopeless lines.
- **Dynamic Wave Batching & Neutral Virtual Loss**: Uses wave batch size `4` for `<= 64` nodes (enabling up to 16 sequential plies of tactical depth within 64 nodes!) and `8` for deeper budgets, with temporary neutral virtual loss (`visits += 1, value_sum += 0.5`) so parallel leaves diverge cleanly without flipping minimax signs.
- **Measured Strength (`v1.0-salmon`)**:
  - **400 Stratified Puzzles**: **96.50%** exact multi-move solve rate (**2596 Puzzle Elo** — **100.0%** on 400–1599, **97.7%** on 1600–1999, **91.6%** on 2000–2399, **66.7%** on 2400–2799!).
  - **Stockfish 19 Ladder (40 balanced ECO games)**: **8W–8D–4L (60.0%)** vs SF19 2700, **1W–11D–8L (32.5%)** vs SF19 3000 → **2819 Joint MLE Elo** (95% CI `[2701, 2937]`), **37.2 ACPL** and **5.0 median CPL** vs 3000-Elo Stockfish 19.
